"""
CxP fork of state._cli._tx._predict (do not edit the upstream module).

Nested CxP trains with embed_key + output_space=all and gene_decoder_bool=false.
Upstream predict always expects a gene decoder when output_space=all; this fork
evaluates in embedding space (preds vs pert_cell_emb), matching training loss.
"""
import argparse as ap
import os

import torch


def add_arguments_predict(parser: ap.ArgumentParser):
    """
    CLI for evaluation using cell-eval metrics.
    """

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to the output_dir containing the config.yaml file that was saved during training.",
    )
    parser.add_argument(
        "--toml",
        type=str,
        default=None,
        help="Optional path to a TOML data config to use instead of the training config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="last.ckpt",
        help="Checkpoint filename. Default is 'last.ckpt'. Relative to the output directory.",
    )

    parser.add_argument(
        "--test-time-finetune",
        type=int,
        default=0,
        help="If >0, run test-time fine-tuning for the specified number of epochs on only control cells.",
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="full",
        choices=["full", "minimal", "de", "anndata"],
        help="run all metrics, minimal, only de metrics, or only output adatas",
    )

    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="If set, only run prediction without evaluation metrics.",
    )

    parser.add_argument(
        "--shared-only",
        action="store_true",
        help=("If set, restrict predictions/evaluation to perturbations shared between train and test (train ∩ test)."),
    )

    parser.add_argument(
        "--eval-train-data",
        action="store_true",
        help="If set, evaluate the model on the training data rather than on the test data.",
    )

    parser.add_argument(
        "--x-space",
        type=str,
        default="auto",
        choices=["auto", "counts", "signed"],
        help=(
            "Value domain of adata.X for the [0, 14] clip. 'counts' clips (upstream "
            "behaviour); 'signed' skips the clip so a signed latent keeps its negative "
            "half; 'auto' (default) infers 'signed' when X holds an embedding "
            "(embed_key set, not X_hvg, no gene decoder) and 'counts' otherwise."
        ),
    )

    parser.add_argument(
        "--results-suffix",
        type=str,
        default="",
        help=(
            "Append to eval_<checkpoint> directory name (e.g. '_seen5' -> "
            "eval_step=50000.ckpt_seen5). Used for alternate test h5ads without "
            "overwriting the default nested holdout eval."
        ),
    )


def load_perturbation_data_module(filepath: str, toml_override: str | None = None) -> "PerturbationDataModule":
    """Load saved data module; remap stale CV paths and optional TOML override."""
    from cell_load.data_modules import PerturbationDataModule

    save_dict = torch.load(filepath, map_location="cpu")
    toml_path = toml_override or save_dict.get("toml_config_path")
    if toml_path and not os.path.exists(toml_path):
        alt = str(toml_path).replace("cytokine_validation_2026", "cytokine_validation_2026_03")
        if os.path.exists(alt):
            toml_path = alt
    if toml_override:
        toml_path = toml_override
    if not toml_path or not os.path.exists(toml_path):
        raise FileNotFoundError(f"TOML config not found for data module load: {toml_path!r}")
    save_dict["toml_config_path"] = toml_path
    kwargs = {
        "map_controls": save_dict.pop("map_controls", True),
        "cache_perturbation_control_pairs": save_dict.pop("cache_perturbation_control_pairs", False),
        "perturbation_features_file": save_dict.pop("perturbation_features_file", None),
        "int_counts": save_dict.pop("int_counts", False),
        "normalize_counts": save_dict.pop("normalize_counts", False),
        "store_raw_basal": save_dict.pop("store_raw_basal", False),
        "barcode": save_dict.pop("barcode", True),
    }
    return PerturbationDataModule(**save_dict, **kwargs)


def run_tx_predict(args: ap.ArgumentParser):
    import logging
    import os
    import sys

    import anndata
    import lightning.pytorch as pl
    import numpy as np
    import pandas as pd
    from scipy import sparse as sp
    import torch
    import yaml

    # Cell-eval for metrics computation
    from cell_eval import MetricsEvaluator
    from cell_eval.utils import split_anndata_on_celltype
    from cell_load.data_modules import PerturbationDataModule
    from tqdm import tqdm

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    torch.multiprocessing.set_sharing_strategy("file_system")

    def run_test_time_finetune(model, dataloader, ft_epochs, control_pert, device):
        """
        Perform test-time fine-tuning on only control cells.
        """
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

        logger.info(f"Starting test-time fine-tuning for {ft_epochs} epoch(s) on control cells only.")
        for epoch in range(ft_epochs):
            epoch_losses = []
            pbar = tqdm(dataloader, desc=f"Finetune epoch {epoch + 1}/{ft_epochs}", leave=True)
            for batch in pbar:
                # Check if this batch contains control cells
                first_pert = (
                    batch["pert_name"][0] if isinstance(batch["pert_name"], list) else batch["pert_name"][0].item()
                )
                if first_pert != control_pert:
                    continue

                # Move batch data to device
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

                optimizer.zero_grad()
                loss = model.training_step(batch, batch_idx=0, padded=False)
                if loss is None:
                    continue
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            mean_loss = np.mean(epoch_losses) if epoch_losses else float("nan")
            logger.info(f"Finetune epoch {epoch + 1}/{ft_epochs}, mean loss: {mean_loss}")
        model.eval()

    def load_config(cfg_path: str) -> dict:
        """Load config from the YAML file that was dumped during training."""
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Could not find config file: {cfg_path}")
        with open(cfg_path, "r") as f:
            cfg = yaml.safe_load(f)
        return cfg

    def _obs_value_to_str(v) -> str:
        """Plain Python str for h5ad obs (handles None, bytes, numpy scalars)."""
        if v is None:
            return ""
        if isinstance(v, float) and np.isnan(v):
            return ""
        if isinstance(v, (bytes, bytearray)):
            return v.decode("utf-8", errors="replace")
        if isinstance(v, np.generic):
            v = v.item()
        return str(v)

    def coerce_obs_string_columns(obs: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
        """HDF5 string datasets require real strings (barcodes may be NaN from train h5ad)."""
        out = obs.copy()
        for col in columns:
            if col not in out.columns:
                continue
            out[col] = [_obs_value_to_str(v) for v in out[col].tolist()]
        return out

    def clip_anndata_values(adata: anndata.AnnData, max_value: float, min_value: float = 0.0) -> None:
        """Clip adata.X values in-place to keep cell-eval scale checks happy."""
        if sp.issparse(adata.X):
            # Clip only the stored data to keep sparsity intact.
            if adata.X.data.size:
                np.clip(adata.X.data, min_value, max_value, out=adata.X.data)
                if hasattr(adata.X, "eliminate_zeros"):
                    adata.X.eliminate_zeros()
        else:
            np.clip(adata.X, min_value, max_value, out=adata.X)

    # 1. Load the config
    config_path = os.path.join(args.output_dir, "config.yaml")
    cfg = load_config(config_path)
    logger.info(f"Loaded config from {config_path}")

    if args.toml:
        data_section = cfg.get("data")
        if data_section is None or "kwargs" not in data_section:
            raise KeyError("The loaded config does not contain data.kwargs, unable to override toml_config_path.")
        cfg["data"]["kwargs"]["toml_config_path"] = args.toml
        logger.info("Overriding data.kwargs.toml_config_path to %s", args.toml)

    # 2. Find run output directory & load data module
    run_output_dir = os.path.abspath(args.output_dir)
    data_module_path = os.path.join(run_output_dir, "data_module.torch")
    if not os.path.exists(data_module_path):
        legacy_run_dir = os.path.join(cfg["output_dir"], cfg["name"])
        legacy_path = os.path.join(legacy_run_dir, "data_module.torch")
        if os.path.exists(legacy_path):
            run_output_dir = legacy_run_dir
            data_module_path = legacy_path
        else:
            raise FileNotFoundError(
                f"Could not find data module at {data_module_path} or {legacy_path}?"
            )
    data_module = load_perturbation_data_module(data_module_path, toml_override=args.toml)
    if args.toml:
        if not os.path.exists(args.toml):
            raise FileNotFoundError(f"Could not find TOML config file at {args.toml}")
        from cell_load.config import ExperimentConfig

        logger.info("Reloading data module configuration from %s", args.toml)
        data_module.toml_config_path = args.toml
        data_module.config = ExperimentConfig.from_toml(args.toml)
        data_module.config.validate()
        data_module.train_datasets = []
        data_module.val_datasets = []
        data_module.test_datasets = []
        data_module._setup_global_maps()
    data_module.setup(stage="test")
    logger.info("Loaded data module from %s", data_module_path)

    # Seed everything
    pl.seed_everything(cfg["training"]["train_seed"])

    # 3. Load the trained model
    checkpoint_dir = os.path.join(run_output_dir, "checkpoints")
    checkpoint_path = os.path.join(checkpoint_dir, args.checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Could not find checkpoint at {checkpoint_path}.\nSpecify a correct checkpoint filename with --checkpoint."
        )
    logger.info("Loading model from %s", checkpoint_path)

    # Determine model class and load
    model_class_name = cfg["model"]["name"]
    model_kwargs = cfg["model"]["kwargs"]

    # Import the correct model class
    if model_class_name.lower() == "embedsum":
        from state.tx.models.embed_sum import EmbedSumPerturbationModel

        ModelClass = EmbedSumPerturbationModel
    elif model_class_name.lower() == "old_neuralot":
        from state.tx.models.old_neural_ot import OldNeuralOTPerturbationModel

        ModelClass = OldNeuralOTPerturbationModel
    elif model_class_name.lower() in ["neuralot", "pertsets", "state"]:
        from state.tx.models.state_transition import StateTransitionPerturbationModel

        ModelClass = StateTransitionPerturbationModel

    elif model_class_name.lower() in ["globalsimplesum", "perturb_mean"]:
        from state.tx.models.perturb_mean import PerturbMeanPerturbationModel

        ModelClass = PerturbMeanPerturbationModel
    elif model_class_name.lower() in ["celltypemean", "context_mean"]:
        from state.tx.models.context_mean import ContextMeanPerturbationModel

        ModelClass = ContextMeanPerturbationModel
    elif model_class_name.lower() == "decoder_only":
        from state.tx.models.decoder_only import DecoderOnlyPerturbationModel

        ModelClass = DecoderOnlyPerturbationModel
    elif model_class_name.lower() == "pseudobulk":
        from state.tx.models.pseudobulk import PseudobulkPerturbationModel

        ModelClass = PseudobulkPerturbationModel
    else:
        raise ValueError(f"Unknown model class: {model_class_name}")

    var_dims = data_module.get_var_dims()
    model_init_kwargs = {
        "input_dim": var_dims["input_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "gene_dim": var_dims["gene_dim"],
        "hvg_dim": var_dims["hvg_dim"],
        "output_dim": var_dims["output_dim"],
        "pert_dim": var_dims["pert_dim"],
        **model_kwargs,
    }

    model = ModelClass.load_from_checkpoint(checkpoint_path, weights_only=False, **model_init_kwargs)
    model.eval()
    logger.info("Model loaded successfully.")

    # 4. Test-time fine-tuning if requested
    data_module.batch_size = 1
    if args.test_time_finetune > 0:
        control_pert = data_module.get_control_pert()
        if args.eval_train_data:
            test_loader = data_module.train_dataloader(test=True)
        else:
            test_loader = data_module.test_dataloader()

        run_test_time_finetune(
            model, test_loader, args.test_time_finetune, control_pert, device=next(model.parameters()).device
        )
        logger.info("Test-time fine-tuning complete.")

    # 5. Run inference on test set
    data_module.setup(stage="test")
    if args.eval_train_data:
        test_loader = data_module.train_dataloader(test=True)
    else:
        test_loader = data_module.test_dataloader()

    if test_loader is None:
        logger.warning("No test dataloader found. Exiting.")
        sys.exit(0)

    num_cells = test_loader.batch_sampler.tot_num
    output_dim = var_dims["output_dim"]
    gene_dim = var_dims["gene_dim"]
    hvg_dim = var_dims["hvg_dim"]

    logger.info("Generating predictions on test set using manual loop...")
    device = next(model.parameters()).device

    final_preds = np.empty((num_cells, output_dim), dtype=np.float32)
    final_reals = np.empty((num_cells, output_dim), dtype=np.float32)

    gene_decoder_enabled = bool(cfg.get("model", {}).get("kwargs", {}).get("gene_decoder_bool", False))
    store_raw_expression = (
        (
            data_module.embed_key is not None
            and data_module.embed_key != "X_hvg"
            and cfg["data"]["kwargs"]["output_space"] == "gene"
        )
        or (data_module.embed_key is not None and cfg["data"]["kwargs"]["output_space"] == "all")
    ) and gene_decoder_enabled
    if not gene_decoder_enabled and data_module.embed_key and cfg["data"]["kwargs"]["output_space"] == "all":
        logger.info(
            "gene_decoder_bool=false: evaluating in embed space (%s), not decoded gene counts.",
            data_module.embed_key,
        )

    final_X_hvg = None
    final_pert_cell_counts_preds = None
    if store_raw_expression:
        # Preallocate matrices of shape (num_cells, gene_dim) for decoded predictions.
        if cfg["data"]["kwargs"]["output_space"] == "gene":
            final_X_hvg = np.empty((num_cells, hvg_dim), dtype=np.float32)
            final_pert_cell_counts_preds = np.empty((num_cells, hvg_dim), dtype=np.float32)
        if cfg["data"]["kwargs"]["output_space"] == "all":
            final_X_hvg = np.empty((num_cells, gene_dim), dtype=np.float32)
            final_pert_cell_counts_preds = np.empty((num_cells, gene_dim), dtype=np.float32)

    current_idx = 0

    # Initialize aggregation variables directly
    all_pert_names = []
    all_celltypes = []
    all_gem_groups = []
    all_pert_barcodes = []
    all_ctrl_barcodes = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Predicting", unit="batch")):
            # Move each tensor in the batch to the model's device
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            # Get predictions
            batch_preds = model.predict_step(batch, batch_idx, padded=False)

            # Extract metadata and data directly from batch_preds
            # Handle pert_name
            if isinstance(batch_preds["pert_name"], list):
                all_pert_names.extend(batch_preds["pert_name"])
            else:
                all_pert_names.append(batch_preds["pert_name"])

            if "pert_cell_barcode" in batch_preds:
                if isinstance(batch_preds["pert_cell_barcode"], list):
                    all_pert_barcodes.extend(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.extend(batch_preds["ctrl_cell_barcode"])
                else:
                    all_pert_barcodes.append(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.append(batch_preds["ctrl_cell_barcode"])

            # Handle celltype_name
            if isinstance(batch_preds["celltype_name"], list):
                all_celltypes.extend(batch_preds["celltype_name"])
            else:
                all_celltypes.append(batch_preds["celltype_name"])

            batch_size = batch_preds["preds"].shape[0]

            # Handle gem_group - prefer human-readable batch names when available
            def normalize_batch_labels(values):
                if values is None:
                    return None
                if isinstance(values, torch.Tensor):
                    values = values.detach().cpu().numpy()
                if isinstance(values, np.ndarray):
                    if values.ndim == 2:
                        if values.shape[0] != batch_size:
                            return None
                        if values.shape[1] == 1:
                            flat = values.reshape(batch_size)
                            return [str(x) for x in flat.tolist()]
                        indices = values.argmax(axis=1)
                        return [str(int(x)) for x in indices.tolist()]
                    if values.ndim == 1:
                        if values.shape[0] != batch_size:
                            return None
                        return [str(x) for x in values.tolist()]
                    if values.ndim == 0:
                        return [str(values.item())] * batch_size
                    return None
                if isinstance(values, (list, tuple)):
                    if len(values) != batch_size:
                        return None
                    normalized = []
                    for item in values:
                        if isinstance(item, torch.Tensor):
                            item = item.detach().cpu().numpy()
                        if isinstance(item, np.ndarray):
                            if item.ndim == 0:
                                normalized.append(str(item.item()))
                                continue
                            if item.ndim == 1:
                                if item.size == 1:
                                    normalized.append(str(item.item()))
                                elif np.count_nonzero(item) == 1:
                                    normalized.append(str(int(item.argmax())))
                                else:
                                    normalized.append(str(item.tolist()))
                                continue
                        normalized.append(str(item))
                    return normalized
                return [str(values)] * batch_size

            batch_name_candidates = (
                batch.get("batch_name"),
                batch_preds.get("batch_name"),
                batch_preds.get("batch"),
            )

            batch_labels = None
            for candidate in batch_name_candidates:
                batch_labels = normalize_batch_labels(candidate)
                if batch_labels is not None:
                    break
            if batch_labels is None:
                batch_labels = ["None"] * batch_size
            all_gem_groups.extend(batch_labels)

            batch_pred_np = batch_preds["preds"].cpu().numpy().astype(np.float32)
            batch_real_np = batch_preds["pert_cell_emb"].cpu().numpy().astype(np.float32)
            final_preds[current_idx : current_idx + batch_size, :] = batch_pred_np
            final_reals[current_idx : current_idx + batch_size, :] = batch_real_np
            current_idx += batch_size

            # Handle X_hvg for HVG space ground truth
            if final_X_hvg is not None:
                batch_real_gene_np = batch_preds["pert_cell_counts"].cpu().numpy().astype(np.float32)
                final_X_hvg[current_idx - batch_size : current_idx, :] = batch_real_gene_np

            # Handle decoded gene predictions if available
            if final_pert_cell_counts_preds is not None:
                if "pert_cell_counts_preds" not in batch_preds:
                    raise KeyError(
                        "Expected pert_cell_counts_preds with gene_decoder_bool=true; "
                        "use experiments/cxp/cxp_tx_predict.py for embed-only CxP runs."
                    )
                batch_gene_pred_np = batch_preds["pert_cell_counts_preds"].cpu().numpy().astype(np.float32)
                final_pert_cell_counts_preds[current_idx - batch_size : current_idx, :] = batch_gene_pred_np

    logger.info("Creating anndatas from predictions from manual loop...")

    # Build pandas DataFrame for obs and var
    cfg_batch_col = cfg.get("data", {}).get("kwargs", {}).get("batch_col", None)
    batch_obs_key = cfg_batch_col or data_module.batch_col
    print(batch_obs_key)
    df_dict = {
        data_module.pert_col: all_pert_names,
        data_module.cell_type_key: all_celltypes,
        batch_obs_key: all_gem_groups,
    }
    if data_module.batch_col and data_module.batch_col != batch_obs_key:
        print("\t\t STORING BATCH")
        df_dict[data_module.batch_col] = all_gem_groups

    if len(all_pert_barcodes) > 0:
        df_dict["pert_cell_barcode"] = [_obs_value_to_str(b) for b in all_pert_barcodes]

    obs = pd.DataFrame(df_dict)
    obs = coerce_obs_string_columns(obs, ("pert_cell_barcode",))

    gene_names = var_dims["gene_names"]
    var = pd.DataFrame({"gene_names": gene_names})

    if final_X_hvg is not None:
        # if len(gene_names) != final_pert_cell_counts_preds.shape[1]:
        #     gene_names = np.load(
        #         "/large_storage/ctc/userspace/aadduri/datasets/tahoe_19k_to_2k_names.npy", allow_pickle=True
        #     )
        #     var = pd.DataFrame({"gene_names": gene_names})

        # Create adata for predictions - using the decoded gene expression values
        adata_pred = anndata.AnnData(X=final_pert_cell_counts_preds, obs=obs)
        # Create adata for real - using the true gene expression values
        adata_real = anndata.AnnData(X=final_X_hvg, obs=obs)

        # add the embedding predictions
        adata_pred.obsm[data_module.embed_key] = final_preds
        adata_real.obsm[data_module.embed_key] = final_reals
        logger.info(f"Added predicted embeddings to adata.obsm['{data_module.embed_key}']")
    else:
        # if len(gene_names) != final_preds.shape[1]:
        #     gene_names = np.load(
        #         "/large_storage/ctc/userspace/aadduri/datasets/tahoe_19k_to_2k_names.npy", allow_pickle=True
        #     )
        #     var = pd.DataFrame({"gene_names": gene_names})

        # Create adata for predictions - model was trained on gene expression space already
        # adata_pred = anndata.AnnData(X=final_preds, obs=obs, var=var)
        adata_pred = anndata.AnnData(X=final_preds, obs=obs)
        # Create adata for real - using the true gene expression values
        # adata_real = anndata.AnnData(X=final_reals, obs=obs, var=var)
        adata_real = anndata.AnnData(X=final_reals, obs=obs)
        if data_module.embed_key:
            adata_pred.obsm[data_module.embed_key] = final_preds
            adata_real.obsm[data_module.embed_key] = final_reals
            logger.info("Set adata.obsm['%s'] for embed-space metrics.", data_module.embed_key)

    # Clip extreme values to keep cell-eval log1p checks happy.
    #
    # CxP fork: the clip is [0.0, 14.0] -- its lower bound rectifies. When .X holds a
    # signed VAE/fusion latent (embed_key set, no gene decoder) this silently deletes
    # the negative half of BOTH the prediction and the ground truth, and because
    # obsm[embed_key] is the same buffer as .X in that branch, the downstream pathway
    # decode reads the rectified latent too. Skip the clip in that case.
    x_space = getattr(args, "x_space", "auto")
    if x_space == "auto":
        x_is_signed_embedding = bool(
            final_X_hvg is None
            and data_module.embed_key
            and data_module.embed_key != "X_hvg"
        )
    else:
        x_is_signed_embedding = x_space == "signed"

    if x_is_signed_embedding:
        logger.info(
            "x_space=%s -> adata.X is a signed embedding (%s); SKIPPING the [0.0, 14.0] clip.",
            x_space,
            data_module.embed_key,
        )
        for _label, _ad in (("pred", adata_pred), ("real", adata_real)):
            _x = _ad.X
            if not sp.issparse(_x):
                logger.info(
                    "  adata_%s.X: min=%.4f max=%.4f frac_negative=%.4f",
                    _label,
                    float(np.min(_x)),
                    float(np.max(_x)),
                    float((_x < 0).mean()),
                )
    else:
        clip_anndata_values(adata_pred, max_value=14.0)
        clip_anndata_values(adata_real, max_value=14.0)
        logger.info("Clipped adata_pred and adata_real X values to [0.0, 14.0] before evaluation.")

    # Optionally filter to perturbations seen in at least one training context
    if args.shared_only:
        try:
            shared_perts = data_module.get_shared_perturbations()
            if len(shared_perts) == 0:
                logger.warning("No shared perturbations between train and test; skipping filtering.")
            else:
                logger.info(
                    "Filtering to %d shared perturbations present in train ∩ test.",
                    len(shared_perts),
                )
                mask = adata_pred.obs[data_module.pert_col].isin(shared_perts)
                before_n = adata_pred.n_obs
                adata_pred = adata_pred[mask].copy()
                adata_real = adata_real[mask].copy()
                logger.info(
                    "Filtered cells: %d -> %d (kept only seen perturbations)",
                    before_n,
                    adata_pred.n_obs,
                )
        except Exception as e:
            logger.warning(
                "Failed to filter by shared perturbations (%s). Proceeding without filter.",
                str(e),
            )

    # Save the AnnData objects
    ckpt_name = os.path.basename(args.checkpoint)
    suffix = args.results_suffix or ""
    if args.eval_train_data:
        results_dir = os.path.join(args.output_dir, "eval_train_" + ckpt_name + suffix)
    else:
        results_dir = os.path.join(args.output_dir, "eval_" + ckpt_name + suffix)
    os.makedirs(results_dir, exist_ok=True)
    adata_pred_path = os.path.join(results_dir, "adata_pred.h5ad")
    adata_real_path = os.path.join(results_dir, "adata_real.h5ad")

    adata_pred.write_h5ad(adata_pred_path)
    adata_real.write_h5ad(adata_real_path)

    logger.info(f"Saved adata_pred to {adata_pred_path}")
    logger.info(f"Saved adata_real to {adata_real_path}")

    if args.profile == "anndata":
        logger.info("profile=anndata: skipping cell-eval (h5ads only).")
    elif not args.predict_only:
        # 6. Compute metrics using cell-eval
        logger.info("Computing metrics using cell-eval...")

        control_pert = data_module.get_control_pert()

        ct_split_real = split_anndata_on_celltype(adata=adata_real, celltype_col=data_module.cell_type_key)
        ct_split_pred = split_anndata_on_celltype(adata=adata_pred, celltype_col=data_module.cell_type_key)

        assert len(ct_split_real) == len(ct_split_pred), (
            f"Number of celltypes in real and pred anndata must match: {len(ct_split_real)} != {len(ct_split_pred)}"
        )

        pdex_kwargs = dict(exp_post_agg=True, is_log1p=True)

        for ct in ct_split_real.keys():
            real_ct = ct_split_real[ct]
            pred_ct = ct_split_pred[ct]

            evaluator = MetricsEvaluator(
                adata_pred=pred_ct,
                adata_real=real_ct,
                control_pert=control_pert,
                pert_col=data_module.pert_col,
                outdir=results_dir,
                prefix=ct,
                pdex_kwargs=pdex_kwargs,
                batch_size=2048,
            )

            evaluator.compute(
                profile=args.profile,
                metric_configs={
                    "discrimination_score": {
                        "embed_key": data_module.embed_key,
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {},
                    "pearson_edistance": {
                        "embed_key": data_module.embed_key,
                        "n_jobs": -1,  # set to all available cores
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {
                        "n_jobs": -1,
                    },
                }
                if data_module.embed_key and data_module.embed_key != "X_hvg"
                else {},
                skip_metrics=["pearson_edistance", "clustering_agreement"],
            )


def main():
    parser = ap.ArgumentParser(description="CxP fork of state tx predict (embed-only safe).")
    add_arguments_predict(parser)
    args = parser.parse_args()
    run_tx_predict(args)


if __name__ == "__main__":
    main()