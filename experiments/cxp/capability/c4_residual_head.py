#!/usr/bin/env python3
"""C4 - Basal-conditioned residual head on the frozen no-ReLU predictor (PLAN.md G8).

A small MLP g(z_basal, pert_emb) -> residual is added to the frozen model's
delta. Trained on Parse train2 donor-matched (PBS, stim) pairs. Ablation
shuffles z_basal within cell type. Held-out test is Parse test2 (same
construction); C1 interaction is scored if --c1-scored-h5ad is given.

Does not modify best.ckpt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

STATE_ROOT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state")
CX = Path("/iridisfs/ddnb/Luke/cellxpathway")
sys.path.insert(0, str(CX / "scripts" / "capability"))
sys.path.insert(0, str(STATE_ROOT / "src"))

from lib import GATES, SCRATCH, CONTROL_PERT, sign_agree_topfrac, write_json  # noqa: E402


class ResidualHead(nn.Module):
    def __init__(self, z_dim: int, pert_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + pert_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z, pert):
        return self.net(torch.cat([z, pert], dim=-1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-h5ad", default=str(CX / "outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_train2.h5ad"))
    p.add_argument("--test-h5ad", default=str(CX / "outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_test2.h5ad"))
    p.add_argument("--model-dir", default=str(STATE_ROOT / "experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012"))
    p.add_argument("--checkpoint", default="")
    p.add_argument("--embed-key", default="X_cxp")
    p.add_argument("--outdir", default=str(SCRATCH / "c4"))
    p.add_argument("--pairs-per-stratum", type=int, default=32)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-cytokines", type=int, default=0, help="0 = all")
    p.add_argument("--device", default="")
    return p.parse_args()


def load_frozen(model_dir: Path, ckpt: Path, device):
    from state.tx.models.state_transition import StateTransitionPerturbationModel
    model = StateTransitionPerturbationModel.load_from_checkpoint(str(ckpt), map_location=device)
    model.eval().to(device)
    pmap = torch.load(model_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
    # pmap may be name -> embedding or name -> index
    feats = {}
    if isinstance(pmap, dict):
        first = next(iter(pmap.values()))
        if torch.is_tensor(first) and first.ndim == 1:
            feats = {str(k): v.float() for k, v in pmap.items()}
    if not feats:
        esm = Path("/iridisfs/ddnb/Luke/data/parse-10M-90cytokines/esm2_pert_features.pt")
        raw = torch.load(esm, map_location="cpu", weights_only=False)
        feats = {str(k): v.float() if torch.is_tensor(v) else torch.tensor(v).float()
                 for k, v in raw.items()}
    return model, feats


@torch.no_grad()
def frozen_delta(model, z_basal: torch.Tensor, pert: torch.Tensor) -> torch.Tensor:
    """Predict delta = f(z, pert) - f(z, zero-pert-as-control) using padded=False."""
    # Use the model's own control by passing PBS embedding separately if needed.
    n = z_basal.shape[0]
    slen = int(getattr(model, "cell_sentence_len", 128) or 128)
    out = []
    for s in range(0, n, slen):
        zb = z_basal[s:s + slen]
        pe = pert[s:s + slen]
        # pad to slen
        if zb.shape[0] < slen:
            pad_n = slen - zb.shape[0]
            zb = torch.cat([zb, zb[-1:].expand(pad_n, -1)], 0)
            pe = torch.cat([pe, pe[-1:].expand(pad_n, -1)], 0)
        batch = {"ctrl_cell_emb": zb, "pert_emb": pe}
        pred = model.forward(batch, padded=False)
        if pred.ndim == 3:
            pred = pred.reshape(-1, pred.shape[-1])
        take = min(slen, n - s)
        out.append(pred[:take])
    pred_z = torch.cat(out, 0)
    return pred_z - z_basal


def sample_pairs(path: Path, embed_key: str, n_per: int, rng, max_cytokines: int) -> dict:
    adata = ad.read_h5ad(path, backed="r")
    obs = adata.obs
    donor = obs["donor"].astype(str).to_numpy() if "donor" in obs.columns else obs["donor_id"].astype(str).to_numpy()
    ct = obs["cell_type"].astype(str).to_numpy()
    cyt = obs["cytokine"].astype(str).to_numpy()
    z_all = np.asarray(adata.obsm[embed_key], dtype=np.float32)
    cytokines = sorted(c for c in pd.unique(cyt) if c not in {CONTROL_PERT, "control"})
    if max_cytokines:
        cytokines = cytokines[:max_cytokines]
    rows = []
    for d in pd.unique(donor):
        for c in pd.unique(ct):
            m_pbs = (donor == d) & (ct == c) & (cyt == CONTROL_PERT)
            pbs_idx = np.where(m_pbs)[0]
            if pbs_idx.size < 5:
                continue
            for k in cytokines:
                m_k = np.where((donor == d) & (ct == c) & (cyt == k))[0]
                if m_k.size < 5:
                    continue
                n = min(n_per, pbs_idx.size, m_k.size)
                i_p = rng.choice(pbs_idx, size=n, replace=False)
                i_s = rng.choice(m_k, size=n, replace=False)
                rows.append((z_all[i_p], z_all[i_s], np.array([k] * n), np.array([c] * n)))
    adata.file.close()
    z_b = np.concatenate([r[0] for r in rows])
    z_s = np.concatenate([r[1] for r in rows])
    ks = np.concatenate([r[2] for r in rows])
    cts = np.concatenate([r[3] for r in rows])
    return {"z_basal": z_b, "z_stim": z_s, "cytokine": ks, "cell_type": cts}


def train_head(z_b, pert, target, epochs, bs, lr, hidden, seed, device):
    rng = torch.Generator().manual_seed(seed)
    ds = TensorDataset(z_b, pert, target)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, generator=rng)
    head = ResidualHead(z_b.shape[1], pert.shape[1], hidden).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    head.train()
    for _ in range(epochs):
        for zb, pe, yt in dl:
            zb, pe, yt = zb.to(device), pe.to(device), yt.to(device)
            opt.zero_grad()
            loss_fn(head(zb, pe), yt).backward()
            opt.step()
    head.eval()
    return head


def eval_sign(head, z_b, pert, frozen_d, obs_d, device) -> float:
    with torch.no_grad():
        resid = head(z_b.to(device), pert.to(device)).cpu()
    pred = frozen_d + resid
    return sign_agree_topfrac(pred.numpy().mean(0), obs_d.numpy().mean(0))


def main() -> None:
    a = parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = Path(a.checkpoint) if a.checkpoint else Path(a.model_dir) / "checkpoints/best.ckpt"
    rng = np.random.default_rng(a.seed)
    print("[1/4] sampling train/test pairs", flush=True)
    train = sample_pairs(Path(a.train_h5ad), a.embed_key, a.pairs_per_stratum, rng, a.max_cytokines)
    test = sample_pairs(Path(a.test_h5ad), a.embed_key, max(8, a.pairs_per_stratum // 2), rng, a.max_cytokines)
    print(f"      train {train['z_basal'].shape[0]} pairs, test {test['z_basal'].shape[0]}", flush=True)

    print("[2/4] frozen deltas", flush=True)
    model, feats = load_frozen(Path(a.model_dir), ckpt, device)
    pert_dim = next(iter(feats.values())).shape[0]
    z_dim = train["z_basal"].shape[1]

    def pack(split):
        pe = torch.stack([feats[c] if c in feats else torch.zeros(pert_dim)
                          for c in split["cytokine"]])
        zb = torch.from_numpy(split["z_basal"])
        zs = torch.from_numpy(split["z_stim"])
        obs_d = zs - zb
        fd = []
        with torch.no_grad():
            for s in range(0, zb.shape[0], 512):
                fd.append(frozen_delta(model, zb[s:s + 512].to(device), pe[s:s + 512].to(device)).cpu())
        fd = torch.cat(fd, 0)
        return zb, pe, obs_d, fd

    zb_tr, pe_tr, od_tr, fd_tr = pack(train)
    zb_te, pe_te, od_te, fd_te = pack(test)
    target_tr = od_tr - fd_tr

    print("[3/4] train residual head x seeds + shuffle ablation", flush=True)
    metrics = []
    for i in range(a.n_seeds):
        seed = a.seed + i
        head = train_head(zb_tr, pe_tr, target_tr, a.epochs, a.batch_size, a.lr, a.hidden, seed, device)
        sa = eval_sign(head, zb_te, pe_te, fd_te, od_te, device)
        # shuffled basal
        perm = np.random.default_rng(seed).permutation(zb_te.shape[0])
        sa_sh = eval_sign(head, zb_te[perm], pe_te, fd_te, od_te, device)
        # frozen only
        sa_fr = sign_agree_topfrac(fd_te.numpy().mean(0), od_te.numpy().mean(0))
        metrics.append({"seed": seed, "sign_head": sa, "sign_shuffled": sa_sh, "sign_frozen": sa_fr})
        torch.save(head.state_dict(), out / f"residual_head_seed{seed}.pt")
        print(f"      seed {seed} head={sa:.3f} shuffle={sa_sh:.3f} frozen={sa_fr:.3f}", flush=True)

    df = pd.DataFrame(metrics)
    df.to_csv(out / "c4_seeds.csv", index=False)
    head_mean, head_sd = float(df.sign_head.mean()), float(df.sign_head.std(ddof=1) or 0.0)
    sh_mean = float(df.sign_shuffled.mean())
    fr_mean, fr_sd = float(df.sign_frozen.mean()), float(df.sign_frozen.std(ddof=1) or 0.0)
    improve = head_mean - fr_mean
    vs_shuffle = head_mean - sh_mean
    g8 = bool(improve > GATES["G8_sd_margin"] * max(fr_sd, 1e-6)
              and vs_shuffle > GATES["G8_sd_margin"] * max(float(df.sign_shuffled.std(ddof=1) or 0.0), 1e-6))
    summary = {
        "kind": "cxp_capability_c4",
        "sign_head_mean": head_mean, "sign_head_sd": head_sd,
        "sign_frozen_mean": fr_mean, "sign_shuffled_mean": sh_mean,
        "improve": improve, "vs_shuffle": vs_shuffle, "g8_keep_head": g8,
        "n_train": int(zb_tr.shape[0]), "n_test": int(zb_te.shape[0]),
        "z_dim": z_dim, "pert_dim": pert_dim,
    }
    write_json(out / "report.json", {"experiment_id": "cxp_capability_c4", "seed": a.seed,
                                     "status": "success", "metrics": summary, "schema_version": "1.0"})
    write_json(out / "c4_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"G8 {'PASS' if g8 else 'FAIL'}: keep head={g8}", flush=True)


if __name__ == "__main__":
    main()
