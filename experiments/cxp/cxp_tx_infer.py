#!/usr/bin/env python
"""CxP wrapper around ``state tx infer`` for signed latent spaces.

``src/state/_cli/_tx/_infer.py`` finishes by clipping its predictions to
[0, 14] (``clip_array``, applied to ``.X``, ``obsm[pred_key]`` and the counts
side-car whenever ``output_space in {"gene", "all"}``).  That is correct for
log1p counts and destructive for a signed VAE/fusion latent such as CxP's
``obsm['X_cxp']``: every negative coordinate becomes an exact zero, which for
CxP is ~49-52% of the embedding.

``clip_array`` is a closure defined *inside* ``run_tx_infer``, so it cannot be
replaced by rebinding a module attribute.  Rather than fork ~1000 lines of CLI
code (or edit ``src/state``, which we keep byte-identical to upstream), this
wrapper installs a narrowly-scoped guard on ``numpy.clip`` that is a no-op for
exactly the in-place [0, 14] call ``clip_array`` makes, and delegates every
other call untouched.  Each suppressed clip is logged.

    --x-space signed   always skip the [0, 14] clip
    --x-space counts   never skip it (upstream behaviour)
    --x-space auto     (default) skip it when the *input* embedding given by
                       --embed-key contains negative values

All other arguments are ``state tx infer``'s own.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from state._cli._tx import add_arguments_infer, run_tx_infer

_CLIP_LO, _CLIP_HI = 0.0, 14.0


def _input_is_signed(adata_path: str, embed_key: str | None) -> bool:
    """True when the source embedding (or .X) holds negative values."""
    import h5py

    with h5py.File(adata_path, "r") as f:
        if embed_key and "obsm" in f and embed_key in f["obsm"]:
            arr = f["obsm"][embed_key]
            lo = float(np.min(arr[: min(arr.shape[0], 200_000)]))
            return lo < 0.0
        if "X" in f:
            node = f["X"]
            data = node["data"] if isinstance(node, h5py.Group) else node
            return float(np.min(data[: min(data.shape[0], 5_000_000)])) < 0.0
    return False


def _install_clip_guard(verbose: bool = True) -> None:
    """Make the in-place ``np.clip(arr, 0.0, 14.0, out=arr)`` a no-op."""
    real_clip = np.clip
    state = {"n": 0}

    def guarded(a, a_min=None, a_max=None, out=None, **kw):
        if (
            out is a
            and a_min is not None
            and a_max is not None
            and np.ndim(a_min) == 0
            and np.ndim(a_max) == 0
            and float(a_min) == _CLIP_LO
            and float(a_max) == _CLIP_HI
        ):
            state["n"] += 1
            if verbose:
                print(
                    f"[cxp_tx_infer] suppressed in-place clip to "
                    f"[{_CLIP_LO}, {_CLIP_HI}] on array shape {getattr(a, 'shape', '?')} "
                    f"(call #{state['n']}; signed latent preserved)",
                    flush=True,
                )
            return a
        return real_clip(a, a_min, a_max, out=out, **kw)

    np.clip = guarded


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cxp_tx_infer",
        description="state tx infer with the [0, 14] output clip gated for signed latents",
    )
    add_arguments_infer(parser)
    parser.add_argument(
        "--x-space",
        choices=("auto", "counts", "signed"),
        default="auto",
        help="auto: skip the [0, 14] clip when the input embedding is signed; "
             "signed: always skip; counts: upstream behaviour",
    )
    args = parser.parse_args()

    space = args.x_space
    if space == "auto":
        signed = _input_is_signed(args.adata, getattr(args, "embed_key", None))
        space = "signed" if signed else "counts"
        print(
            f"[cxp_tx_infer] --x-space auto -> {space} "
            f"(input {args.adata}, embed-key {getattr(args, 'embed_key', None)})",
            flush=True,
        )

    if space == "signed":
        _install_clip_guard()
    else:
        print("[cxp_tx_infer] keeping upstream [0, 14] output clip", flush=True)

    delattr(args, "x_space")
    run_tx_infer(args)


if __name__ == "__main__":
    sys.exit(main())
