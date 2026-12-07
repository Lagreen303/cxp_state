#!/usr/bin/env python
"""CxP wrapper around ``state tx preprocess_infer``.

``src/state/__main__.py`` registers the ``preprocess_infer`` subparser but its
``match args.subcommand`` block has no ``case "preprocess_infer"``, so the CLI
parses the arguments and falls through silently: exit status 0, no output file,
no message. The Kang / GSE178429 external-validation workflow depends on this
step, and a silent no-op leaves a STALE control template in place, which then
pairs an old encoding with a newly trained transition model.

This wrapper calls ``run_tx_preprocess_infer`` directly rather than editing
``src/state`` (same approach as ``cxp_tx_infer.py``), and fails loudly if the
output file is not actually created.
"""
import argparse
import sys
from pathlib import Path

from state._cli._tx import run_tx_preprocess_infer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adata", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--control-condition", required=True)
    p.add_argument("--pert-col", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embed-key", default=None)
    a = p.parse_args()

    out = Path(a.output)
    before = out.stat().st_mtime if out.exists() else None
    run_tx_preprocess_infer(
        a.adata, a.output, a.control_condition, a.pert_col,
        seed=a.seed, embed_key=a.embed_key,
    )
    if not out.exists():
        sys.exit(f"[ERROR] preprocess_infer produced no output at {out}")
    if before is not None and out.stat().st_mtime == before:
        sys.exit(f"[ERROR] preprocess_infer did not rewrite {out}")
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
