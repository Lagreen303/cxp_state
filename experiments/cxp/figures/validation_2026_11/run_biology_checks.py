
import subprocess, os
PY="/iridisfs/ddnb/Luke/scFMs/cxp_state/.venv/bin/python"
EXP="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp"
OUT="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/biology"
PARSE_CXP=("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
  "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/pathway_delta_metrics/"
  "sign_concordance/delta_tensors.npz")
KANG="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang/sign/delta_tensors.npz"
G178="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429/sign/delta_tensors.npz"
PARSE_GENE="/scratch/lag1e24/xstate_eval_full/run/eval_best.ckpt/sign/delta_tensors.npz"
os.makedirs(OUT, exist_ok=True)
runs=[
 ("cxp_type1", [PY, f"{EXP}/cxp_isg_biology_check.py", "--parse-tensors", PARSE_CXP,
    "--kang-tensors", KANG, "--cytokine", "IFN-beta", "--outdir", f"{OUT}/cxp_type1",
    "--external-label", "Kang", "--label", "cxp_type1_"]),
 ("cxp_type2", [PY, f"{EXP}/cxp_isg_biology_check.py", "--parse-tensors", PARSE_CXP,
    "--kang-tensors", G178, "--cytokine", "IFN-gamma", "--outdir", f"{OUT}/cxp_type2",
    "--external-label", "GSE178429", "--label", "cxp_type2_",
    "--core-tfs", "STAT1,IRF1", "--optional-tfs", "STAT2,IRF9,IRF7",
    "--magnitude-tfs", "STAT1,IRF1", "--min-arm", "50"]),
 ("gene_type1_parse", [PY, f"{EXP}/cxp_isg_gene_biology_check.py", "--tensors", PARSE_GENE,
    "--cytokine", "IFN-beta", "--module", "type1", "--dataset-label", "Parse",
    "--outdir", f"{OUT}/gene_type1_parse", "--label", "gene_type1_parse_"]),
 ("gene_type2_parse", [PY, f"{EXP}/cxp_isg_gene_biology_check.py", "--tensors", PARSE_GENE,
    "--cytokine", "IFN-gamma", "--module", "type2", "--dataset-label", "Parse",
    "--outdir", f"{OUT}/gene_type2_parse", "--label", "gene_type2_parse_"]),
]
for tag,cmd in runs:
    print("\n$ "+" ".join(cmd[:6])+" ...", flush=True)
    r=subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-1800:], flush=True)
    if r.returncode!=0: print(f"[{tag}] FAILED rc={r.returncode}\n"+r.stderr[-2000:], flush=True)
print("\nDONE", flush=True)
