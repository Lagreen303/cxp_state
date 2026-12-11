#!/usr/bin/env python
"""Render Figure 3 (v6, percentile layout) - biological recapitulation.

Recovered verbatim from the session that produced figure3_recapitulation.png v6
(artifact 31a3e39a-e051-4f58-89e1-a906f64a2971) and wrapped for standalone use on
Iridis. Panels: a = canonical TF percentile rank within the 666 regulons, per cell
type, for atlas / external observed / predicted; b = transfer ceiling; c = spread of
regulon scores; d = atlas response magnitude.

Inputs (all in this directory): figure3_percentiles.csv, figure3_score_spread.csv,
figure3_ceiling.csv, parse_cytokine_response.csv
Output: figure3_recapitulation.png

NOTE: this supersedes plot_figure3.py, which renders the obsolete four-group layout.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ.setdefault("MPLCONFIGDIR", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/.cache/mpl")

META_GREY = "#8a8a8a"

def apply_figure_style(sizes=(8, 7, 6)):
    base, ann, tick = sizes
    plt.rcParams.update({"font.size": base, "axes.titlesize": base, "axes.labelsize": base,
                         "legend.fontsize": ann, "xtick.labelsize": tick, "ytick.labelsize": tick,
                         "figure.dpi": 300, "savefig.bbox": None,
                         "axes.spines.top": False, "axes.spines.right": False})

def set_frame(ax, style="open"):
    if style == "open":
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    elif style == "boxed":
        for s in ax.spines.values(): s.set_visible(True)
    elif style == "none":
        for s in ax.spines.values(): s.set_visible(False)

def panel_letter(ax, letter, **kw):
    ax.text(-0.18, 1.04, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="bold")

import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd
plt.close('all'); apply_figure_style(sizes=(8,7,6))
Q = pd.read_csv("figure3_percentiles.csv"); SPD = pd.read_csv("figure3_score_spread.csv")
C = pd.read_csv("figure3_ceiling.csv"); P = pd.read_csv("parse_cytokine_response.csv")
BLOCK=[("Kang GSE96583","Kang \u00b7 IFN-\u03b2",["STAT1","STAT2","IRF9","IRF1","IRF7"]),
       ("GSE178429","GSE178429 \u00b7 IFN-\u03b3",["STAT1","IRF1","STAT2","IRF9","IRF7"]),
       ("GSE205095","GSE205095 \u00b7 TNF-\u03b1",["RELA","NFKB1","REL","RELB","NFKB2"]),
       ("GSE289019","GSE289019 \u00b7 TNF-\u03b1",["RELA","NFKB1","REL","RELB","NFKB2"]),
       ("GSE233917","GSE233917 \u00b7 IL-11",["STAT3","STAT1","NFKB1"])]
SRC=[("atlas_pct","A"),("ext_obs_pct","E"),("pred_pct","P")]
CT_ORDER=["CD14 Mono","CD16 Mono","cDC","pDC","B Naive","B Intermediate_Memory","Plasmablast",
          "CD4 Naive","CD4 Memory","Treg","CD8 Naive","CD8 Memory","MAIT","NKT","NK","NK CD56bright","ILC","HSPC"]
fig=plt.figure(figsize=(7.28,8.1))
gs=fig.add_gridspec(2,1,height_ratios=[1.30,1.0],left=0.175,right=0.955,top=0.94,bottom=0.065,hspace=0.36)
gsa=gs[0].subgridspec(1,5,width_ratios=[15,15,15,15,9],wspace=0.10)
norm=mpl.colors.TwoSlopeNorm(vmin=0,vcenter=50,vmax=100); cmap=plt.get_cmap("RdBu_r")
axes_a=[]
for bi,(ds,lab,tfs) in enumerate(BLOCK):
    ax=fig.add_subplot(gsa[bi]); axes_a.append(ax)
    sub=Q[Q.dataset==ds]; cts=[x for x in CT_ORDER if x in set(sub.cell_type)]
    M=np.full((len(cts),len(tfs)*3),np.nan)
    for ri,ct in enumerate(cts):
        for ti,g in enumerate(tfs):
            q=sub[(sub.cell_type==ct)&(sub.tf==g)]
            if not len(q): continue
            for si,(col,_) in enumerate(SRC): M[ri,ti*3+si]=q[col].iloc[0]
    ax.imshow(M,cmap=cmap,norm=norm,aspect="auto")
    for ti in range(1,len(tfs)): ax.axvline(ti*3-0.5,color="white",lw=1.6)
    for ri in range(1,len(cts)): ax.axhline(ri-0.5,color="white",lw=0.5)
    ax.set_xticks([]); ax.set_yticks(range(len(cts)))
    ax.set_yticklabels(cts if bi==0 else [], fontsize=5.4); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    for ti in range(len(tfs)):
        for si,(_,ltr) in enumerate(SRC):
            ax.text(ti*3+si, len(cts)-0.32, ltr, ha="center", va="top", fontsize=4.4,
                    color="#555555", clip_on=False)
        ax.text(ti*3+1, len(cts)+0.45, tfs[ti], ha="center", va="top", rotation=90,
                fontsize=5.6, clip_on=False)
    ax.set_title(lab, loc="left", pad=3, fontsize=6.4)
cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes_a,fraction=0.012,pad=0.008)
cb.set_label("percentile rank within the 666 regulons",fontsize=5.6); cb.ax.tick_params(labelsize=5.2)
cb.ax.text(0.5,1.03,"A atlas  E external  P predicted",transform=cb.ax.transAxes,
           fontsize=5.0,color="#444444",ha="center",va="bottom")
gsb=gs[1].subgridspec(1,3,width_ratios=[1.18,0.92,0.92],wspace=0.40)
axB=fig.add_subplot(gsb[0]); axC=fig.add_subplot(gsb[1]); axD=fig.add_subplot(gsb[2])
DSO=["Kang GSE96583","GSE178429","GSE205095","GSE289019","GSE233917"]
SH=["Kang\nIFN-\u03b2","GSE178429\nIFN-\u03b3","GSE205095\nTNF-\u03b1","GSE289019\nTNF-\u03b1","GSE233917\nIL-11"]
CAT=[("atlas_vs_real","atlas vs external (ceiling)","#4f4f4f"),
     ("pred_vs_real","prediction vs external","#1b4f9c"),
     ("atlas_vs_pred","atlas vs prediction","#a0a0a0")]
rng=np.random.default_rng(3); SP=4.4
for di,ds in enumerate(DSO):
    g=C[C.dataset==ds]
    for ci,(col,lab,cc) in enumerate(CAT):
        x=di*SP+ci; v=g[col].dropna().to_numpy()
        axB.scatter(np.full(len(v),x)+rng.uniform(-0.16,0.16,len(v)),v,s=7,color=cc,alpha=0.6,
                    linewidths=0.2,edgecolors="white",zorder=3)
        axB.plot([x-0.32,x+0.32],[np.median(v)]*2,color=cc,lw=2.0,zorder=4)
axB.axhline(0.5,color="#b03030",lw=0.9,ls=(0,(4,2)),zorder=1)
axB.set_xticks([di*SP+1 for di in range(len(DSO))]); axB.set_xticklabels(SH,fontsize=5.4)
axB.set_xlim(-0.9,(len(DSO)-1)*SP+2.9); axB.set_ylim(0.30,0.90)
axB.set_ylabel("Sign agreement over 666 regulons"); set_frame(axB,"open")
axB.set_title("Transfer ceiling",loc="left",pad=5,fontsize=7.2)
for col,lab,cc in CAT: axB.scatter([],[],s=14,color=cc,label=lab)
axB.legend(frameon=False,fontsize=5.0,loc="upper right",handletextpad=0.4,borderaxespad=0.2)
SRC2=[("atlas","A","#4f4f4f"),("ext_obs","E","#b2182b"),("pred","P","#1b4f9c")]
for di,ds in enumerate(DSO):
    g=SPD[SPD.dataset==ds]
    for ci,(sname,ltr,cc) in enumerate(SRC2):
        x=di*4.0+ci; v=g[g.source==sname].med_abs.dropna().to_numpy()
        axC.scatter(np.full(len(v),x)+rng.uniform(-0.15,0.15,len(v)),v,s=7,color=cc,alpha=0.6,
                    linewidths=0.2,edgecolors="white",zorder=3)
        axC.plot([x-0.30,x+0.30],[np.median(v)]*2,color=cc,lw=2.0,zorder=4)
axC.set_yscale("log"); axC.set_xticks([di*4.0+1 for di in range(len(DSO))])
axC.set_xticklabels(SH,fontsize=5.4); axC.set_xlim(-0.8,(len(DSO)-1)*4.0+2.8)
axC.set_ylabel("Median |\u0394| across the 666 regulons"); set_frame(axC,"open")
axC.set_title("Spread of regulon scores",loc="left",pad=5,fontsize=7.2)
for sname,ltr,cc in SRC2: axC.scatter([],[],s=14,color=cc,label={"A":"atlas","E":"external","P":"predicted"}[ltr])
axC.legend(frameon=False,fontsize=5.0,loc="lower left",handletextpad=0.4,borderaxespad=0.2)
P2=P.sort_values("rank"); axD.plot(P2["rank"],P2.obs_norm_median,color="#bdbdbd",lw=1.2,zorder=2)
for cy,lab,col,dy in [("IFN-beta","IFN-\u03b2","#1b4f9c",10),("IFN-gamma","IFN-\u03b3","#1b4f9c",10),
                      ("IL-11","IL-11","#b03030",14),("TNF-alpha","TNF-\u03b1","#b03030",-16)]:
    r_=P2[P2.cytokine==cy].iloc[0]
    axD.scatter([r_["rank"]],[r_.obs_norm_median],s=26,color=col,zorder=4,edgecolors="white",linewidths=0.5)
    axD.annotate(f"{lab} ({int(r_['rank'])}/90)",(r_["rank"],r_.obs_norm_median),
                 textcoords="offset points",xytext=(6,dy),fontsize=5.4,color=col,zorder=5)
axD.set_xlabel("Cytokine, ranked by atlas response"); axD.set_ylabel("Median \u2016\u0394\u2016 over cell types")
axD.set_title("Atlas response magnitude",loc="left",pad=5,fontsize=7.2); axD.margins(x=0.06); set_frame(axD,"open")
for ax,l in ((axes_a[0],"a"),(axB,"b"),(axC,"c"),(axD,"d")): panel_letter(ax,l)
fig.savefig("figure3_recapitulation.png", dpi=300)
r=fig.canvas.get_renderer()
tx=[(t,t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
print("overlaps:",len([1 for i,(a,ba) in enumerate(tx) for b,bb in tx[i+1:] if ba.overlaps(bb) and a.axes is b.axes
                       and not (a.get_text().replace('.','').isdigit() or b.get_text().replace('.','').isdigit())]))
print(Q.groupby("dataset")[["atlas_pct","ext_obs_pct","pred_pct"]].median().round(1).to_string())
print('wrote figure3_recapitulation.png')
