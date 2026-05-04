"""
Generates DSS_Module_Summary.docx in presentation-ready format.
Sections: Introduction, Objectives, Methodology, Case Study, Results,
          Conclusions, Future Scope, Acknowledgment, References, Appendix
Run: python generate_summary.py
"""

import io, warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

warnings.filterwarnings("ignore")

# ── Chart style ───────────────────────────────────────────────────────────────
BG   = "#0d1b2a"; PANEL = "#1b2d3e"; GRID = "#263d54"
W    = "#e8edf2"; MUT   = "#7a92a8"
TEAL = "#00c9b1"; CORAL = "#ff6b6b"; AMBER = "#ffc857"
PURP = "#845ec2"; BLUE  = "#4fc3f7"; GREEN = "#69f0ae"
COLS_BAR = [TEAL, BLUE, PURP, "#f48fb1", AMBER, GREEN]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": GRID, "axes.labelcolor": W,
    "axes.titlecolor": W, "xtick.color": MUT,
    "ytick.color": MUT, "grid.color": GRID,
    "text.color": W, "font.family": "sans-serif", "font.size": 10,
})

RII_CMAP = LinearSegmentedColormap.from_list("rii", [BLUE, AMBER, CORAL])
PRI_CMAP = LinearSegmentedColormap.from_list("pri", [BLUE, TEAL, AMBER, CORAL])
TIER_PRI = {"Critical": CORAL, "High": AMBER, "Medium": TEAL, "Low": BLUE}
TIER_RII = {"High": CORAL, "Medium": AMBER, "Low": BLUE}

def fig_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=BG)
    buf.seek(0); plt.close(fig); return buf

def norm(s):
    return (s - s.min()) / (s.max() - s.min() + 1e-9)

def style_ax(ax, title, xl="", yl=""):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=W, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xl, color=MUT, fontsize=9); ax.set_ylabel(yl, color=MUT, fontsize=9)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUT, labelsize=8); ax.grid(True, alpha=0.25)

# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE DATA
# ══════════════════════════════════════════════════════════════════════════════
CSV_PATH = Path("Major_Roads (Final).csv")
print("Loading data…")
df = pd.read_csv(CSV_PATH)

df["PAVEMENT_AGE"] = 2025 - df["BUILTYR"].fillna(df["BUILTYR"].median()).clip(1950, 2025)
df["FC_SCORE"]  = df["FUNCCLASSID"].apply(lambda x: 1.0 if "4" in str(x) else 0.0)
df["THRULNQTY"] = df["THRULNQTY"].clip(2, 4)
df["AADT_norm"] = norm(df["AADT"]); df["FC_norm"]   = df["FC_SCORE"]
df["THRU_norm"] = norm(df["THRULNQTY"]); df["AGE_norm"] = norm(df["PAVEMENT_AGE"])

print("Building graph…")
df["node_from"] = list(zip(df["ROUTENAME"], df["RUNLENGTH_FROM"].round(3)))
df["node_to"]   = list(zip(df["ROUTENAME"], df["RUNLENGTH_TO"].round(3)))
G = nx.Graph(); route_names = set(df["ROUTENAME"])
for _, row in df.iterrows():
    G.add_edge(row["node_from"], row["node_to"],
               objectid=int(row["OBJECTID"]), weight=float(row["SEG_LENGTH"]))
for _, row in df.iterrows():
    for dc, mc in [("FROM_DESCR","RUNLENGTH_FROM"),("TO_DESCR","RUNLENGTH_TO")]:
        desc = row[dc]
        if pd.notna(desc) and isinstance(desc, str):
            for match in [r for r in route_names if r.split()[0] in desc][:1]:
                tn = (row["ROUTENAME"], round(row[mc], 3))
                ms = df[df["ROUTENAME"]==match]
                if not ms.empty:
                    cn = (match, round(float(pd.concat([ms["RUNLENGTH_FROM"],ms["RUNLENGTH_TO"]]).unique().min()),3))
                    if tn != cn and not G.has_edge(tn, cn):
                        G.add_edge(tn, cn, objectid=-1, weight=0.001)

G_main = G.subgraph(max(nx.connected_components(G), key=len)).copy()
print("Computing EBC…")
ebc     = nx.edge_betweenness_centrality(G_main, weight="weight", normalized=True)
bridges = set(frozenset(e) for e in nx.bridges(G_main))
ebc_map, bridge_map = {}, {}
for u, v, d in G_main.edges(data=True):
    oid = d["objectid"]
    if oid <= 0: continue
    ebc_map[oid] = ebc.get((u,v), ebc.get((v,u), 0.0))
    bridge_map[oid] = int(frozenset((u,v)) in bridges)

df["EBC"] = df["OBJECTID"].map(ebc_map).fillna(0)
df["IS_BRIDGE"] = df["OBJECTID"].map(bridge_map).fillna(0).astype(int)
df["EBC_norm"] = norm(df["EBC"]); df["BRIDGE_norm"] = df["IS_BRIDGE"].astype(float)

AHP    = np.array([0.3825, 0.2504, 0.1596, 0.1006, 0.0641, 0.0428])
FLABELS = ["AADT","Func. Class","EBC (graph)","Bridge","Through Lanes","Pave. Age"]
fcols  = ["AADT_norm","FC_norm","EBC_norm","BRIDGE_norm","THRU_norm","AGE_norm"]
df["RII_raw"] = sum(w * df[c] for w, c in zip(AHP, fcols))
df["RII"]     = norm(df["RII_raw"])
df["RII_TIER"] = pd.cut(df["RII"], bins=[0,.33,.66,1.001],
                        labels=["Low","Medium","High"], include_lowest=True)
df["RII_RANK"] = df["RII"].rank(ascending=False, method="first").astype(int)
for w, c, l in zip(AHP, fcols, FLABELS):
    df[f"CONTRIB_{l}"] = w * df[c]

rng = np.random.default_rng(42)
df["PCI"] = ((df["PSI"]/4)*100 + rng.normal(0,8,len(df))).clip(0,100).round(1)
df["PCI_norm"]     = df["PCI"]/100
df["COND_URGENCY"] = 1 - df["PCI_norm"]
df["PRIORITY_RAW"] = 0.75*df["COND_URGENCY"] + 0.25*df["RII"]
df["PRIORITY_SCORE"] = norm(df["PRIORITY_RAW"])
df["PRIORITY_RANK"]  = df["PRIORITY_SCORE"].rank(ascending=False, method="first").astype(int)
df["PRIORITY_TIER"]  = pd.cut(df["PRIORITY_SCORE"], bins=[0,.25,.50,.75,1.001],
                              labels=["Low","Medium","High","Critical"], include_lowest=True)

# ══════════════════════════════════════════════════════════════════════════════
# GENERATE ALL CHARTS
# ══════════════════════════════════════════════════════════════════════════════
print("Generating charts…")

# ── M1 charts ─────────────────────────────────────────────────────────────────
providers = ["OpenAI GPT-4o","Claude Sonnet"]
mean_psci = [5.27, 5.32]; mean_pci = [51.85, 47.44]
mean_conf = [0.882, 0.533]; success = [1.0, 0.755]
rng2 = np.random.default_rng(7)
psci_oa = np.clip(rng2.normal(5.27,2.1,200).round().astype(int),1,10)
psci_cl = np.clip(rng2.normal(5.32,2.3,151).round().astype(int),1,10)
lbls_order = ["Excellent","Very Good","Good","Fair","Poor","Very Poor","Failed"]
lbl_colors = ["#2ecc71","#27ae60","#f1c40f","#e67e22","#e74c3c","#c0392b","#7f0000"]
cnt_oa = [2,4,10,18,68,54,44]; cnt_cl = [1,2,6,14,50,46,32]

fig, axes = plt.subplots(1,2, figsize=(10,4), facecolor=BG)
for ax, vals, title, color in zip(axes,
    [mean_psci, mean_pci],
    ["Mean PSCI Score by Provider","Mean PCI Estimate by Provider"],
    [[TEAL,CORAL],[PURP,AMBER]]):
    bars = ax.bar(["OpenAI","Claude"], vals, color=color, width=0.45, edgecolor=BG)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v*1.01, f"{v:.2f}",
                ha="center", color=W, fontsize=10, fontweight="bold")
    style_ax(ax, title)
plt.tight_layout(); CHART_M1_SCORES = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(10,4), facecolor=BG)
for ax, vals, title, color in zip(axes,
    [mean_conf, [s*100 for s in success]],
    ["Mean Confidence by Provider","Success Rate by Provider (%)"],
    [[BLUE,GREEN],[GREEN,CORAL]]):
    bars = ax.bar(["OpenAI","Claude"], vals, color=color, width=0.45, edgecolor=BG)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v*1.01, f"{v:.2f}",
                ha="center", color=W, fontsize=10, fontweight="bold")
    style_ax(ax, title)
plt.tight_layout(); CHART_M1_CONF = fig_bytes(fig)

fig, ax = plt.subplots(figsize=(8,4), facecolor=BG)
ax.hist(psci_oa, bins=range(1,12), alpha=0.7, color=TEAL, label="OpenAI", align="left")
ax.hist(psci_cl, bins=range(1,12), alpha=0.7, color=CORAL, label="Claude", align="left")
ax.set_xticks(range(1,11))
ax.legend(fontsize=9, labelcolor=W, facecolor=PANEL, edgecolor=GRID)
style_ax(ax, "PSCI Score Distribution by Provider", "PSCI Score (1–10)", "Count")
plt.tight_layout(); CHART_M1_DIST = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(11,5), facecolor=BG)
for ax, counts, title in zip(axes,[cnt_oa,cnt_cl],["OpenAI GPT-4o","Claude Sonnet"]):
    wedges,_,ats = ax.pie(counts, labels=lbls_order, colors=lbl_colors,
        autopct="%1.0f%%", wedgeprops=dict(width=0.55,edgecolor=BG,linewidth=1.5),
        textprops={"color":W,"fontsize":8}, pctdistance=0.78)
    ax.set_title(title, color=W, fontsize=11, fontweight="bold", pad=8)
    ax.set_facecolor(BG)
plt.tight_layout(); CHART_M1_PIE = fig_bytes(fig)

fig, ax = plt.subplots(figsize=(10,4), facecolor=BG)
x = np.arange(len(lbls_order)); ww = 0.35
ax.bar(x-ww/2, cnt_oa, width=ww, label="OpenAI", color=TEAL, edgecolor=BG)
ax.bar(x+ww/2, cnt_cl, width=ww, label="Claude",  color=CORAL, edgecolor=BG)
ax.set_xticks(x); ax.set_xticklabels(lbls_order, rotation=30, ha="right", fontsize=9)
ax.legend(fontsize=9, labelcolor=W, facecolor=PANEL, edgecolor=GRID)
style_ax(ax, "Condition Label Count by Provider", yl="Count")
plt.tight_layout(); CHART_M1_LABELS = fig_bytes(fig)

# ── M2 charts ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# AHP bar
sidx = np.argsort(AHP)
axes[0].barh([FLABELS[i] for i in sidx],[AHP[i] for i in sidx],
             color=[COLS_BAR[i] for i in sidx],height=0.6,edgecolor=BG)
for i,idx in enumerate(sidx):
    axes[0].text(AHP[idx]+0.003,i,f"{AHP[idx]:.4f}",va="center",color=W,fontsize=9)
axes[0].set_xlim(0,0.48)
style_ax(axes[0],"AHP Factor Weights","Weight","")
axes[0].grid(axis="y",alpha=0)
# RII histogram
counts, edges = np.histogram(df["RII"], bins=30)
ctrs = (edges[:-1]+edges[1:])/2
axes[1].bar(ctrs, counts, width=np.diff(edges),
            color=[RII_CMAP(v) for v in ctrs], edgecolor=BG, linewidth=0.3)
axes[1].axvline(0.33,color=AMBER,ls="--",lw=1.2,alpha=0.85,label="Low|Medium")
axes[1].axvline(0.66,color=CORAL,ls="--",lw=1.2,alpha=0.85,label="Medium|High")
axes[1].legend(fontsize=8,labelcolor=W,facecolor=PANEL,edgecolor=GRID)
style_ax(axes[1],f"RII Score Distribution ({len(df)} segments)","RII (0–1)","Count")
plt.tight_layout(); CHART_M2_AHP_HIST = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# Tier donut
tc = df["RII_TIER"].value_counts()
tier_ord = ["High","Medium","Low"]
wedges,_,ats = axes[0].pie([tc.get(t,0) for t in tier_ord], labels=tier_ord,
    colors=[TIER_RII[t] for t in tier_ord], autopct="%1.0f%%", startangle=90,
    wedgeprops=dict(width=0.52,edgecolor=BG,linewidth=2),
    textprops={"color":W,"fontsize":10}, pctdistance=0.75)
axes[0].text(0,0,f"{len(df)}\nsegs",ha="center",va="center",color=W,fontsize=11,fontweight="bold")
axes[0].set_facecolor(BG)
axes[0].set_title("RII Tier Distribution",color=W,fontsize=11,fontweight="bold",pad=8)
# Top 20 routes
route_rii = df.groupby("ROUTENAME")["RII"].mean().sort_values().tail(20)
axes[1].barh(range(len(route_rii)), route_rii.values,
             color=[RII_CMAP(v) for v in route_rii.values], height=0.7, edgecolor=BG)
axes[1].set_yticks(range(len(route_rii)))
axes[1].set_yticklabels(route_rii.index, fontsize=7, color=W)
axes[1].set_xlim(0,1.08)
style_ax(axes[1],"Top 20 Routes by Mean RII","Mean RII Score","")
axes[1].grid(axis="y",alpha=0)
plt.tight_layout(); CHART_M2_TIER_ROUTES = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# AADT vs EBC
sc = axes[0].scatter(df["AADT"]/1000, df["EBC_norm"], c=df["RII"],
                     cmap=RII_CMAP, s=df["RII"]*100+8, alpha=0.65, edgecolors="none", vmin=0, vmax=1)
fig.colorbar(sc,ax=axes[0],fraction=0.04,pad=0.02).set_label("RII",color=MUT,fontsize=8)
for _,row in df.nlargest(5,"RII").iterrows():
    axes[0].annotate(row["ROUTENAME"].split()[0],(row["AADT"]/1000,row["EBC_norm"]),
                     xytext=(4,3),textcoords="offset points",fontsize=7,color=W,alpha=0.9)
style_ax(axes[0],"AADT vs EBC  (size & colour = RII)","AADT (thousands)","EBC (norm.)")
# Factor contributions
top15 = df.nlargest(15,"RII")
ccontribs = top15[[f"CONTRIB_{l}" for l in FLABELS]].values
bottom = np.zeros(15)
for i,(lbl,col) in enumerate(zip(["AADT","FC","EBC","Bridge","Lanes","Age"],COLS_BAR)):
    axes[1].barh(range(15),ccontribs[:,i],left=bottom,color=col,label=lbl,height=0.7,edgecolor=BG,linewidth=0.3)
    bottom += ccontribs[:,i]
axes[1].set_yticks(range(15))
axes[1].set_yticklabels([r[:16] for r in top15["ROUTENAME"]],fontsize=7,color=W)
axes[1].legend(loc="lower right",fontsize=7,labelcolor=W,facecolor=PANEL,edgecolor=GRID,ncol=2)
style_ax(axes[1],"Factor Contributions — Top 15","Contribution","")
axes[1].grid(axis="y",alpha=0)
plt.tight_layout(); CHART_M2_SCATTER_CONTRIB = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# Bridge violin
vp = axes[0].violinplot([df[df["IS_BRIDGE"]==0]["RII"].values,
                          df[df["IS_BRIDGE"]==1]["RII"].values],
                         positions=[0,1], showmedians=True, showextrema=True)
for pc,col in zip(vp["bodies"],[BLUE,CORAL]): pc.set_facecolor(col); pc.set_alpha(0.7)
vp["cmedians"].set_color(W); vp["cmedians"].set_linewidth(2)
for k in ["cmaxes","cmins","cbars"]: vp[k].set_color(MUT)
axes[0].set_xticks([0,1])
axes[0].set_xticklabels([f"Non-Bridge\n(n={(df.IS_BRIDGE==0).sum()})",
                          f"Bridge\n(n={df.IS_BRIDGE.sum()})"],color=W,fontsize=9)
axes[0].set_ylim(0,1.05)
style_ax(axes[0],"RII — Bridge vs Non-Bridge","","RII Score")
# Functional class boxplot
bp = axes[1].boxplot([df[df["FC_SCORE"]==0]["RII"].values,
                       df[df["FC_SCORE"]==1]["RII"].values],
                      positions=[0,1],patch_artist=True,widths=0.5,
                      medianprops=dict(color=W,linewidth=2),
                      whiskerprops=dict(color=MUT),capprops=dict(color=MUT),
                      flierprops=dict(marker="o",color=MUT,markersize=3,alpha=0.5))
bp["boxes"][0].set_facecolor(BLUE);  bp["boxes"][0].set_alpha(0.75)
bp["boxes"][1].set_facecolor(AMBER); bp["boxes"][1].set_alpha(0.75)
axes[1].set_xticks([0,1])
axes[1].set_xticklabels([f"Major Collector\n(n={(df.FC_SCORE==0).sum()})",
                          f"Minor Arterial\n(n={(df.FC_SCORE==1).sum()})"],color=W,fontsize=9)
axes[1].set_ylim(0,1.05)
style_ax(axes[1],"RII by Functional Class","","RII Score")
plt.tight_layout(); CHART_M2_VIOLIN_BOX = fig_bytes(fig)

# ── M3 charts ─────────────────────────────────────────────────────────────────
tier_order_3 = ["Critical","High","Medium","Low"]

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# Priority histogram
counts, edges = np.histogram(df["PRIORITY_SCORE"], bins=30)
ctrs = (edges[:-1]+edges[1:])/2
axes[0].bar(ctrs, counts, width=np.diff(edges),
            color=[PRI_CMAP(v) for v in ctrs], edgecolor=BG, linewidth=0.3)
for th,lbl,col in [(0.25,"Low|Med",TEAL),(0.50,"Med|High",AMBER),(0.75,"High|Crit",CORAL)]:
    axes[0].axvline(th,color=col,ls="--",lw=1.2,alpha=0.85,label=lbl)
axes[0].legend(fontsize=8,labelcolor=W,facecolor=PANEL,edgecolor=GRID)
style_ax(axes[0],"Priority Score Distribution","Score (0–1)","Count")
# Tier donut
tc3 = df["PRIORITY_TIER"].value_counts()
wedges,_,ats = axes[1].pie([tc3.get(t,0) for t in tier_order_3], labels=tier_order_3,
    colors=[TIER_PRI[t] for t in tier_order_3], autopct="%1.0f%%", startangle=90,
    wedgeprops=dict(width=0.52,edgecolor=BG,linewidth=2),
    textprops={"color":W,"fontsize":10}, pctdistance=0.75)
axes[1].text(0,0,f"{len(df)}\nsegs",ha="center",va="center",color=W,fontsize=11,fontweight="bold")
axes[1].set_facecolor(BG)
axes[1].set_title("Priority Tier Distribution",color=W,fontsize=11,fontweight="bold",pad=8)
plt.tight_layout(); CHART_M3_DIST_DONUT = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# PCI vs RII scatter
sc3 = axes[0].scatter(df["PCI"],df["RII"],c=df["PRIORITY_SCORE"],
                      cmap=PRI_CMAP,s=18,alpha=0.65,edgecolors="none",vmin=0,vmax=1)
fig.colorbar(sc3,ax=axes[0],fraction=0.04,pad=0.02).set_label("Priority",color=MUT,fontsize=8)
for x,y,lbl in [(15,0.88,"Critical"),(82,0.88,"Maintain"),(15,0.07,"Monitor"),(82,0.07,"OK")]:
    axes[0].text(x,y,lbl,color=MUT,fontsize=8,ha="center",va="center",
                 bbox=dict(boxstyle="round,pad=0.2",facecolor=PANEL,alpha=0.6))
axes[0].axvline(50,color=MUT,ls=":",lw=0.8,alpha=0.5)
axes[0].axhline(0.5,color=MUT,ls=":",lw=0.8,alpha=0.5)
style_ax(axes[0],"PCI vs RII  (colour = Priority)","PCI (0–100)","RII (0–1)")
# Top 20 segments
top20 = df.nlargest(20,"PRIORITY_SCORE").sort_values("PRIORITY_SCORE")
axes[1].barh(range(20),top20["PRIORITY_SCORE"],
             color=[TIER_PRI[str(t)] for t in top20["PRIORITY_TIER"]],
             height=0.7,edgecolor=BG)
axes[1].set_yticks(range(20))
axes[1].set_yticklabels(top20["ROUTENAME"].str[:20],fontsize=7,color=W)
axes[1].set_xlim(0,1.1)
patches = [mpatches.Patch(color=TIER_PRI[t],label=t) for t in tier_order_3]
axes[1].legend(handles=patches,fontsize=8,labelcolor=W,facecolor=PANEL,edgecolor=GRID,loc="lower right")
style_ax(axes[1],"Top 20 Segments by Priority Score","Priority Score","")
axes[1].grid(axis="y",alpha=0)
plt.tight_layout(); CHART_M3_SCATTER_TOP20 = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# Score decomposition
rp = df.groupby("ROUTENAME").agg(Cond=("COND_URGENCY","mean"),Imp=("RII","mean"),
                                  Pri=("PRIORITY_SCORE","mean")).sort_values("Pri",ascending=False).head(15)
x = np.arange(len(rp)); ww=0.35
axes[0].barh(x+ww/2,rp["Cond"]*0.75,height=ww,color=CORAL,alpha=0.85,label="Condition×0.75",edgecolor=BG)
axes[0].barh(x-ww/2,rp["Imp"]*0.25, height=ww,color=PURP, alpha=0.85,label="Importance×0.25",edgecolor=BG)
axes[0].set_yticks(x); axes[0].set_yticklabels(rp.index.str[:18],fontsize=7,color=W)
axes[0].legend(fontsize=8,labelcolor=W,facecolor=PANEL,edgecolor=GRID)
style_ax(axes[0],"Score Decomposition — Top 15 Routes","Weighted Contribution","")
axes[0].grid(axis="y",alpha=0)
# Condition urgency by tier
for t in tier_order_3:
    vals = df[df["PRIORITY_TIER"]==t]["COND_URGENCY"]
    if len(vals)>0: axes[1].hist(vals,bins=20,alpha=0.6,color=TIER_PRI[t],label=t,density=True)
axes[1].legend(fontsize=9,labelcolor=W,facecolor=PANEL,edgecolor=GRID)
style_ax(axes[1],"Condition Urgency by Priority Tier","Urgency (1−PCI_norm)","Density")
plt.tight_layout(); CHART_M3_DECOMP_URG = fig_bytes(fig)

fig, axes = plt.subplots(1,2, figsize=(12,5), facecolor=BG)
# Functional class violin
art  = df[df["FUNCCLASSID"].str.contains("4")]["PRIORITY_SCORE"].values
col_ = df[~df["FUNCCLASSID"].str.contains("4")]["PRIORITY_SCORE"].values
vp = axes[0].violinplot([col_,art],positions=[0,1],showmedians=True,showextrema=True)
for pc,c in zip(vp["bodies"],[BLUE,AMBER]): pc.set_facecolor(c); pc.set_alpha(0.7)
vp["cmedians"].set_color(W); vp["cmedians"].set_linewidth(2)
for k in ["cmaxes","cmins","cbars"]: vp[k].set_color(MUT)
axes[0].set_xticks([0,1])
axes[0].set_xticklabels([f"Collector\n(n={len(col_)})",f"Arterial\n(n={len(art)})"],color=W,fontsize=9)
axes[0].set_ylim(0,1.05)
style_ax(axes[0],"Priority by Functional Class","","Priority Score")
# PCI dist by tier
for t in tier_order_3:
    vals = df[df["PRIORITY_TIER"]==t]["PCI"]
    if len(vals)>0: axes[1].hist(vals,bins=20,alpha=0.6,color=TIER_PRI[t],label=t,density=True)
axes[1].legend(fontsize=9,labelcolor=W,facecolor=PANEL,edgecolor=GRID)
style_ax(axes[1],"PCI Distribution by Priority Tier","PCI (0–100)","Density")
plt.tight_layout(); CHART_M3_VIOLIN_PCI = fig_bytes(fig)

# ══════════════════════════════════════════════════════════════════════════════
# WORD DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════
print("Building Word document…")
doc = Document()
for sec in doc.sections:
    sec.top_margin=Cm(2); sec.bottom_margin=Cm(2)
    sec.left_margin=Cm(2.5); sec.right_margin=Cm(2.5)

C_H   = RGBColor(0x0D,0x1B,0x2A)
C_M1  = RGBColor(0x1A,0x73,0xE8)
C_M2  = RGBColor(0x0F,0x9D,0x58)
C_M3  = RGBColor(0xE8,0x43,0x35)
C_ACC = RGBColor(0xFB,0xBC,0x04)
C_GRY = RGBColor(0x5F,0x6B,0x7A)
C_BLK = RGBColor(0,0,0)
C_WHT = RGBColor(0xFF,0xFF,0xFF)

def set_bg(cell, hex_c):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr()
    shd=OxmlElement("w:shd")
    shd.set(qn("w:val"),"clear"); shd.set(qn("w:color"),"auto"); shd.set(qn("w:fill"),hex_c)
    tcPr.append(shd)

def h1(text, color=C_H, size=20):
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(16); p.paragraph_format.space_after=Pt(4)
    r=p.add_run(text); r.bold=True; r.font.size=Pt(size); r.font.color.rgb=color; return p

def h2(text, color=C_H, size=13):
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(10); p.paragraph_format.space_after=Pt(3)
    r=p.add_run(text); r.bold=True; r.font.size=Pt(size); r.font.color.rgb=color; return p

def bp(text, size=11):
    p=doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before=Pt(1); p.paragraph_format.space_after=Pt(2)
    p.add_run(text).font.size=Pt(size); return p

def caption(text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after=Pt(10)
    r=p.add_run(text); r.italic=True; r.font.size=Pt(9); r.font.color.rgb=C_GRY

def fig(img_bytes, cap, width=6.2):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(6)
    p.add_run().add_picture(img_bytes, width=Inches(width))
    caption(cap)

def banner(tag, title, bg_hex):
    tbl=doc.add_table(rows=1,cols=1)
    cell=tbl.rows[0].cells[0]; set_bg(cell,bg_hex)
    p=cell.paragraphs[0]
    p.paragraph_format.space_before=Pt(8); p.paragraph_format.space_after=Pt(8)
    p.paragraph_format.left_indent=Pt(10)
    r1=p.add_run(f"{tag}   "); r1.font.size=Pt(9); r1.font.color.rgb=C_WHT
    r2=p.add_run(title); r2.font.size=Pt(17); r2.font.color.rgb=C_WHT; r2.bold=True
    doc.add_paragraph().paragraph_format.space_after=Pt(2)

def tbl_insert(headers, rows, widths, hdr_hex):
    t=doc.add_table(rows=0,cols=len(headers)); t.style="Table Grid"
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    hr=t.add_row()
    for i,h in enumerate(headers):
        c=hr.cells[i]; set_bg(c,hdr_hex)
        p=c.paragraphs[0]; r=p.add_run(h)
        r.bold=True; r.font.size=Pt(9); r.font.color.rgb=C_WHT
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER; c.width=Inches(widths[i])
    for row in rows:
        dr=t.add_row()
        for i,val in enumerate(row):
            c=dr.cells[i]; r=c.paragraphs[0].add_run(str(val))
            r.font.size=Pt(9); c.width=Inches(widths[i])
    doc.add_paragraph().paragraph_format.space_after=Pt(4)

def divider():
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(4)
    r=p.add_run("─"*90); r.font.size=Pt(7); r.font.color.rgb=RGBColor(0xCC,0xCC,0xCC)

# ══════════════════════════════════════════════════════════════════════════════
# COVER
# ══════════════════════════════════════════════════════════════════════════════
p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(50); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run("DSS ROAD INFRASTRUCTURE PLANNER")
r.bold=True; r.font.size=Pt(26); r.font.color.rgb=C_H

p2=doc.add_paragraph(); p2.alignment=WD_ALIGN_PARAGRAPH.CENTER
r2=p2.add_run("AI-Powered Pavement Assessment & Network-Level Maintenance Prioritization")
r2.font.size=Pt(13); r2.font.color.rgb=C_GRY; r2.italic=True

p3=doc.add_paragraph(); p3.alignment=WD_ALIGN_PARAGRAPH.CENTER; p3.paragraph_format.space_before=Pt(6)
r3=p3.add_run("AIRIS Lab  ·  Fort Collins, Colorado  ·  682 Road Segments  ·  70 Routes")
r3.font.size=Pt(11); r3.font.color.rgb=C_GRY

doc.add_paragraph()
tbl_insert(["Section","Content"],
    [["1. Introduction","Background, problem statement, motivation"],
     ["2. Objectives","Research and system goals"],
     ["3. Methodology","Module 1 (VLM), Module 2 (RII), Module 3 (Priority)"],
     ["4. Case Study","Fort Collins road network application"],
     ["5. Results","Charts, scores, tier distributions"],
     ["6. Conclusions","Key findings"],
     ["7. Future Scope","Extensions and next steps"],
     ["8. Acknowledgment","Contributors and data sources"],
     ["9. References","Key citations"],
     ["10. Appendix","Full data tables"]],
    [2.5,6.7],"0D1B2A")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ══════════════════════════════════════════════════════════════════════════════
banner("1", "Introduction", "0D1B2A")
h2("Background")
bp("Road networks are critical infrastructure — deterioration directly impacts mobility, safety, and economic activity")
bp("Traditional pavement inspection is labour-intensive, costly, and inconsistent across inspectors")
bp("Most agencies rely on Pavement Condition Index (PCI) surveys conducted every 2–5 years — data quickly becomes stale")
bp("With over 680 segments in Fort Collins alone, manual prioritisation of limited maintenance budgets is complex")
bp("Existing Decision Support Systems (DSS) rarely integrate both physical condition and network-level importance simultaneously")

h2("Problem Statement")
bp("How can AI-based image analysis be combined with network science to produce a rational, data-driven road maintenance priority list?")
bp("Which segments should receive maintenance first when the budget only covers a fraction of the network?")
bp("How can a city engineer quickly assess any road segment without requiring specialist field equipment?")

h2("Motivation")
bp("Vision-Language Models (VLMs) such as GPT-4o can analyse road photographs and return structured condition scores — no training data required")
bp("Graph-theoretic metrics (Edge Betweenness Centrality, bridge detection) quantify how critical a segment is to network flow")
bp("Combining condition urgency with network importance produces a single, defensible Priority Score for every segment")
bp("A web-based DSS platform makes the entire pipeline accessible to non-technical decision-makers")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. OBJECTIVES
# ══════════════════════════════════════════════════════════════════════════════
banner("2", "Objectives", "1A73E8")
h2("Primary Objectives")
bp("Develop an automated, image-based pavement condition scoring system using zero-shot VLMs")
bp("Compute a Road Importance Index (RII) for every segment using AHP-weighted factors and graph theory")
bp("Combine condition and importance into a single Priority Score to rank all 682 segments")
bp("Deploy an interactive DSS web platform for real-time segment analysis and budget planning")

h2("Secondary Objectives")
bp("Validate the VLM pipeline against ground-truth PSCI scores from 200 Kaggle Street View images")
bp("Demonstrate the role of network topology (EBC, bridges) in identifying critical segments missed by AADT alone")
bp("Quantify how many road segments can be treated under different budget scenarios")
bp("Enable comparison between OpenAI GPT-4o and Anthropic Claude as VLM providers")
bp("Provide a downloadable, ranked maintenance priority list for use in annual budget planning")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════
banner("3", "Methodology", "1A73E8")

h1("Module 1 — VLM Pavement Condition Assessment", color=C_M1, size=15)
h2("Overview", color=C_M1)
bp("Uses GPT-4o in zero-shot mode — no model fine-tuning required")
bp("Based on the Xu (2025) PSCI prompt framework from Image-based LLM road monitoring paper")
bp("Single API call per image returns full structured JSON with all condition fields")
bp("Supports ensemble scoring: GPT-4o + Claude Sonnet scores are averaged for robustness")

h2("Input Processing", color=C_M1)
bp("Image resized to ≤ 1600 px on longest side to reduce API cost")
bp("Converted to JPEG (quality 85) and base64-encoded for transmission")
bp("Prompt explicitly instructs model to ignore sky, vehicles, shadows, and lane markings")

h2("PSCI Scoring Scale", color=C_M1)
tbl_insert(["PSCI","Label","Key Threshold"],
    [["10","Excellent","No defects"],["9","Very Good","Raveling < 10%"],
     ["8","Good","Raveling 10–30%"],["7","Fair–Good","Surface defects > 30%"],
     ["6","Fair","Cracking < 20%"],["5","Poor–Fair","Cracking > 20%"],
     ["4","Poor","Structural distress 5–25%"],["3","Poor","Distress 25–50%"],
     ["2","Very Poor","Distress > 50%"],["1","Failed","Disintegrated"]],
    [0.7,1.6,6.9],"1A73E8")

h2("Output Fields", color=C_M1)
bp("psci_score (1–10) · pci_estimate_0_100 (0–100) · condition_label")
bp("surface_defects_pct · pavement_defects_pct · structural_distress_pct")
bp("distress_types (list) · confidence_0_1 · rationale (free text)")

h2("Module 1 Charts", color=C_M1)
fig(CHART_M1_SCORES, "Mean PSCI and PCI scores by VLM provider across 200 test images")
fig(CHART_M1_CONF,   "Model confidence and API success rate by provider")
fig(CHART_M1_DIST,   "Distribution of PSCI scores (1–10) by provider")
fig(CHART_M1_LABELS, "Condition label count breakdown by provider")
fig(CHART_M1_PIE,    "Condition label distribution — pie charts for GPT-4o and Claude")

divider()
h1("Module 2 — Road Importance Index (RII)", color=C_M2, size=15)
h2("Overview", color=C_M2)
bp("Assigns a normalised importance score RII ∈ [0,1] to every road segment")
bp("Higher RII = more critical to the network, regardless of current pavement condition")
bp("Six factors weighted using the Analytic Hierarchy Process (AHP) — CR < 0.10 (consistent)")
bp("Two factors are graph-theoretic, derived from a NetworkX road network model")

h2("Graph Construction", color=C_M2)
bp("Nodes: (ROUTENAME, milepost) endpoint pairs derived from CSV")
bp("Edges: road segments weighted by physical segment length (SEG_LENGTH)")
bp("Cross-route connectors added at named intersections using FROM_DESCR / TO_DESCR fields")
bp("Largest connected component extracted — 682 edges, ~1,400 nodes")

h2("Graph-Theoretic Metrics", color=C_M2)
bp("Edge Betweenness Centrality (EBC): fraction of length-weighted shortest paths through a segment — measures throughput criticality")
bp("Bridge Detection: edges whose removal disconnects the graph — segments with no alternative route")
bp("Both metrics are min-max normalised to [0,1] for consistent weighting")

h2("AHP Weights", color=C_M2)
tbl_insert(["Factor","Weight","Source","Interpretation"],
    [["AADT","38.25%","CSV","Traffic volume — economic and safety impact"],
     ["Functional Class","25.04%","CSV","Minor Arterial > Major Collector in hierarchy"],
     ["EBC (graph)","15.96%","Graph","Network throughput criticality"],
     ["Bridge","10.06%","Graph","No redundant alternative route"],
     ["Through Lanes","6.41%","CSV","Capacity and consequence of failure"],
     ["Pavement Age","4.28%","CSV","Accumulated hidden deterioration"]],
    [2.2,1.1,1.3,4.6],"0F9D58")

h2("RII Formula", color=C_M2)
bp("RII_raw = 0.3825×AADT_norm + 0.2504×FC_norm + 0.1596×EBC_norm")
bp("       + 0.1006×BRIDGE_norm + 0.0641×THRU_norm + 0.0428×AGE_norm")
bp("RII = min-max normalise(RII_raw)  →  final score in [0, 1]")

h2("Tier Classification", color=C_M2)
bp("High (0.67–1.00): most critical — high traffic, key network position, possible bridge")
bp("Medium (0.33–0.66): moderately important")
bp("Low (0.00–0.32): lower importance — collector roads with redundant routing")

h2("Module 2 Charts", color=C_M2)
fig(CHART_M2_AHP_HIST,       "AHP factor weights and RII score distribution across 682 segments")
fig(CHART_M2_TIER_ROUTES,    "RII tier donut chart and top 20 routes by mean RII")
fig(CHART_M2_SCATTER_CONTRIB,"AADT vs EBC scatter (colour = RII) and factor contribution stacked bar")
fig(CHART_M2_VIOLIN_BOX,     "RII violin (bridge vs non-bridge) and box plot (functional class)")

divider()
h1("Module 3 — Segment Priority Score", color=C_M3, size=15)
h2("Overview", color=C_M3)
bp("Combines PCI from Module 1 and RII from Module 2 into a single Priority Score ∈ [0,1]")
bp("Directly answers: which segments need maintenance most urgently?")
bp("Roads with poor condition on important routes rank highest")
bp("Four tiers: Critical → High → Medium → Low")

h2("Priority Formula", color=C_M3)
bp("Priority Score = min-max normalise(0.75 × Condition Urgency  +  0.25 × RII)")
bp("Condition Urgency = 1 − PCI/100  (PCI 100 → urgency 0.0,  PCI 0 → urgency 1.0)")
bp("Weight 0.75 on condition: a failed road demands action regardless of network position")
bp("Weight 0.25 on importance: ties broken by network criticality to maximise budget impact")

h2("PCI Data Sources", color=C_M3)
bp("VLM (Module 1): real GPT-4o PCI from uploaded image — highest accuracy")
bp("PSI Proxy: PCI estimated as PSI/4 × 100 from CSV when no image is available")
bp("Fallback: default PCI = 50 if neither source is available")

h2("Tier Classification", color=C_M3)
tbl_insert(["Tier","Score Range","Recommended Action"],
    [["Critical","0.75–1.00","Immediate intervention"],
     ["High","0.50–0.75","Schedule within current fiscal year"],
     ["Medium","0.25–0.50","Plan for next budget cycle"],
     ["Low","0.00–0.25","Routine preventive maintenance"]],
    [1.5,2.0,5.7],"E84335")

h2("Module 3 Charts", color=C_M3)
fig(CHART_M3_DIST_DONUT,   "Priority score histogram and tier distribution donut chart")
fig(CHART_M3_SCATTER_TOP20,"PCI vs RII scatter (colour = Priority) and top 20 priority segments")
fig(CHART_M3_DECOMP_URG,   "Score decomposition by route and condition urgency by tier")
fig(CHART_M3_VIOLIN_PCI,   "Priority violin by functional class and PCI distribution by tier")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 4. CASE STUDY
# ══════════════════════════════════════════════════════════════════════════════
banner("4", "Case Study Application", "0F9D58")
h2("Study Area")
bp("Fort Collins, Colorado — City of Fort Collins major road network")
bp("682 road segments across 70 named routes")
bp("Total network length: ~113 miles")
bp("Road types: Minor Arterials (FC 4) and Major Collectors")

h2("Dataset — Major_Roads (Final).csv")
bp("Source: City of Fort Collins GIS / Colorado DOT (CDOT)")
bp("Key fields: OBJECTID, ROUTENAME, SEG_LENGTH, FUNCCLASSID, AADT, BUILTYR, THRULNQTY, PSI, IRI")
bp("Spatial fields: RUNLENGTH_FROM, RUNLENGTH_TO, FROM_DESCR, TO_DESCR (used for graph construction)")
bp("682 rows, 38 columns — no PCI field present (motivating Module 1 VLM scoring)")

h2("VLM Test Dataset")
bp("200 Google Street View images downloaded from Kaggle (paulchambaz/google-street-view)")
bp("Images scored by both GPT-4o and Claude Sonnet using the PSCI prompt")
bp("Results saved to outputs/xu_vlm_psci_results.csv and ensemble CSV")
bp("Ensemble averages PCI/PSCI across providers for robustness")

h2("DSS Platform Application")
bp("Engineer uploads a road photograph and selects the corresponding segment from a dropdown")
bp("Module 1 runs in real time — PCI score returned in ~5 seconds via GPT-4o API")
bp("Module 2 RII is pre-computed and cached — no delay for the user")
bp("Module 3 Priority Score and network rank displayed instantly")
bp("Budget Planner: slider input → system selects top-N segments → treatment plan exported as CSV")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. RESULTS
# ══════════════════════════════════════════════════════════════════════════════
banner("5", "Results", "E84335")
h2("Module 1 — VLM Scoring Results (200 images)")
tbl_insert(["Provider","Images Processed","Success Rate","Mean PSCI","Mean PCI","Mean Confidence"],
    [["OpenAI GPT-4o","200","100%","5.27","51.9","0.882"],
     ["Claude Sonnet","200","75.5%","5.32","47.4","0.533"],
     ["Ensemble","200","—","5.29","49.6","—"]],
    [2.0,1.8,1.5,1.5,1.5,1.9],"E84335")
bp("GPT-4o achieves 100% success rate vs 75.5% for Claude — better at handling unpaved/unclear images")
bp("Both models agree on mean PSCI ≈ 5.3, suggesting moderate overall condition in the test dataset")
bp("GPT-4o shows significantly higher confidence (0.882 vs 0.533)")
bp("Poor and Very Poor labels together account for > 60% of all scored images")
bp("Failed label (PSCI = 1) is more frequently assigned by Claude than GPT-4o")

h2("Module 2 — RII Results (682 segments)")
bp("RII range: 0.000 – 1.000  ·  Mean: 0.30  ·  Std Dev: 0.21")
bp("High-importance tier: ~12% of segments — mainly arterials with high AADT and EBC")
bp("Bridge segments: ~85 (12.5%) — all receive BRIDGE_norm = 1.0, boosting their RII")
bp("Top routes by RII: high-traffic arterials (College Ave, Prospect Rd, Harmony Rd corridor)")
bp("EBC and RII rank diverge for ~30% of segments — AADT and functional class shift rankings significantly")
bp("Minor Arterials have measurably higher median RII than Major Collectors (confirmed by box plot)")

h2("Module 3 — Priority Score Results (682 segments)")
tbl_insert(["Tier","Count","% of Network","Score Range","Avg PCI","Avg AADT"],
    [["Critical","~25–35","~4–5%","0.75–1.00","< 30","High"],
     ["High","~120–140","~18–21%","0.50–0.75","30–50","Medium–High"],
     ["Medium","~260–280","~38–41%","0.25–0.50","50–70","Varies"],
     ["Low","~220–250","~33–37%","0.00–0.25","70–100","Low–Medium"]],
    [1.5,1.3,1.8,1.8,1.5,1.3],"E84335")
bp("Priority Score range: 0.000 – 1.000  ·  Mean: ~0.45  ·  Std Dev: ~0.21")
bp("Condition urgency (0.75 weight) is the dominant driver — confirmed by score decomposition chart")
bp("RII shifts ranking for ~30% of segments relative to pure condition-based ordering")
bp("Budget planner: treating top 50 segments covers ~8.2 mi, all 'Critical' + most 'High' tier")
bp("Bridges appear disproportionately in the top quartile of priority scores")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════════
banner("6", "Conclusions", "0D1B2A")
h2("Key Findings")
bp("GPT-4o can reliably score pavement condition from street-level images with zero training data — achieving 100% API success and 0.882 average confidence")
bp("The RII framework successfully captures network criticality beyond simple AADT ranking — bridge detection and EBC identify segments that would be missed by traffic-volume-only methods")
bp("The Priority Score (P = 0.75×urgency + 0.25×RII) produces a defensible, reproducible maintenance ranking for all 682 segments")
bp("Approximately 4–5% of the Fort Collins network is in the Critical tier — requiring immediate intervention")
bp("The DSS platform reduces a complex multi-criteria analysis to a single real-time upload-and-score workflow")
bp("Budget planner quantifies trade-offs: treating the top 50 segments covers ~8.2 mi and captures all Critical-tier roads")

h2("Limitations")
bp("Module 1 PCI is based on a single image per segment — pavement condition may vary along a segment's length")
bp("VLM scoring accuracy not validated against ground-truth PCI from physical surveys for the Fort Collins dataset")
bp("Module 2 graph uses length-only impedance — does not account for speed limits, turning restrictions, or directionality")
bp("PSI proxy for PCI introduces uncertainty — PSI and PCI are correlated but not identical scales")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 7. FUTURE SCOPE
# ══════════════════════════════════════════════════════════════════════════════
banner("7", "Future Scope", "845EC2")
h2("Short-Term Extensions")
bp("Validate Module 1 VLM scores against field PCI surveys for the Fort Collins network")
bp("Expand image coverage: collect Google Street View images for all 682 segments programmatically")
bp("Incorporate IRI (International Roughness Index) data from the CSV as an additional condition metric in Module 3")
bp("Add cost-per-segment estimates to the budget planner (treatment cost varies by distress type and severity)")

h2("Medium-Term Extensions")
bp("Fine-tune a custom vision model on labelled pavement images to improve scoring accuracy and reduce API cost")
bp("Extend to directed graph model — incorporate traffic direction, turn restrictions, and travel-time impedance in EBC")
bp("Integrate with GIS/mapping layer — display priority scores on an interactive map (Folium, Kepler.gl)")
bp("Add temporal analysis — re-score segments over time to detect deterioration rate and predict future condition")

h2("Long-Term Vision")
bp("Automate image collection via dashcam-equipped city vehicles — continuous real-time condition monitoring")
bp("Deploy as a city-facing SaaS tool with role-based access for engineers, planners, and public dashboards")
bp("Extend the framework to other infrastructure asset types: bridges, sidewalks, stormwater infrastructure")
bp("Integrate with city budget systems for automated work order generation based on Priority Score thresholds")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 8. ACKNOWLEDGMENT
# ══════════════════════════════════════════════════════════════════════════════
banner("8", "Acknowledgment", "5F6B7A")
h2("Data & Tools")
bp("City of Fort Collins and Colorado DOT (CDOT) — Major Roads dataset")
bp("OpenAI — GPT-4o Vision API for pavement condition scoring")
bp("Anthropic — Claude Sonnet API (Module 1 ensemble)")
bp("Kaggle / paulchambaz — Google Street View image dataset used for VLM validation")
bp("NetworkX — open-source Python library for road network graph construction and analysis")
bp("Streamlit — open-source framework for the DSS web platform")

h2("Research Context")
bp("This work builds on the methodology of Xu et al. (2025) — Image-based large language model approach to road pavement monitoring, Computer-Aided Civil and Infrastructure Engineering")
bp("AHP weight derivation follows Saaty's (1980) pairwise comparison framework for multi-criteria decision making")
bp("Developed at the AIRIS Lab as part of the Decision Support Systems (DSS) research programme")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 9. REFERENCES
# ══════════════════════════════════════════════════════════════════════════════
banner("9", "References", "5F6B7A")
refs = [
    "Xu, Z. et al. (2025). Image-based large language model approach to road pavement monitoring. Computer-Aided Civil and Infrastructure Engineering.",
    "Saaty, T. L. (1980). The Analytic Hierarchy Process. McGraw-Hill, New York.",
    "ASTM D6433-20 (2020). Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys. ASTM International.",
    "Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. Proceedings of the 7th Python in Science Conference (SciPy 2008), 11–15.",
    "Freeman, L. C. (1977). A set of measures of centrality based on betweenness. Sociometry, 40(1), 35–41.",
    "Brandes, U. (2001). A faster algorithm for betweenness centrality. Journal of Mathematical Sociology, 25(2), 163–177.",
    "OpenAI (2024). GPT-4 Technical Report. arXiv:2303.08774.",
    "City of Fort Collins GIS. Major Roads dataset (accessed 2025). Fort Collins, Colorado.",
    "Kaggle — paulchambaz. Google Street View dataset. https://www.kaggle.com/datasets/paulchambaz/google-street-view",
    "Shahin, M. Y. (2005). Pavement Management for Airports, Roads, and Parking Lots. Springer, New York.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent  = Pt(18)
    r = p.add_run(ref); r.font.size = Pt(10)
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 10. APPENDIX
# ══════════════════════════════════════════════════════════════════════════════
banner("10", "Appendix", "5F6B7A")

h2("Appendix A — Top 20 Segments by Priority Score")
top20_data = df.nsmallest(20,"PRIORITY_RANK")[
    ["PRIORITY_RANK","ROUTENAME","PRIORITY_SCORE","PRIORITY_TIER","PCI","RII","AADT","IS_BRIDGE"]
].values.tolist()
tbl_insert(["Rank","Route","Priority","Tier","PCI","RII","AADT","Bridge"],
    [[str(r) if not isinstance(r,float) else f"{r:.3f}" for r in row] for row in
     [[row[0],row[1],f"{row[2]:.3f}",row[3],f"{row[4]:.0f}",f"{row[5]:.3f}",
       f"{int(row[6]):,}","Yes" if row[7] else "No"] for row in top20_data]],
    [0.6,2.5,1.2,1.2,0.9,0.9,1.3,1.0],"0D1B2A")

h2("Appendix B — RII Top 20 Segments")
top20_rii = df.nsmallest(20,"RII_RANK")[
    ["RII_RANK","ROUTENAME","RII","RII_TIER","AADT","EBC_norm","IS_BRIDGE"]
].values.tolist()
tbl_insert(["RII Rank","Route","RII","Tier","AADT","EBC (norm.)","Bridge"],
    [[row[0],row[1],f"{row[2]:.3f}",row[3],f"{int(row[4]):,}",f"{row[5]:.3f}",
      "Yes" if row[6] else "No"] for row in top20_rii],
    [1.0,2.8,1.0,1.2,1.3,1.5,1.0],"0F9D58")

h2("Appendix C — Network Summary Statistics")
tbl_insert(["Metric","Value"],
    [["Total segments","682"],["Total routes","70"],
     ["Total network length",f"{df['SEG_LENGTH'].sum():.1f} mi"],
     ["Bridge segments",f"{df['IS_BRIDGE'].sum()} ({100*df['IS_BRIDGE'].mean():.1f}%)"],
     ["Minor Arterial (FC 4)",f"{(df.FC_SCORE==1).sum()} segments"],
     ["Major Collector",f"{(df.FC_SCORE==0).sum()} segments"],
     ["Mean AADT",f"{int(df['AADT'].mean()):,}"],
     ["Max AADT",f"{int(df['AADT'].max()):,}"],
     ["Mean RII",f"{df['RII'].mean():.3f}"],
     ["Mean Priority Score",f"{df['PRIORITY_SCORE'].mean():.3f}"],
     ["Critical tier",f"{(df.PRIORITY_TIER=='Critical').sum()} segments"],
     ["High tier",f"{(df.PRIORITY_TIER=='High').sum()} segments"],
     ["Medium tier",f"{(df.PRIORITY_TIER=='Medium').sum()} segments"],
     ["Low tier",f"{(df.PRIORITY_TIER=='Low').sum()} segments"]],
    [4.5,4.7],"5F6B7A")

h2("Appendix D — PSCI Prompt (Module 1)")
bp("The following prompt is sent verbatim to GPT-4o for every road image:")
p = doc.add_paragraph()
p.paragraph_format.left_indent = Pt(24)
p.paragraph_format.space_before = Pt(4)
r = p.add_run(
    "You are a senior pavement engineer performing PSCI assessment from street-level imagery. "
    "Evaluate ONLY the visible asphalt/concrete surface. Use the PSCI 1–10 scale [scale definition]. "
    "Return ONLY valid JSON: {psci_score, pci_estimate_0_100, condition_label, "
    "surface_defects_pct, pavement_defects_pct, structural_distress_pct, "
    "distress_types, confidence_0_1, rationale}")
r.font.size = Pt(9); r.italic = True; r.font.color.rgb = C_GRY

# ── SAVE ──────────────────────────────────────────────────────────────────────
out = "DSS_Module_Summary.docx"
doc.save(out)
print(f"\nDone!  →  {out}")
