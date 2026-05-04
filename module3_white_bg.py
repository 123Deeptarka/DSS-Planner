import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as mgrid
from matplotlib.colors import LinearSegmentedColormap
import os, re

# ── White background colour palette ──────────────────────────────────────────
BG    = 'white'; PANEL = '#f7f9fc'; GRID  = '#d0d7de'
BLACK = '#1a1a2e'; MUTED = '#555555'
TEAL   = '#00897b'; CORAL  = '#e53935'; AMBER  = '#f9a825'
PURPLE = '#6a1b9a'; BLUE   = '#1565c0'
TIER_C = {'Critical': CORAL, 'High': AMBER, 'Medium': TEAL, 'Low': BLUE}

plt.rcParams.update({
    'figure.facecolor': BG,   'axes.facecolor': PANEL,
    'axes.edgecolor':   GRID, 'axes.labelcolor': BLACK,
    'axes.titlecolor':  BLACK,'xtick.color': MUTED,
    'ytick.color':      MUTED,'grid.color': GRID,
    'text.color':       BLACK,'font.family': 'sans-serif',
})

M2_RII_CSV = 'module2_rii_scores.csv'
M1_CSV     = 'outputs/xu_vlm_psci_results_ensemble.csv'
ROADS_CSV  = 'Major_Roads (Final).csv'
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

W_COND = 0.75
W_IMP  = 0.25

def norm(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)

# ── Load Module 2 RII ─────────────────────────────────────────────────────────
rii_df = pd.read_csv(M2_RII_CSV)

# ── Load / simulate PCI ───────────────────────────────────────────────────────
def extract_oid(path):
    m = re.match(r'(?:SEG_?|seg_?)(\d+)', os.path.basename(str(path)), re.IGNORECASE)
    return int(m.group(1)) if m else None

if os.path.exists(M1_CSV):
    m1 = pd.read_csv(M1_CSV)
    m1['OBJECTID'] = m1['image'].apply(extract_oid)
    m1 = m1.dropna(subset=['OBJECTID','pci_estimate_0_100'])
    m1['OBJECTID'] = m1['OBJECTID'].astype(int)
    pci_seg = (m1.groupby('OBJECTID')['pci_estimate_0_100']
                 .mean().reset_index()
                 .rename(columns={'pci_estimate_0_100': 'PCI'}))
    pci_seg['PCI_SOURCE'] = 'VLM (Module 1)'
else:
    roads = pd.read_csv(ROADS_CSV)
    rng = np.random.default_rng(42)
    roads['PCI'] = ((roads['PSI'] / 4) * 100
                    + rng.normal(0, 8, len(roads))).clip(0, 100).round(1)
    pci_seg = roads[['OBJECTID','PCI']].copy()
    pci_seg['PCI_SOURCE'] = 'Simulated (PSI proxy)'

# ── Merge ─────────────────────────────────────────────────────────────────────
df = rii_df.merge(pci_seg, on='OBJECTID', how='left')
if df['PCI'].isna().any():
    roads_fb = pd.read_csv(ROADS_CSV, usecols=['OBJECTID','PSI'])
    df = df.merge(roads_fb, on='OBJECTID', how='left')
    mask = df['PCI'].isna()
    df.loc[mask, 'PCI'] = (df.loc[mask, 'PSI'] / 4 * 100).clip(0, 100)
    df.loc[mask, 'PCI_SOURCE'] = 'Fallback (PSI)'
    df.drop(columns=['PSI'], inplace=True, errors='ignore')

# ── Priority Score ────────────────────────────────────────────────────────────
df['PCI_norm']       = df['PCI'] / 100.0
df['COND_URGENCY']   = 1 - df['PCI_norm']
df['PRIORITY_RAW']   = W_COND * df['COND_URGENCY'] + W_IMP * df['RII']
df['PRIORITY_SCORE'] = norm(df['PRIORITY_RAW'])
df['PRIORITY_RANK']  = df['PRIORITY_SCORE'].rank(ascending=False, method='first').astype(int)
df['PRIORITY_TIER']  = pd.cut(
    df['PRIORITY_SCORE'],
    bins=[0, 0.25, 0.50, 0.75, 1.001],
    labels=['Low','Medium','High','Critical'],
    include_lowest=True
)

tier_order = ['Critical','High','Medium','Low']
tc = df['PRIORITY_TIER'].value_counts()
pri_cmap = LinearSegmentedColormap.from_list('pri', [BLUE, TEAL, AMBER, CORAL])

# ── Dashboard ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 20), facecolor=BG)
gs  = mgrid.GridSpec(3, 3, figure=fig, hspace=0.44, wspace=0.35)

def style(ax, title, xl='', yl=''):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=BLACK, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xl, color=MUTED, fontsize=9)
    ax.set_ylabel(yl, color=MUTED, fontsize=9)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, alpha=0.4, color=GRID)

# 1. Priority distribution
ax1 = fig.add_subplot(gs[0,0])
counts, edges = np.histogram(df['PRIORITY_SCORE'], bins=30)
ctrs = (edges[:-1]+edges[1:])/2
ax1.bar(ctrs, counts, width=np.diff(edges),
        color=[pri_cmap(v) for v in ctrs], edgecolor=BG, linewidth=0.4)
for th, lbl, col in [(0.25,'Low|Med',TEAL),(0.50,'Med|High',AMBER),(0.75,'High|Crit',CORAL)]:
    ax1.axvline(th, color=col, linestyle='--', lw=1.4, alpha=0.9, label=lbl)
ax1.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style(ax1, 'Priority Score Distribution (682 segments)', 'Score (0–1)', 'Count')

# 2. Tier donut
ax2 = fig.add_subplot(gs[0,1])
sizes = [tc.get(t,0) for t in tier_order]
wedges, _, ats = ax2.pie(sizes, labels=tier_order,
    colors=[TIER_C[t] for t in tier_order],
    autopct='%1.0f%%', startangle=90,
    wedgeprops=dict(width=0.52, edgecolor=BG, linewidth=2),
    textprops={'color': BLACK, 'fontsize': 9}, pctdistance=0.75)
for at in ats: at.set_fontsize(9)
ax2.text(0, 0, f'{len(df)}\nsegs', ha='center', va='center',
         color=BLACK, fontsize=10, fontweight='bold')
ax2.set_facecolor(BG)
ax2.set_title('Priority Tier Distribution', color=BLACK, fontsize=11, fontweight='bold', pad=10)

# 3. PCI vs RII scatter
ax3 = fig.add_subplot(gs[0,2])
sc3 = ax3.scatter(df['PCI'], df['RII'], c=df['PRIORITY_SCORE'],
                  cmap=pri_cmap, s=25, alpha=0.75, edgecolors='none', vmin=0, vmax=1)
cb3 = fig.colorbar(sc3, ax=ax3, fraction=0.04, pad=0.02)
cb3.set_label('Priority Score', color=MUTED, fontsize=8)
cb3.ax.tick_params(colors=MUTED, labelsize=7)
for x, y, lbl in [(15,0.85,'Critical\n(poor+important)'),(85,0.85,'Maintain\n(good+important)'),
                   (15,0.08,'Monitor\n(poor+less imp.)'),(85,0.08,'OK\n(good+less imp.)')]:
    ax3.text(x, y, lbl, color=MUTED, fontsize=6.5, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.2', facecolor=PANEL, alpha=0.8, edgecolor=GRID))
ax3.axvline(50, color=MUTED, linestyle=':', lw=0.8, alpha=0.5)
ax3.axhline(0.5, color=MUTED, linestyle=':', lw=0.8, alpha=0.5)
style(ax3, 'PCI vs RII\n(color = Priority Score)', 'PCI (0–100)', 'RII (0–1)')

# 4. Top 20 segments
ax4 = fig.add_subplot(gs[1,0])
top20 = df.nlargest(20,'PRIORITY_SCORE').sort_values('PRIORITY_SCORE')
bars4 = ax4.barh(range(20), top20['PRIORITY_SCORE'],
                 color=[TIER_C[t] for t in top20['PRIORITY_TIER']],
                 height=0.7, edgecolor=BG, linewidth=0.4)
ax4.set_yticks(range(20))
ax4.set_yticklabels(top20['ROUTENAME'].str[:18], fontsize=7, color=BLACK)
for i, (bar, sc) in enumerate(zip(bars4, top20['PRIORITY_SCORE'])):
    ax4.text(sc+0.005, i, f'{sc:.3f}', va='center', color=MUTED, fontsize=7)
ax4.set_xlim(0, 1.08)
patches = [mpatches.Patch(color=TIER_C[t], label=t) for t in tier_order]
ax4.legend(handles=patches, fontsize=7, facecolor=PANEL, edgecolor=GRID, loc='lower right')
style(ax4, 'Top 20 Segments by Priority', 'Priority Score', '')
ax4.grid(axis='y', alpha=0)

# 5. Score decomposition
ax5 = fig.add_subplot(gs[1,1])
rp = df.groupby('ROUTENAME').agg(
    Priority=('PRIORITY_SCORE','mean'),
    Cond=('COND_URGENCY','mean'),
    Imp=('RII','mean')
).sort_values('Priority', ascending=False).head(15)
x = np.arange(len(rp)); w = 0.35
ax5.barh(x+w/2, rp['Cond']*W_COND, height=w, color=CORAL, alpha=0.85,
         label=f'Condition ×{W_COND}', edgecolor=BG)
ax5.barh(x-w/2, rp['Imp']*W_IMP,   height=w, color=PURPLE, alpha=0.85,
         label=f'Importance ×{W_IMP}', edgecolor=BG)
ax5.set_yticks(x)
ax5.set_yticklabels(rp.index.str[:18], fontsize=7, color=BLACK)
ax5.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style(ax5, 'Score Decomposition\n(Top 15 Routes)', 'Weighted Contribution', '')
ax5.grid(axis='y', alpha=0)

# 6. RII rank vs Priority rank
ax6 = fig.add_subplot(gs[1,2])
sc6 = ax6.scatter(df['RII_RANK'], df['PRIORITY_RANK'],
                  c=df['PRIORITY_SCORE'], cmap=pri_cmap, s=18,
                  alpha=0.65, edgecolors='none', vmin=0, vmax=1)
cb6 = fig.colorbar(sc6, ax=ax6, fraction=0.04, pad=0.02)
cb6.set_label('Priority Score', color=MUTED, fontsize=8)
cb6.ax.tick_params(colors=MUTED, labelsize=7)
mx = len(df)
ax6.plot([1,mx],[1,mx],'--', color=MUTED, lw=0.8, alpha=0.6, label='No change')
ax6.invert_xaxis(); ax6.invert_yaxis()
ax6.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style(ax6, 'RII Rank vs Priority Rank\n(PCI shifts dots off the line)', 'RII Rank', 'Priority Rank')

# 7. Condition urgency by tier
ax7 = fig.add_subplot(gs[2,0])
for t in tier_order:
    vals = df[df['PRIORITY_TIER']==t]['COND_URGENCY']
    if len(vals) > 0:
        ax7.hist(vals, bins=20, alpha=0.65, color=TIER_C[t], label=t, density=True)
ax7.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style(ax7, 'Condition Urgency by Tier\n(1 − PCI_norm)', 'Condition Urgency', 'Density')

# 8. Priority by functional class violin
ax8 = fig.add_subplot(gs[2,1])
art  = df[df['FUNCCLASSID'].str.contains('4')]['PRIORITY_SCORE'].values
col_ = df[~df['FUNCCLASSID'].str.contains('4')]['PRIORITY_SCORE'].values
vp = ax8.violinplot([col_, art], positions=[0,1], showmedians=True, showextrema=True)
for pc, c in zip(vp['bodies'], [BLUE, AMBER]):
    pc.set_facecolor(c); pc.set_alpha(0.7)
vp['cmedians'].set_color(BLACK); vp['cmedians'].set_linewidth(2)
for k in ['cmaxes','cmins','cbars']: vp[k].set_color(MUTED)
ax8.set_xticks([0,1])
ax8.set_xticklabels([f'Major Collector\n(n={len(col_)})', f'Minor Arterial\n(n={len(art)})'],
                    color=BLACK, fontsize=9)
ax8.set_ylim(0, 1.05)
style(ax8, 'Priority by Functional Class', '', 'Priority Score')

# 9. PCI distribution by tier
ax9 = fig.add_subplot(gs[2,2])
for t in tier_order:
    vals = df[df['PRIORITY_TIER']==t]['PCI']
    if len(vals) > 0:
        ax9.hist(vals, bins=20, alpha=0.65, color=TIER_C[t], label=t, density=True)
ax9.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style(ax9, 'PCI Distribution by Tier', 'PCI (0–100)', 'Density')

fig.suptitle(
    'Module 3 — Segment Priority Score (0–1)\n'
    'Fort Collins Major Roads  |  PCI (M1) × 0.75  +  RII (M2) × 0.25',
    color=BLACK, fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
out_path = f'{OUTPUT_DIR}/module3_priority_dashboard_white.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f"Saved: {out_path}")
