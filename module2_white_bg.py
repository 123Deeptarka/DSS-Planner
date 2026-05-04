import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── White background colour palette ──────────────────────────────────────────
BG    = 'white'; PANEL = '#f7f9fc'; GRID  = '#d0d7de'
BLACK = '#1a1a2e'; MUTED = '#555555'
TEAL   = '#00897b'; CORAL  = '#e53935'; AMBER  = '#f9a825'
PURPLE = '#6a1b9a'; BLUE   = '#1565c0'; GREEN  = '#2e7d32'; PINK = '#c2185b'

TIER_COLORS   = {'Low': BLUE, 'Medium': AMBER, 'High': CORAL}
FACTOR_COLORS = [TEAL, BLUE, PURPLE, PINK, AMBER, GREEN]

plt.rcParams.update({
    'figure.facecolor': BG,   'axes.facecolor': PANEL,
    'axes.edgecolor':   GRID, 'axes.labelcolor': BLACK,
    'axes.titlecolor':  BLACK,'xtick.color': MUTED,
    'ytick.color':      MUTED,'grid.color': GRID,
    'text.color':       BLACK,'font.family': 'sans-serif',
})

ROADS_CSV = 'Major_Roads (Final).csv'

# ── Load & engineer features ──────────────────────────────────────────────────
df = pd.read_csv(ROADS_CSV)
df['PAVEMENT_AGE'] = 2025 - df['BUILTYR'].fillna(df['BUILTYR'].median()).clip(1950, 2025)
df['FC_SCORE']    = df['FUNCCLASSID'].apply(lambda x: 1.0 if '4' in str(x) else 0.0)
df['THRULNQTY']   = df['THRULNQTY'].clip(2, 4)

def norm(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)

df['AADT_norm'] = norm(df['AADT'])
df['FC_norm']   = df['FC_SCORE']
df['THRU_norm'] = norm(df['THRULNQTY'])
df['AGE_norm']  = norm(df['PAVEMENT_AGE'])

# ── Build graph ───────────────────────────────────────────────────────────────
df['node_from'] = list(zip(df['ROUTENAME'], df['RUNLENGTH_FROM'].round(3)))
df['node_to']   = list(zip(df['ROUTENAME'], df['RUNLENGTH_TO'].round(3)))
df['impedance'] = df['SEG_LENGTH']

G = nx.Graph()
route_names = set(df['ROUTENAME'])
for _, row in df.iterrows():
    G.add_edge(row['node_from'], row['node_to'],
               objectid=int(row['OBJECTID']), weight=float(row['impedance']))

cross = 0
for _, row in df.iterrows():
    for dc, mc in [('FROM_DESCR','RUNLENGTH_FROM'),('TO_DESCR','RUNLENGTH_TO')]:
        desc = row[dc]
        if pd.notna(desc) and isinstance(desc, str):
            matched = [r for r in route_names if r.split()[0] in desc or desc.strip() in r]
            for match in matched[:1]:
                tn = (row['ROUTENAME'], round(row[mc], 3))
                ms = df[df['ROUTENAME'] == match]
                if not ms.empty:
                    all_mp = pd.concat([ms['RUNLENGTH_FROM'], ms['RUNLENGTH_TO']]).unique()
                    cn = (match, round(float(all_mp.min()), 3))
                    if tn != cn and not G.has_edge(tn, cn):
                        G.add_edge(tn, cn, objectid=-1, weight=0.001)
                        cross += 1

G_main = G.subgraph(max(nx.connected_components(G), key=len)).copy()

# ── EBC & Bridge ──────────────────────────────────────────────────────────────
print("Computing EBC...")
ebc     = nx.edge_betweenness_centrality(G_main, weight='weight', normalized=True)
bridges = set(frozenset(e) for e in nx.bridges(G_main))

ebc_map, bridge_map = {}, {}
for u, v, d in G_main.edges(data=True):
    oid = d['objectid']
    if oid <= 0: continue
    ebc_map[oid]    = ebc.get((u,v), ebc.get((v,u), 0.0))
    bridge_map[oid] = int(frozenset((u,v)) in bridges)

df['EBC']         = df['OBJECTID'].map(ebc_map).fillna(0)
df['IS_BRIDGE']   = df['OBJECTID'].map(bridge_map).fillna(0).astype(int)
df['EBC_norm']    = norm(df['EBC'])
df['BRIDGE_norm'] = df['IS_BRIDGE'].astype(float)

# ── AHP Weights & RII ────────────────────────────────────────────────────────
LABELS  = ['AADT', 'Func. Class', 'EBC (graph)', 'Bridge (graph)', 'Through Lanes', 'Pave. Age']
WEIGHTS = np.array([0.3825, 0.2504, 0.1596, 0.1006, 0.0641, 0.0428])
FACTOR_COLS = ['AADT_norm','FC_norm','EBC_norm','BRIDGE_norm','THRU_norm','AGE_norm']

df['RII_raw'] = sum(w * df[c] for w, c in zip(WEIGHTS, FACTOR_COLS))
df['RII']     = norm(df['RII_raw'])
df['RII_TIER'] = pd.cut(df['RII'], bins=[0,0.33,0.66,1.001],
                         labels=['Low','Medium','High'], include_lowest=True)
df['RII_RANK'] = df['RII'].rank(ascending=False, method='first').astype(int)
df['EBC_rank'] = df['EBC'].rank(ascending=False, method='first')

for w, c, lbl in zip(WEIGHTS, FACTOR_COLS, LABELS):
    df[f'CONTRIB_{lbl}'] = w * df[c]

# ── Dashboard ─────────────────────────────────────────────────────────────────
rii_cmap = LinearSegmentedColormap.from_list('rii', [BLUE, AMBER, CORAL])
fig = plt.figure(figsize=(22, 20), facecolor=BG)
gs  = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=BLACK, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, alpha=0.4, color=GRID)

# 1. AHP Weight Bar
ax1 = fig.add_subplot(gs[0,0])
sidx = np.argsort(WEIGHTS)
bars1 = ax1.barh([LABELS[i] for i in sidx], [WEIGHTS[i] for i in sidx],
                 color=[FACTOR_COLORS[i] for i in sidx], height=0.6,
                 edgecolor=BG, linewidth=0.5)
for bar, w in zip(bars1, [WEIGHTS[i] for i in sidx]):
    ax1.text(w+0.005, bar.get_y()+bar.get_height()/2,
             f'{w:.4f}', va='center', color=BLACK, fontsize=8)
ax1.set_xlim(0, 0.46)
style_ax(ax1, 'AHP Factor Weights (RII)', 'Weight', '')
ax1.grid(axis='y', alpha=0)

# 2. RII Histogram
ax2 = fig.add_subplot(gs[0,1])
counts, edges = np.histogram(df['RII'], bins=30)
ctrs = (edges[:-1]+edges[1:])/2
ax2.bar(ctrs, counts, width=np.diff(edges),
        color=[rii_cmap(v) for v in ctrs], edgecolor=BG, linewidth=0.4)
ax2.axvline(0.33, color=AMBER, linestyle='--', lw=1.4, alpha=0.9, label='Low|Med')
ax2.axvline(0.66, color=CORAL, linestyle='--', lw=1.4, alpha=0.9, label='Med|High')
ax2.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style_ax(ax2, 'RII Score Distribution (682 segments)', 'RII (0–1)', 'Count')

# 3. Tier Donut
ax3 = fig.add_subplot(gs[0,2])
tier_counts = df['RII_TIER'].value_counts()
tier_order  = ['High','Medium','Low']
sizes  = [tier_counts.get(t,0) for t in tier_order]
wedges, _, ats = ax3.pie(sizes, labels=tier_order,
    colors=[TIER_COLORS[t] for t in tier_order],
    autopct='%1.0f%%', startangle=90,
    wedgeprops=dict(width=0.52, edgecolor=BG, linewidth=2),
    textprops={'color': BLACK, 'fontsize': 9}, pctdistance=0.75)
for at in ats: at.set_fontsize(9)
ax3.text(0, 0, f'{len(df)}\nsegs', ha='center', va='center',
         color=BLACK, fontsize=10, fontweight='bold')
ax3.set_facecolor(BG)
ax3.set_title('RII Tier Distribution', color=BLACK, fontsize=11, fontweight='bold', pad=10)

# 4. Top 20 Routes
ax4 = fig.add_subplot(gs[1,0])
route_rii = df.groupby('ROUTENAME')['RII'].mean().sort_values(ascending=True).tail(20)
ax4.barh(range(len(route_rii)), route_rii.values,
         color=[rii_cmap(v) for v in route_rii.values], height=0.7,
         edgecolor=BG, linewidth=0.4)
ax4.set_yticks(range(len(route_rii)))
ax4.set_yticklabels(route_rii.index, fontsize=7, color=BLACK)
for i, v in enumerate(route_rii.values):
    ax4.text(v+0.01, i, f'{v:.2f}', va='center', color=MUTED, fontsize=7)
ax4.set_xlim(0, 1.0)
style_ax(ax4, 'Top 20 Routes by Mean RII', 'Mean RII Score', '')
ax4.grid(axis='y', alpha=0)

# 5. AADT vs EBC Scatter
ax5 = fig.add_subplot(gs[1,1])
sc = ax5.scatter(df['AADT']/1000, df['EBC_norm'],
                 c=df['RII'], cmap=rii_cmap,
                 s=df['RII']*120+15, alpha=0.75, edgecolors='none', vmin=0, vmax=1)
cb = fig.colorbar(sc, ax=ax5, fraction=0.04, pad=0.02)
cb.set_label('RII Score', color=MUTED, fontsize=8)
cb.ax.tick_params(colors=MUTED, labelsize=7)
for _, row in df.nlargest(5,'RII').iterrows():
    ax5.annotate(row['ROUTENAME'].split()[0],
                 (row['AADT']/1000, row['EBC_norm']),
                 xytext=(5,3), textcoords='offset points',
                 fontsize=6.5, color=BLACK, alpha=0.9)
style_ax(ax5, 'AADT vs Network Centrality (EBC)\ncolor & size = RII',
         'AADT (thousands)', 'EBC (normalized)')

# 6. Factor Contributions Stacked Bar
ax6 = fig.add_subplot(gs[1,2])
top15 = df.nlargest(15,'RII')
contrib_cols = [f'CONTRIB_{l}' for l in LABELS]
contribs = top15[contrib_cols].values
bottom = np.zeros(15)
for i, (lbl, col) in enumerate(zip(['AADT','FC','EBC','Bridge','Lanes','Age'], FACTOR_COLORS)):
    ax6.barh(range(15), contribs[:,i], left=bottom,
             color=col, label=lbl, height=0.7, edgecolor=BG, linewidth=0.3)
    bottom += contribs[:,i]
ax6.set_yticks(range(15))
ax6.set_yticklabels([r[:16] for r in top15['ROUTENAME']], fontsize=7, color=BLACK)
ax6.legend(loc='lower right', fontsize=7, facecolor=PANEL, edgecolor=GRID, ncol=2)
style_ax(ax6, 'Factor Contributions (Top 15 Segments)', 'Score Contribution', '')
ax6.grid(axis='y', alpha=0)

# 7. Bridge vs Non-Bridge Violin
ax7 = fig.add_subplot(gs[2,0])
vp = ax7.violinplot([df[df['IS_BRIDGE']==0]['RII'].values,
                     df[df['IS_BRIDGE']==1]['RII'].values],
                    positions=[0,1], showmedians=True, showextrema=True)
for pc, col in zip(vp['bodies'], [BLUE, CORAL]):
    pc.set_facecolor(col); pc.set_alpha(0.7)
vp['cmedians'].set_color(BLACK); vp['cmedians'].set_linewidth(2)
for key in ['cmaxes','cmins','cbars']: vp[key].set_color(MUTED)
ax7.set_xticks([0,1])
ax7.set_xticklabels([f'Non-Bridge\n(n={(df.IS_BRIDGE==0).sum()})',
                     f'Bridge\n(n={df.IS_BRIDGE.sum()})'], color=BLACK, fontsize=9)
ax7.set_ylim(0, 1.05)
ax7.legend(handles=[mpatches.Patch(color=BLUE, label='Non-Bridge'),
                    mpatches.Patch(color=CORAL, label='Bridge')],
           fontsize=8, facecolor=PANEL, edgecolor=GRID)
style_ax(ax7, 'RII: Bridge vs Non-Bridge', '', 'RII Score')

# 8. Functional Class Boxplot
ax8 = fig.add_subplot(gs[2,1])
bp = ax8.boxplot([df[df['FC_SCORE']==0]['RII'].values,
                  df[df['FC_SCORE']==1]['RII'].values],
                 positions=[0,1], patch_artist=True, widths=0.5,
                 medianprops=dict(color=BLACK, linewidth=2),
                 whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                 flierprops=dict(marker='o', color=MUTED, markersize=3, alpha=0.5))
bp['boxes'][0].set_facecolor(BLUE);  bp['boxes'][0].set_alpha(0.75)
bp['boxes'][1].set_facecolor(AMBER); bp['boxes'][1].set_alpha(0.75)
ax8.set_xticks([0,1])
ax8.set_xticklabels([f'Major Collector\n(n={(df.FC_SCORE==0).sum()})',
                     f'Minor Arterial\n(n={(df.FC_SCORE==1).sum()})'],
                    color=BLACK, fontsize=9)
ax8.set_ylim(0, 1.05)
style_ax(ax8, 'RII by Functional Class', '', 'RII Score')

# 9. EBC Rank vs RII Rank
ax9 = fig.add_subplot(gs[2,2])
sc9 = ax9.scatter(df['EBC_rank'], df['RII_RANK'],
                  c=df['AADT'], cmap='plasma',
                  s=18, alpha=0.65, edgecolors='none')
cb9 = fig.colorbar(sc9, ax=ax9, fraction=0.04, pad=0.02)
cb9.set_label('AADT', color=MUTED, fontsize=8)
cb9.ax.tick_params(colors=MUTED, labelsize=7)
mx = max(df['EBC_rank'].max(), df['RII_RANK'].max())
ax9.plot([1,mx],[1,mx],'--', color=MUTED, linewidth=0.8, alpha=0.6, label='Perfect corr.')
ax9.invert_xaxis(); ax9.invert_yaxis()
ax9.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID)
style_ax(ax9, 'EBC Rank vs RII Rank\n(color = AADT, 1 = best)', 'EBC Rank', 'RII Rank')

fig.suptitle('Module 2 — Road Importance Index (RII)\n'
             'Fort Collins Major Roads | AHP + Graph Theory (EBC + Bridge Detection)',
             color=BLACK, fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
out_path = 'outputs/module2_rii_dashboard_white.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f"Saved: {out_path}")
