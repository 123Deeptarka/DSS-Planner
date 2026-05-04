"""
DSS Integrated Road Priority Analyzer
Connects: Module 1 (VLM PSCI) → Module 2 (RII) → Module 3 (Priority Score)

Run:
    streamlit run dss_integrated_app.py
"""

from __future__ import annotations

import base64, io, json, os, re, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import streamlit as st
from PIL import Image

warnings.filterwarnings("ignore")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

OPENAI_MODEL = "gpt-4o"
HERE         = Path(__file__).parent
DEFAULT_CSV  = HERE / "Major_Roads (Final).csv"

# Module 2 — AHP weights (from notebook)
AHP_WEIGHTS = np.array([0.3825, 0.2504, 0.1596, 0.1006, 0.0641, 0.0428])
AHP_LABELS  = ["AADT", "Func. Class", "EBC (graph)", "Bridge", "Through Lanes", "Pave. Age"]

# Module 3 — combination weights
W_COND, W_IMP = 0.75, 0.25

COND_COLORS = {
    "Excellent": "#2ecc71", "Very Good": "#27ae60", "Good":      "#f1c40f",
    "Fair":      "#e67e22", "Poor":      "#e74c3c", "Very Poor": "#c0392b",
    "Failed":    "#7f0000",
}
PRI_COLORS = {
    "Critical": "#e74c3c", "High": "#e67e22", "Medium": "#3498db", "Low": "#2ecc71",
}
PCI_BANDS = [
    (85, 100, "Excellent",  "#2ecc71"),
    (70,  84, "Very Good",  "#27ae60"),
    (55,  69, "Good",       "#f1c40f"),
    (40,  54, "Fair",       "#e67e22"),
    (25,  39, "Poor",       "#e74c3c"),
    (10,  24, "Very Poor",  "#c0392b"),
    ( 0,   9, "Failed",     "#7f0000"),
]

PSCI_PROMPT = r"""
You are a senior pavement engineer performing Pavement Surface Condition Index (PSCI) assessment from street-level road imagery.

Task:
Evaluate ONLY the visible asphalt/concrete pavement surface in the road lane area. Ignore sky, vehicles, sidewalks, vegetation, shadows, lane markings, water stains, camera blur, and non-road objects unless they hide the pavement.

Use this PSCI 1-10 scale:
10 = perfect condition, no visible defects.
9 = very good; minor surface defects only; raveling/bleeding <10%; no meaningful cracking or structural distress.
8 = good; moderate surface defects; raveling/bleeding 10-30%; little/no other defects.
7 = fair-good structure; extensive surface defects >30%; aged surface; little/no structural distress.
6 = fair; moderate other pavement defects; cracking <20%; surface distortion may require slight speed reduction; no structural distress.
5 = poor-fair; significant other pavement defects; cracking >20%; fair patching; localized structural distress <5 m^2 or isolated potholes.
4 = poor overall; structural distress present on 5-25%; rutting/alligator cracking/poor patching; short edge breakup/cracking; frequent potholes possible.
3 = poor overall; significant structural distress on 25-50%; continuous edge breakup/cracking; more frequent potholes.
2 = very poor overall; structural distress >50%; severe rutting >75 mm; extensive poor patching; many potholes; difficult to drive.
1 = failed; extensive structural distress; disintegrated pavement; many large/deep potholes; virtually undriveable.

Defect groups:
- surface_defects: raveling, bleeding, polishing, loose aggregate, general surface wear.
- pavement_defects: longitudinal cracks, transverse cracks, reflection/slippage cracks, depressions, shoving, bumps, settlement/heave, fair/good patching.
- structural_distress: alligator cracking, rutting, potholes, edge breakup/cracking, poor/failed patching, road disintegration.

Step-by-step assessment to perform internally:
1. Identify visible pavement area.
2. Detect surface defects, pavement defects, and structural distress.
3. Estimate percentage coverage for each group over the visible pavement area.
4. Match the evidence to the PSCI thresholds above.
5. Return a single final PSCI score from 1 to 10. If uncertain, choose the conservative lower score.

Return ONLY valid JSON in this exact schema. No markdown, no extra text:
{
  "psci_score": integer 1-10,
  "pci_estimate_0_100": integer 0-100,
  "condition_label": "Excellent" | "Very Good" | "Good" | "Fair" | "Poor" | "Very Poor" | "Failed",
  "surface_defects_pct": number,
  "pavement_defects_pct": number,
  "structural_distress_pct": number,
  "distress_types": [string],
  "confidence_0_1": number,
  "rationale": string
}
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# Module 1 — VLM helpers
# ─────────────────────────────────────────────────────────────────────────────

def encode_image(file_obj, max_side: int = 1600, quality: int = 85) -> tuple[str, str]:
    img = Image.open(file_obj).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode(), "image/jpeg"


def extract_json(text: str) -> dict:
    text = text.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError("No JSON found in model response")
        return json.loads(m.group(0))


def norm_vlm(obj: dict) -> dict:
    def num(x, d=np.nan):
        try:
            return float(x)
        except Exception:
            return d

    psci = max(1, min(10, int(round(num(obj.get("psci_score"), 5)))))
    pci  = max(0, min(100, int(round(num(obj.get("pci_estimate_0_100"), psci * 10)))))
    return {
        "psci_score":              psci,
        "pci_estimate_0_100":      pci,
        "condition_label":         str(obj.get("condition_label", "Unknown")),
        "surface_defects_pct":     num(obj.get("surface_defects_pct", 0)),
        "pavement_defects_pct":    num(obj.get("pavement_defects_pct", 0)),
        "structural_distress_pct": num(obj.get("structural_distress_pct", 0)),
        "distress_types":          obj.get("distress_types", []),
        "confidence_0_1":          max(0.0, min(1.0, num(obj.get("confidence_0_1", 0)))),
        "rationale":               str(obj.get("rationale", "")),
    }


def call_openai_vlm(b64: str, media_type: str, api_key: str,
                    model: str = OPENAI_MODEL) -> tuple[dict, str]:
    """Returns (parsed_result, raw_text). Raises with raw_text attached on parse failure."""
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "text",      "text": PSCI_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
        ]}],
        temperature=0,
        max_tokens=1024,
        response_format={"type": "json_object"},
    )
    raw_text = resp.choices[0].message.content or ""
    try:
        return norm_vlm(extract_json(raw_text)), raw_text
    except Exception as e:
        raise ValueError(f"JSON parse failed: {e}\n\n--- RAW RESPONSE ---\n{raw_text}") from e




# ─────────────────────────────────────────────────────────────────────────────
# Module 2 — Road Importance Index (RII)
# ─────────────────────────────────────────────────────────────────────────────

def _minmax(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


@st.cache_data(show_spinner=False)
def compute_rii(csv_bytes: bytes) -> pd.DataFrame:
    """Build road network graph and compute RII for every segment. Cached after first run."""
    df = pd.read_csv(io.BytesIO(csv_bytes))

    # Feature engineering (mirrors module2_rii.ipynb exactly)
    df["PAVEMENT_AGE"] = (
        2025 - df["BUILTYR"].fillna(df["BUILTYR"].median()).clip(1950, 2025)
    )
    df["FC_SCORE"]  = df["FUNCCLASSID"].apply(lambda x: 1.0 if "4" in str(x) else 0.0)
    df["THRULNQTY"] = df["THRULNQTY"].clip(2, 4)
    df["AADT_norm"]  = _minmax(df["AADT"])
    df["FC_norm"]    = df["FC_SCORE"]
    df["THRU_norm"]  = _minmax(df["THRULNQTY"])
    df["AGE_norm"]   = _minmax(df["PAVEMENT_AGE"])

    # Build graph
    df["node_from"] = list(zip(df["ROUTENAME"], df["RUNLENGTH_FROM"].round(3)))
    df["node_to"]   = list(zip(df["ROUTENAME"], df["RUNLENGTH_TO"].round(3)))

    G = nx.Graph()
    route_names = set(df["ROUTENAME"])
    for _, row in df.iterrows():
        G.add_edge(row["node_from"], row["node_to"],
                   objectid=int(row["OBJECTID"]),
                   weight=float(row["SEG_LENGTH"]))

    for _, row in df.iterrows():
        for dc, mc in [("FROM_DESCR", "RUNLENGTH_FROM"),
                       ("TO_DESCR",   "RUNLENGTH_TO")]:
            desc = row[dc]
            if pd.notna(desc) and isinstance(desc, str):
                matched = [r for r in route_names
                           if r.split()[0] in desc or desc.strip() in r]
                for match in matched[:1]:
                    tn = (row["ROUTENAME"], round(row[mc], 3))
                    ms = df[df["ROUTENAME"] == match]
                    if not ms.empty:
                        all_mp = pd.concat(
                            [ms["RUNLENGTH_FROM"], ms["RUNLENGTH_TO"]]
                        ).unique()
                        cn = (match, round(float(all_mp.min()), 3))
                        if tn != cn and not G.has_edge(tn, cn):
                            G.add_edge(tn, cn, objectid=-1, weight=0.001)

    G_main = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    # Edge Betweenness Centrality + bridge detection
    ebc     = nx.edge_betweenness_centrality(G_main, weight="weight", normalized=True)
    bridges = set(frozenset(e) for e in nx.bridges(G_main))

    ebc_map, bridge_map = {}, {}
    for u, v, d in G_main.edges(data=True):
        oid = d["objectid"]
        if oid <= 0:
            continue
        ebc_map[oid]    = ebc.get((u, v), ebc.get((v, u), 0.0))
        bridge_map[oid] = int(frozenset((u, v)) in bridges)

    df["EBC"]         = df["OBJECTID"].map(ebc_map).fillna(0)
    df["IS_BRIDGE"]   = df["OBJECTID"].map(bridge_map).fillna(0).astype(int)
    df["EBC_norm"]    = _minmax(df["EBC"])
    df["BRIDGE_norm"] = df["IS_BRIDGE"].astype(float)

    # AHP-weighted RII
    factor_cols = ["AADT_norm", "FC_norm", "EBC_norm",
                   "BRIDGE_norm", "THRU_norm", "AGE_norm"]
    df["RII_raw"] = sum(w * df[c] for w, c in zip(AHP_WEIGHTS, factor_cols))
    df["RII"]     = _minmax(df["RII_raw"])
    df["RII_TIER"] = pd.cut(
        df["RII"], bins=[0, 0.33, 0.66, 1.001],
        labels=["Low", "Medium", "High"], include_lowest=True,
    )
    df["RII_RANK"] = df["RII"].rank(ascending=False, method="first").astype(int)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Module 3 — Priority Score
# ─────────────────────────────────────────────────────────────────────────────

def compute_priority(rii_df: pd.DataFrame,
                     pci_map: dict | None = None) -> pd.DataFrame:
    """
    Compute Priority Score = 0.75*(1-PCI_norm) + 0.25*RII for all segments.
    pci_map: {OBJECTID: pci_value} for segments with real VLM PCI scores.
    Remaining segments use PSI field as proxy (PSI/4*100); default 50 if unavailable.
    """
    df = rii_df.copy()

    if "PSI" in df.columns:
        df["PCI"]        = (df["PSI"] / 4.0 * 100).clip(0, 100)
        df["PCI_SOURCE"] = "PSI proxy"
    else:
        df["PCI"]        = 50.0
        df["PCI_SOURCE"] = "default (50)"

    if pci_map:
        for oid, pci_val in pci_map.items():
            mask = df["OBJECTID"] == oid
            df.loc[mask, "PCI"]        = float(pci_val)
            df.loc[mask, "PCI_SOURCE"] = "VLM (Module 1)"

    df["PCI_norm"]       = df["PCI"] / 100.0
    df["COND_URGENCY"]   = 1.0 - df["PCI_norm"]
    df["PRIORITY_RAW"]   = W_COND * df["COND_URGENCY"] + W_IMP * df["RII"]
    df["PRIORITY_SCORE"] = _minmax(df["PRIORITY_RAW"])
    df["PRIORITY_RANK"]  = (
        df["PRIORITY_SCORE"].rank(ascending=False, method="first").astype(int)
    )
    df["PRIORITY_TIER"] = pd.cut(
        df["PRIORITY_SCORE"],
        bins=[0, 0.25, 0.50, 0.75, 1.001],
        labels=["Low", "Medium", "High", "Critical"],
        include_lowest=True,
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SVG / HTML helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pci_color(pci: int) -> str:
    for lo, hi, _, color in PCI_BANDS:
        if lo <= pci <= hi:
            return color
    return "#888"


def _pri_color(score: float) -> str:
    if score >= 0.75: return PRI_COLORS["Critical"]
    if score >= 0.50: return PRI_COLORS["High"]
    if score >= 0.25: return PRI_COLORS["Medium"]
    return PRI_COLORS["Low"]


def gauge_svg(value: float, max_val: float, label: str,
              color: str, fmt: str = "{:.0f}") -> str:
    pct     = max(0.0, min(1.0, value / max_val)) if max_val else 0.0
    angle   = -90 + pct * 180
    cx, cy, r = 150, 112, 88
    rad     = np.radians(angle)
    tx, ty  = cx + r * np.cos(rad), cy + r * np.sin(rad)
    arc_len = pct * 276
    disp    = fmt.format(value)
    max_lbl = str(int(max_val)) if max_val == int(max_val) else str(max_val)
    return (
        f'<svg viewBox="0 0 300 148" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;max-width:260px;display:block;margin:auto;">'
        f'<defs><filter id="glow{int(value*100)}">'
        f'<feGaussianBlur stdDeviation="4" result="blur"/>'
        f'<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
        f'</filter></defs>'
        f'<path d="M62,112 A88,88 0 0,1 238,112" fill="none" '
        f'stroke="rgba(255,255,255,0.07)" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M62,112 A88,88 0 0,1 238,112" fill="none" stroke="{color}" '
        f'stroke-width="14" stroke-linecap="round" filter="url(#glow{int(value*100)})" '
        f'stroke-dasharray="{arc_len:.1f} 276"/>'
        f'<line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}" '
        f'stroke="rgba(255,255,255,0.6)" stroke-width="2" stroke-linecap="round"/>'
        f'<circle cx="{cx}" cy="{cy}" r="4" fill="rgba(255,255,255,0.6)"/>'
        f'<text x="{cx}" y="{cy+28}" text-anchor="middle" font-size="28" '
        f'font-weight="bold" fill="{color}" font-family="sans-serif">{disp}</text>'
        f'<text x="{cx}" y="{cy+46}" text-anchor="middle" font-size="10" '
        f'fill="rgba(255,255,255,0.35)" font-family="sans-serif">{label}</text>'
        f'<text x="56" y="136" text-anchor="middle" font-size="8" '
        f'fill="rgba(255,255,255,0.2)" font-family="sans-serif">0</text>'
        f'<text x="244" y="136" text-anchor="middle" font-size="8" '
        f'fill="rgba(255,255,255,0.2)" font-family="sans-serif">{max_lbl}</text>'
        f"</svg>"
    )


def distress_bar_html(surf: float, pave: float, struc: float) -> str:
    total = surf + pave + struc
    if total == 0:
        return ""
    sw, pw, rw = surf / total * 100, pave / total * 100, struc / total * 100
    return (
        '<div style="margin-top:8px;">'
        '<div style="display:flex;height:22px;border-radius:8px;overflow:hidden;font-size:11px;font-weight:600;">'
        f'<div style="width:{sw:.1f}%;background:#f1c40f;display:flex;align-items:center;justify-content:center;color:#111;">{surf:.0f}%</div>'
        f'<div style="width:{pw:.1f}%;background:#e67e22;display:flex;align-items:center;justify-content:center;color:#fff;">{pave:.0f}%</div>'
        f'<div style="width:{rw:.1f}%;background:#e74c3c;display:flex;align-items:center;justify-content:center;color:#fff;">{struc:.0f}%</div>'
        '</div>'
        '<div style="display:flex;gap:16px;margin-top:6px;font-size:11px;color:rgba(255,255,255,0.45);">'
        '<span><span style="color:#f1c40f;">■</span> Surface</span>'
        '<span><span style="color:#e67e22;">■</span> Pavement</span>'
        '<span><span style="color:#e74c3c;">■</span> Structural</span>'
        '</div></div>'
    )


def score_card(title: str, value: str, color: str, sub: str = "") -> str:
    return (
        f'<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);'
        f'border-radius:14px;padding:18px 14px;text-align:center;">'
        f'<div style="font-size:13px;font-weight:700;text-transform:uppercase;'
        f'letter-spacing:0.12em;color:rgba(200,200,240,0.45);margin-bottom:8px;">{title}</div>'
        f'<div style="font-size:36px;font-weight:900;color:{color};line-height:1;">{value}</div>'
        f'<div style="font-size:14px;color:rgba(200,200,240,0.4);margin-top:6px;">{sub}</div>'
        f'</div>'
    )


def big_badge(text: str, color: str) -> str:
    return (
        f'<div style="text-align:center;margin:12px 0;">'
        f'<span style="background:{color};color:white;padding:10px 32px;border-radius:32px;'
        f'font-weight:800;font-size:20px;letter-spacing:0.06em;'
        f'box-shadow:0 0 28px {color}66;">{text}</span>'
        f'</div>'
    )


def section_label(text: str) -> str:
    return (
        f'<div style="font-size:13px;font-weight:700;text-transform:uppercase;'
        f'letter-spacing:0.14em;color:rgba(200,200,240,0.4);'
        f'margin:26px 0 13px 0;border-bottom:1px solid rgba(255,255,255,0.07);'
        f'padding-bottom:8px;">{text}</div>'
    )


def stat_tile(label: str, value: str, color: str) -> str:
    return (
        f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
        f'border-left:3px solid {color};border-radius:12px;padding:14px 16px;">'
        f'<div style="font-size:12px;color:rgba(200,200,240,0.45);text-transform:uppercase;'
        f'letter-spacing:0.1em;margin-bottom:6px;font-weight:600;">{label}</div>'
        f'<div style="font-size:26px;font-weight:800;color:{color};">{value}</div>'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit App
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DSS Road Infrastructure Planner",
    page_icon="🛣️",
    layout="wide",
)

st.markdown("""
<style>
  /* ══ Kill every piece of Streamlit top chrome ══ */
  #MainMenu, footer,
  header, [data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  [data-testid="stStatusWidget"],
  .stAppDeployButton,
  iframe[title="st_hack"] { display: none !important; height: 0 !important; }

  /* ══ Full black background ══ */
  .stApp, [data-testid="stAppViewContainer"],
  [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
    background-color: #080810 !important;
  }
  .block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 2rem !important;
    max-width: 1300px !important;
  }

  /* ══ Sidebar ══ */
  [data-testid="stSidebar"] {
    background-color: #0c0c18 !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
  }
  [data-testid="stSidebar"] * { color: rgba(220,220,255,0.8) !important; }

  /* ══ Base font ══ */
  html, body, .stApp { font-size: 16px !important; }
  h1,h2,h3,h4,p,span,label,div { color: #eeeeff; }

  /* ══ Input labels ══ */
  label, .stTextInput label, .stSelectbox label,
  .stFileUploader label, .stMultiSelect label {
    font-size: 16px !important;
    font-weight: 700 !important;
    color: #c8c8f0 !important;
    letter-spacing: 0.01em !important;
  }

  /* ══ Caption ══ */
  .stCaptionContainer p {
    font-size: 14px !important;
    color: rgba(200,200,240,0.45) !important;
  }

  /* ══ Tabs — no blue strip ══ */
  .stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 14px !important;
    padding: 5px !important;
    gap: 4px !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
  }
  .stTabs [data-baseweb="tab"] {
    color: rgba(220,220,255,0.45) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    padding: 11px 22px !important;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.25) !important;
    color: #a5b4fc !important;
  }
  /* Hide the thin blue underline indicator */
  .stTabs [data-baseweb="tab-highlight"],
  .stTabs [data-baseweb="tab-border"] {
    display: none !important;
    background: transparent !important;
  }

  /* ══ Text inputs ══ */
  .stTextInput > div > div > input {
    background: #1e1e3a !important;
    border: 2px solid #6366f1 !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    caret-color: #a5b4fc !important;
  }
  .stTextInput > div > div > input::placeholder { color: rgba(165,180,252,0.5) !important; }
  .stTextInput > div > div > input:focus {
    border-color: #a5b4fc !important;
    background: #22224a !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.25) !important;
  }

  /* ══ Selectbox — container ══ */
  .stSelectbox > div > div,
  .stMultiSelect > div > div {
    background: #1e1e3a !important;
    border: 2px solid #6366f1 !important;
    border-radius: 10px !important;
  }
  /* Selected value text */
  .stSelectbox [data-baseweb="select"] > div,
  .stSelectbox [data-baseweb="select"] span,
  .stSelectbox [data-baseweb="select"] div[class*="ValueContainer"] span,
  .stSelectbox [data-baseweb="select"] div[class*="singleValue"] {
    color: #ffffff !important;
    font-size: 15px !important;
  }
  /* Dropdown arrow */
  .stSelectbox svg { fill: #a5b4fc !important; }

  /* ══ Selectbox — dropdown list popup ══ */
  [data-baseweb="popover"],
  [data-baseweb="menu"],
  ul[data-baseweb="menu"] {
    background: #1a1a36 !important;
    border: 1px solid rgba(99,102,241,0.5) !important;
    border-radius: 10px !important;
  }
  /* Each option row */
  [data-baseweb="menu"] li,
  [role="option"] {
    background: #1a1a36 !important;
    color: #e0e0ff !important;
    font-size: 15px !important;
  }
  [data-baseweb="menu"] li:hover,
  [role="option"]:hover,
  [aria-selected="true"] {
    background: rgba(99,102,241,0.3) !important;
    color: #ffffff !important;
  }

  /* ══ File uploader ══ */
  [data-testid="stFileUploader"] {
    background: rgba(99,102,241,0.05) !important;
    border: 2px dashed rgba(99,102,241,0.4) !important;
    border-radius: 14px !important;
    padding: 6px !important;
  }
  [data-testid="stFileUploader"]:hover {
    border-color: rgba(99,102,241,0.7) !important;
    background: rgba(99,102,241,0.09) !important;
  }
  [data-testid="stFileUploader"] p,
  [data-testid="stFileUploader"] span,
  [data-testid="stFileUploader"] small {
    font-size: 15px !important;
    color: rgba(165,180,252,0.75) !important;
  }

  /* ══ Primary button ══ */
  .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    font-size: 17px !important;
    padding: 16px 20px !important;
    width: 100% !important;
    letter-spacing: 0.04em !important;
    box-shadow: 0 4px 28px rgba(99,102,241,0.45) !important;
    transition: all 0.2s !important;
  }
  .stButton > button[kind="primary"]:hover {
    opacity: 0.88 !important; transform: translateY(-2px) !important;
  }
  .stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.06) !important;
    color: #c8c8f0 !important;
    border: 1px solid rgba(255,255,255,0.13) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
  }

  /* ══ Metrics ══ */
  [data-testid="stMetric"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    padding: 18px 14px !important;
  }
  [data-testid="stMetricLabel"] p {
    color: rgba(200,200,240,0.5) !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
  }
  [data-testid="stMetricValue"] {
    color: #eeeeff !important;
    font-size: 26px !important;
    font-weight: 800 !important;
  }

  /* ══ Slider ══ */
  [data-testid="stSlider"] { padding: 6px 0; }
  [data-testid="stSlider"] p { font-size: 15px !important; }

  /* ══ Expander ══ */
  [data-testid="stExpander"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
  }
  [data-testid="stExpander"] summary p {
    font-size: 16px !important; font-weight: 700 !important;
  }

  /* ══ Dataframe ══ */
  [data-testid="stDataFrame"] iframe {
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
  }

  /* ══ Divider ══ */
  hr { border-color: rgba(255,255,255,0.07) !important; }

  /* ══ Alerts ══ */
  .stAlert { border-radius: 12px !important; }
  .stAlert p { font-size: 15px !important; }
  .stSuccess { background: rgba(52,211,153,0.12) !important; border-color: rgba(52,211,153,0.4) !important; }
  .stWarning { background: rgba(251,191,36,0.12) !important; border-color: rgba(251,191,36,0.4) !important; }
  .stError   { background: rgba(239,68,68,0.12)  !important; border-color: rgba(239,68,68,0.4)  !important; }
  .stInfo    { background: rgba(99,102,241,0.12) !important; border-color: rgba(99,102,241,0.4) !important; }

  /* ══ Download button ══ */
  .stDownloadButton > button {
    background: rgba(99,102,241,0.12) !important;
    color: #a5b4fc !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    width: 100% !important;
  }
  .stDownloadButton > button:hover {
    background: rgba(99,102,241,0.22) !important;
  }

  /* ══ Multiselect ══ */
  [data-baseweb="select"] { font-size: 15px !important; }
  [data-testid="stMultiSelect"] span { font-size: 14px !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "pci_map"      not in st.session_state: st.session_state.pci_map      = {}
if "last_result"  not in st.session_state: st.session_state.last_result  = None
if "last_seg_oid" not in st.session_state: st.session_state.last_seg_oid = None

# ── Sidebar — intentionally minimal ──────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="padding:16px 0 8px 0;font-size:15px;color:rgba(200,200,240,0.3);">'
        'DSS Road Infrastructure Planner</div>',
        unsafe_allow_html=True,
    )

# ── Auto-load CSV silently ────────────────────────────────────────────────────
csv_bytes: bytes | None = None
if DEFAULT_CSV.exists():
    csv_bytes = DEFAULT_CSV.read_bytes()

# ── Load / compute RII (cached) ───────────────────────────────────────────────
rii_df = None
if csv_bytes:
    with st.spinner("Building road network graph…"):
        rii_df = compute_rii(csv_bytes)

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown(
    '<div style="padding:0 0 26px 0;border-bottom:1px solid rgba(255,255,255,0.07);'
    'margin-bottom:24px;">'
    '<h1 style="font-size:44px;font-weight:900;margin:0 0 8px 0;'
    'color:#a5b4fc !important;-webkit-text-fill-color:#a5b4fc !important;'
    'letter-spacing:-0.02em;line-height:1.1;">'
    'DSS Road Infrastructure Planner</h1>'
    '<p style="color:rgba(200,200,240,0.5);font-size:17px;margin:0;'
    'letter-spacing:0.02em;font-weight:400;">'
    'AI pavement assessment &nbsp;&nbsp;·&nbsp;&nbsp; network importance ranking '
    '&nbsp;&nbsp;·&nbsp;&nbsp; maintenance prioritization'
    '</p></div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["📷   Segment Analysis", "🗺️   Network Overview & Budget Planner"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Segment Analysis
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    left, right = st.columns([1, 1.4], gap="large")

    # ── LEFT — Input panel ────────────────────────────────────────────────────
    with left:
        st.markdown(
            '<div style="font-size:13px;font-weight:700;text-transform:uppercase;'
            'letter-spacing:0.14em;color:rgba(200,200,240,0.4);margin-bottom:16px;">'
            'Input</div>',
            unsafe_allow_html=True,
        )

        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.environ.get("OPENAI_API_KEY", ""),
            placeholder="sk-...",
        )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Drop a road image here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="visible",
        )
        if uploaded:
            st.image(Image.open(io.BytesIO(uploaded.read())), use_column_width=True)

        selected_oid = None
        if rii_df is not None:
            routes = ["— select route —"] + sorted(rii_df["ROUTENAME"].unique())
            sel_route = st.selectbox("Road segment", routes)
            if sel_route != "— select route —":
                segs = rii_df[rii_df["ROUTENAME"] == sel_route]
                if len(segs) > 1:
                    labels = [
                        f"MP {r['RUNLENGTH_FROM']:.2f}–{r['RUNLENGTH_TO']:.2f}  (OID {r['OBJECTID']})"
                        for _, r in segs.iterrows()
                    ]
                    idx = st.selectbox("Sub-segment", range(len(labels)),
                                       format_func=lambda i: labels[i])
                    selected_oid = int(segs.iloc[idx]["OBJECTID"])
                else:
                    selected_oid = int(segs.iloc[0]["OBJECTID"])

        location = st.text_input("Location label", placeholder="e.g. Prospect Rd @ College Ave")

        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
        can_go = bool(uploaded) and bool(openai_key)
        btn    = st.button("Analyze Pavement Condition", type="primary", disabled=not can_go)
        if uploaded and not can_go:
            st.caption("Enter your OpenAI API key above to continue.")

    # ── RIGHT — Results panel ─────────────────────────────────────────────────
    with right:
        if btn and uploaded:
            uploaded.seek(0)
            b64, mtype = encode_image(uploaded)
            active_model = OPENAI_MODEL
            with st.spinner(f"Analyzing with {active_model}…"):
                try:
                    result, _raw = call_openai_vlm(b64, mtype, openai_key, model=active_model)
                except Exception as e:
                    msg = str(e)
                    if "--- RAW RESPONSE ---" in msg:
                        parts = msg.split("--- RAW RESPONSE ---")
                        st.error(parts[0].strip())
                        with st.expander("Raw model response"):
                            st.code(parts[1].strip())
                    else:
                        st.error(f"OpenAI error: {msg}")
                    st.stop()
            st.session_state.last_result  = result
            st.session_state.last_seg_oid = selected_oid
            if selected_oid is not None:
                st.session_state.pci_map[selected_oid] = result["pci_estimate_0_100"]

        result  = st.session_state.last_result
        seg_oid = st.session_state.last_seg_oid

        if result is None:
            st.markdown(
                '<div style="height:300px;display:flex;align-items:center;justify-content:center;'
                'border:2px dashed rgba(255,255,255,0.06);border-radius:18px;margin-top:20px;">'
                '<div style="text-align:center;">'
                '<div style="font-size:40px;margin-bottom:12px;">🛣️</div>'
                '<div style="color:rgba(255,255,255,0.25);font-size:14px;">'
                'Upload an image and click Analyze to see results</div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        else:
            pci   = result["pci_estimate_0_100"]
            psci  = result["psci_score"]
            label = result["condition_label"]
            conf  = result["confidence_0_1"]
            surf  = result["surface_defects_pct"]
            pave  = result["pavement_defects_pct"]
            struc = result["structural_distress_pct"]

            # ── Condition badge ──────────────────────────────────────────────
            cond_color = COND_COLORS.get(label, "#888")
            st.markdown(big_badge(label, cond_color), unsafe_allow_html=True)

            # ── Top score row ────────────────────────────────────────────────
            sc1, sc2, sc3 = st.columns(3)
            sc1.markdown(score_card("PCI Score", str(pci), _pci_color(pci), "out of 100"),
                         unsafe_allow_html=True)
            sc2.markdown(score_card("PSCI Score", f"{psci}/10", _pci_color(pci), "surface condition"),
                         unsafe_allow_html=True)
            sc3.markdown(score_card("Confidence", f"{conf:.0%}", "#a89bff", "model certainty"),
                         unsafe_allow_html=True)

            # ── PCI gauge ────────────────────────────────────────────────────
            st.markdown(section_label("Pavement Condition Index"), unsafe_allow_html=True)
            ga, gb = st.columns([1, 1])
            with ga:
                st.markdown(gauge_svg(pci, 100, "PCI  (0 – 100)", _pci_color(pci)),
                            unsafe_allow_html=True)
            with gb:
                if surf + pave + struc > 0:
                    st.markdown(
                        '<div style="font-size:11px;color:rgba(255,255,255,0.4);'
                        'text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">'
                        'Distress Breakdown</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(distress_bar_html(surf, pave, struc), unsafe_allow_html=True)
                    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                    st.markdown(
                        f'<div style="display:flex;gap:12px;margin-top:6px;">'
                        f'<div style="flex:1;background:rgba(255,255,255,0.05);border-radius:8px;padding:8px 10px;text-align:center;">'
                        f'<div style="font-size:10px;color:rgba(255,255,255,0.4);text-transform:uppercase;letter-spacing:0.08em;">Surface</div>'
                        f'<div style="font-size:18px;font-weight:700;color:#eeeeff;">{surf:.0f}%</div></div>'
                        f'<div style="flex:1;background:rgba(255,255,255,0.05);border-radius:8px;padding:8px 10px;text-align:center;">'
                        f'<div style="font-size:10px;color:rgba(255,255,255,0.4);text-transform:uppercase;letter-spacing:0.08em;">Pavement</div>'
                        f'<div style="font-size:18px;font-weight:700;color:#eeeeff;">{pave:.0f}%</div></div>'
                        f'<div style="flex:1;background:rgba(255,255,255,0.05);border-radius:8px;padding:8px 10px;text-align:center;">'
                        f'<div style="font-size:10px;color:rgba(255,255,255,0.4);text-transform:uppercase;letter-spacing:0.08em;">Structural</div>'
                        f'<div style="font-size:18px;font-weight:700;color:#eeeeff;">{struc:.0f}%</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            dtypes = result["distress_types"]
            if dtypes:
                if isinstance(dtypes, str):
                    dtypes = [d.strip() for d in dtypes.split(";") if d.strip()]
                if dtypes:
                    chips = "".join(
                        f'<span style="background:rgba(255,255,255,0.08);color:rgba(255,255,255,0.65);'
                        f'padding:3px 10px;border-radius:20px;font-size:11px;margin:2px 3px 2px 0;'
                        f'display:inline-block;">{d}</span>'
                        for d in dtypes
                    )
                    st.markdown(
                        f'<div style="margin-top:10px;">'
                        f'<div style="font-size:10px;color:rgba(255,255,255,0.3);'
                        f'text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">'
                        f'Detected distress</div>{chips}</div>',
                        unsafe_allow_html=True,
                    )

            # ── RII + Priority (if segment selected) ─────────────────────────
            if rii_df is not None and seg_oid is not None:
                seg = rii_df[rii_df["OBJECTID"] == seg_oid]
                if not seg.empty:
                    row      = seg.iloc[0]
                    rii_val  = float(row["RII"])
                    rii_tier = str(row["RII_TIER"])
                    rii_rank = int(row["RII_RANK"])
                    n_segs   = len(rii_df)

                    st.markdown(section_label("Road Importance Index"), unsafe_allow_html=True)
                    ri1, ri2, ri3, ri4 = st.columns(4)
                    ri1.markdown(score_card("RII Score",  f"{rii_val:.3f}", "#3ecfcf", "0 – 1"),
                                 unsafe_allow_html=True)
                    ri2.markdown(score_card("Importance", rii_tier,
                                            {"High":"#e74c3c","Medium":"#e67e22","Low":"#3498db"}.get(rii_tier,"#888"),
                                            "tier"),
                                 unsafe_allow_html=True)
                    ri3.markdown(score_card("Network Rank", f"#{rii_rank}", "#ffc857", f"of {n_segs}"),
                                 unsafe_allow_html=True)
                    ri4.markdown(score_card("Bridge", "Yes" if row["IS_BRIDGE"] else "No",
                                            "#e74c3c" if row["IS_BRIDGE"] else "#3498db", "segment"),
                                 unsafe_allow_html=True)

                    st.markdown(section_label("AADT · Network Centrality · Class"), unsafe_allow_html=True)
                    fa, fb, fc = st.columns(3)
                    fa.metric("Avg Daily Traffic", f"{int(row['AADT']):,}")
                    fb.metric("Edge Betweenness",  f"{row['EBC_norm']:.3f}")
                    fc.metric("Functional Class",  str(row.get("FUNCCLASSID", "—"))[:20])

                    # Priority Score
                    full_priority = compute_priority(rii_df, st.session_state.pci_map)
                    seg_p   = full_priority[full_priority["OBJECTID"] == seg_oid].iloc[0]
                    p_score = float(seg_p["PRIORITY_SCORE"])
                    p_tier  = str(seg_p["PRIORITY_TIER"])
                    p_rank  = int(seg_p["PRIORITY_RANK"])

                    st.markdown(section_label("Intervention Priority Score"), unsafe_allow_html=True)
                    st.markdown(big_badge(f"  {p_tier} Priority  ", _pri_color(p_score)),
                                unsafe_allow_html=True)
                    pg, ps = st.columns([1, 1])
                    with pg:
                        st.markdown(
                            gauge_svg(p_score, 1.0, "Priority Score  (0 – 1)",
                                      _pri_color(p_score), fmt="{:.3f}"),
                            unsafe_allow_html=True,
                        )
                    with ps:
                        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
                        st.markdown(
                            score_card("Priority Rank", f"#{p_rank}", _pri_color(p_score),
                                       f"of {n_segs} segments"),
                            unsafe_allow_html=True,
                        )
                        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                        st.markdown(
                            score_card("Priority Score", f"{p_score:.3f}", _pri_color(p_score),
                                       "0 = low · 1 = critical"),
                            unsafe_allow_html=True,
                        )

            elif rii_df is None:
                st.info("Upload the Major Roads CSV in the sidebar to unlock RII and Priority Score.")
            elif seg_oid is None and rii_df is not None:
                st.info("Select a road segment on the left to see network importance and priority score.")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            with st.expander("AI Rationale"):
                st.markdown(
                    f'<div style="color:rgba(255,255,255,0.65);font-size:13px;line-height:1.6;">'
                    f'{result["rationale"]}</div>',
                    unsafe_allow_html=True,
                )
            st.download_button(
                "⬇  Download result (JSON)",
                data=json.dumps(result, indent=2),
                file_name=f"pci_{(location or 'segment').replace(' ', '_')}.json",
                mime="application/json",
            )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Network Overview & Budget Planner
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    if rii_df is None:
        st.markdown(
            '<div style="height:300px;display:flex;align-items:center;justify-content:center;'
            'border:2px dashed rgba(255,255,255,0.06);border-radius:18px;margin-top:20px;">'
            '<div style="text-align:center;">'
            '<div style="font-size:40px;margin-bottom:12px;">🗺️</div>'
            '<div style="color:rgba(255,255,255,0.25);font-size:14px;">'
            'Upload the Major Roads CSV in the sidebar to enable network overview</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        st.stop()

    full_df  = compute_priority(rii_df, st.session_state.pci_map)
    n_total  = len(full_df)
    n_routes = full_df["ROUTENAME"].nunique()

    # ── Network headline stats ────────────────────────────────────────────────
    st.markdown(
        f'<div style="padding:12px 0 20px 0;">'
        f'<div style="font-size:26px;font-weight:900;color:#f0f0ff;">'
        f'Fort Collins Road Network</div>'
        f'<div style="font-size:15px;color:rgba(200,200,240,0.4);margin-top:4px;">'
        f'{n_total} segments · {n_routes} routes · '
        f'{full_df["SEG_LENGTH"].sum():.1f} mi total · '
        f'{int(full_df["IS_BRIDGE"].sum())} bridges · '
        f'{int(full_df["AADT"].mean()):,} avg AADT</div></div>',
        unsafe_allow_html=True,
    )

    # ── Priority tier cards ───────────────────────────────────────────────────
    tier_order = ["Critical", "High", "Medium", "Low"]
    t_counts   = {t: int((full_df["PRIORITY_TIER"] == t).sum()) for t in tier_order}

    tc = st.columns(4)
    for col, tier in zip(tc, tier_order):
        n   = t_counts[tier]
        pct = 100 * n / n_total
        col.markdown(
            f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);'
            f'border-top:4px solid {PRI_COLORS[tier]};border-radius:14px;'
            f'padding:18px 14px;text-align:center;">'
            f'<div style="font-size:10px;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.14em;color:{PRI_COLORS[tier]};margin-bottom:6px;">{tier}</div>'
            f'<div style="font-size:44px;font-weight:900;color:{PRI_COLORS[tier]};'
            f'text-shadow:0 0 30px {PRI_COLORS[tier]}55;line-height:1;">{n}</div>'
            f'<div style="font-size:12px;color:rgba(255,255,255,0.3);margin-top:6px;">'
            f'{pct:.1f}% of network</div></div>',
            unsafe_allow_html=True,
        )

    # ── Budget Planner ────────────────────────────────────────────────────────
    st.markdown(section_label("Budget Planner"), unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:15px;color:rgba(200,200,240,0.5);margin-bottom:18px;">'
        'Set your maintenance budget in segments — the platform automatically '
        'selects the highest-priority roads first.'
        '</div>',
        unsafe_allow_html=True,
    )

    bp_l, bp_r = st.columns([1, 2], gap="large")
    with bp_l:
        budget_n    = st.slider("Segments to treat", 1, n_total, value=min(50, n_total), step=1)
        tier_filter = st.multiselect("Or filter by tier (overrides slider)",
                                     tier_order, default=[])

    if tier_filter:
        planned  = full_df[full_df["PRIORITY_TIER"].isin(tier_filter)].sort_values("PRIORITY_RANK")
        budget_n = len(planned)
    else:
        planned = full_df.nsmallest(budget_n, "PRIORITY_RANK")

    plan_len = planned["SEG_LENGTH"].sum()
    plan_pci = planned["PCI"].mean()
    plan_pri = planned["PRIORITY_SCORE"].mean()
    plan_brg = int(planned["IS_BRIDGE"].sum())
    plan_vlm = int((planned["PCI_SOURCE"] == "VLM (Module 1)").sum())

    with bp_r:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.markdown(stat_tile("Selected",     str(budget_n),          "#b3acff"), unsafe_allow_html=True)
        s2.markdown(stat_tile("Total length", f"{plan_len:.1f} mi",   "#3ecfcf"), unsafe_allow_html=True)
        s3.markdown(stat_tile("Avg PCI",      f"{plan_pci:.0f}",      _pci_color(int(plan_pci))), unsafe_allow_html=True)
        s4.markdown(stat_tile("Avg Priority", f"{plan_pri:.3f}",      _pri_color(plan_pri)), unsafe_allow_html=True)
        s5.markdown(stat_tile("Bridges",      str(plan_brg),          "#ffc857"), unsafe_allow_html=True)
        if plan_vlm:
            st.caption(f"✓ {plan_vlm} segment(s) use real VLM PCI scores")

    # ── Priority table ────────────────────────────────────────────────────────
    st.markdown(
        f'<div style="font-size:14px;font-weight:700;color:rgba(200,200,240,0.55);'
        f'text-transform:uppercase;letter-spacing:0.1em;margin:22px 0 10px 0;">'
        f'Top {budget_n} segments by priority score</div>',
        unsafe_allow_html=True,
    )
    show_cols = [c for c in [
        "PRIORITY_RANK", "ROUTENAME", "PRIORITY_SCORE", "PRIORITY_TIER",
        "PCI", "RII", "AADT", "IS_BRIDGE", "SEG_LENGTH",
    ] if c in planned.columns]
    disp = planned[show_cols].copy().rename(columns={
        "PRIORITY_RANK":  "Rank",  "ROUTENAME":      "Route",
        "PRIORITY_SCORE": "Priority Score", "PRIORITY_TIER":  "Tier",
        "PCI": "PCI", "RII": "RII", "AADT": "AADT",
        "IS_BRIDGE": "Bridge", "SEG_LENGTH": "Length (mi)",
    })
    for c in ["Priority Score", "RII"]:
        if c in disp: disp[c] = disp[c].round(3)
    if "PCI" in disp: disp["PCI"] = disp["PCI"].round(1)

    st.dataframe(disp.reset_index(drop=True), use_container_width=True,
                 height=min(440, 38 + 35 * budget_n))

    dc1, dc2 = st.columns(2)
    dc1.download_button("⬇  Treatment plan (CSV)", data=disp.to_csv(index=False),
                        file_name="treatment_plan.csv", mime="text/csv")

    out_cols = [c for c in [
        "OBJECTID","ROUTENAME","SEG_LENGTH","FUNCCLASSID","AADT","PAVEMENT_AGE",
        "THRULNQTY","PCI","PCI_SOURCE","RII","RII_TIER","RII_RANK",
        "PRIORITY_SCORE","PRIORITY_TIER","PRIORITY_RANK","EBC","IS_BRIDGE",
        "COND_URGENCY","RUNLENGTH_FROM","RUNLENGTH_TO",
    ] if c in full_df.columns]
    dc2.download_button("⬇  Full network list (CSV)",
                        data=full_df[out_cols].sort_values("PRIORITY_RANK").to_csv(index=False),
                        file_name="module3_priority_scores.csv", mime="text/csv")

    with st.expander(f"Show all {n_total} segments"):
        all_cols = [c for c in ["PRIORITY_RANK","ROUTENAME","PRIORITY_SCORE","PRIORITY_TIER",
                                 "PCI","RII","RII_TIER","AADT","IS_BRIDGE","SEG_LENGTH"]
                    if c in full_df.columns]
        st.dataframe(full_df[all_cols].sort_values("PRIORITY_RANK").reset_index(drop=True),
                     use_container_width=True)
