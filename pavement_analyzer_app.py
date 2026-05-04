"""
Pavement Condition Analyzer — Streamlit GUI
Uses OpenAI GPT-4o with the Xu-style PSCI/PCI scoring pipeline.

Run:
    streamlit run pavement_analyzer_app.py
"""

import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

OPENAI_MODEL = "gpt-4o"

PSCI_MODEL5_PROMPT = r"""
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

CONDITION_COLORS = {
    "Excellent":  "#2ecc71",
    "Very Good":  "#27ae60",
    "Good":       "#f1c40f",
    "Fair":       "#e67e22",
    "Poor":       "#e74c3c",
    "Very Poor":  "#c0392b",
    "Failed":     "#7f0000",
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

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def encode_image(uploaded_file, max_side: int = 1600, quality: int = 85) -> tuple[str, str]:
    img = Image.open(uploaded_file).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, "image/jpeg"


def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("Model did not return valid JSON.")
        return json.loads(match.group(0))


def normalize_result(obj: dict) -> dict:
    def num(x, default=np.nan):
        try:
            return float(x)
        except Exception:
            return default

    psci = int(round(num(obj.get("psci_score"), 5)))
    psci = max(1, min(10, psci))
    pci  = int(round(num(obj.get("pci_estimate_0_100"), psci * 10)))
    pci  = max(0, min(100, pci))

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


def call_openai(api_key: str, b64: str, media_type: str) -> dict:
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text",      "text": PSCI_MODEL5_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
                ],
            }
        ],
        temperature=0,
        max_tokens=700,
    )
    raw = response.choices[0].message.content
    return normalize_result(extract_json(raw))


def pci_color(pci: int) -> str:
    for lo, hi, _, color in PCI_BANDS:
        if lo <= pci <= hi:
            return color
    return "#888888"


def render_gauge(pci: int) -> str:
    """SVG semi-circle gauge for PCI 0–100."""
    color = pci_color(pci)
    angle  = -90 + (pci / 100) * 180          # -90° (left) → +90° (right)
    rad    = np.radians(angle)
    nx, ny = np.cos(rad), np.sin(rad)          # needle tip direction
    cx, cy = 150, 120                           # centre of arc
    r      = 100
    tx = cx + r * nx
    ty = cy + r * ny

    svg = f"""
    <svg viewBox="0 0 300 140" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:340px;">
      <!-- track -->
      <path d="M50,120 A100,100 0 0,1 250,120" fill="none" stroke="#e0e0e0" stroke-width="18" stroke-linecap="round"/>
      <!-- filled arc (clip trick via stroke-dasharray on a 180° arc ≈ 314 units) -->
      <path d="M50,120 A100,100 0 0,1 250,120" fill="none" stroke="{color}"
            stroke-width="18" stroke-linecap="round"
            stroke-dasharray="{pci / 100 * 314} 314"/>
      <!-- needle -->
      <line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}"
            stroke="#333" stroke-width="3" stroke-linecap="round"/>
      <circle cx="{cx}" cy="{cy}" r="5" fill="#333"/>
      <!-- score text -->
      <text x="{cx}" y="{cy + 28}" text-anchor="middle"
            font-size="28" font-weight="bold" fill="{color}">{pci}</text>
      <text x="{cx}" y="{cy + 46}" text-anchor="middle"
            font-size="11" fill="#666">PCI (0–100)</text>
      <!-- band labels -->
      <text x="44"  y="136" text-anchor="middle" font-size="9" fill="#aaa">0</text>
      <text x="256" y="136" text-anchor="middle" font-size="9" fill="#aaa">100</text>
    </svg>
    """
    return svg


def render_distress_bar(surface: float, pavement: float, structural: float) -> str:
    """Horizontal stacked bar for the three distress groups."""
    total = surface + pavement + structural
    if total == 0:
        return ""
    sw = surface    / total * 100
    pw = pavement   / total * 100
    rw = structural / total * 100
    return f"""
    <div style="margin-top:4px;">
      <div style="display:flex;height:18px;border-radius:6px;overflow:hidden;font-size:11px;">
        <div style="width:{sw:.1f}%;background:#f1c40f;display:flex;align-items:center;
                    justify-content:center;color:#333;overflow:hidden;">
          {surface:.0f}%
        </div>
        <div style="width:{pw:.1f}%;background:#e67e22;display:flex;align-items:center;
                    justify-content:center;color:#fff;overflow:hidden;">
          {pavement:.0f}%
        </div>
        <div style="width:{rw:.1f}%;background:#e74c3c;display:flex;align-items:center;
                    justify-content:center;color:#fff;overflow:hidden;">
          {structural:.0f}%
        </div>
      </div>
      <div style="display:flex;gap:12px;margin-top:4px;font-size:11px;color:#555;">
        <span><span style="color:#f1c40f;">&#9632;</span> Surface defects</span>
        <span><span style="color:#e67e22;">&#9632;</span> Pavement defects</span>
        <span><span style="color:#e74c3c;">&#9632;</span> Structural distress</span>
      </div>
    </div>
    """

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Pavement Condition Analyzer",
    page_icon="🛣️",
    layout="centered",
)

st.markdown("""
<style>
  .block-container { padding-top: 2rem; }
  .result-card {
    background: #f9f9f9;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 20px 24px;
    margin-top: 16px;
  }
  .condition-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 15px;
    color: white;
  }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────

with st.sidebar:
    st.title("Settings")
    api_key_input = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.environ.get("OPENAI_API_KEY", ""),
        help="Your key is used only for this session and never stored.",
    )
    st.divider()
    st.markdown("""
**About**

This tool uses **GPT-4o** and the Xu-style PSCI zero-shot prompt
to assess pavement condition from a street-level image.

**Score ranges**
| PCI | Condition |
|-----|-----------|
| 85–100 | Excellent |
| 70–84  | Very Good |
| 55–69  | Good |
| 40–54  | Fair |
| 25–39  | Poor |
| 10–24  | Very Poor |
| 0–9    | Failed |
""")

# ──────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────

st.title("Pavement Condition Analyzer")
st.caption("Upload a street-level road image to get an AI-generated PCI score.")

location_label = st.text_input(
    "Location label (optional)",
    placeholder="e.g. Prospect Street, Fort Collins, CO",
)

uploaded = st.file_uploader(
    "Upload pavement image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Drag and drop or click to browse. Works best with Google Street View or similar road-level photos.",
)

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption=location_label or uploaded.name, use_container_width=True)

analyze_btn = st.button("Analyze Pavement Condition", type="primary", disabled=uploaded is None)

# ──────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────

if analyze_btn:
    if OpenAI is None:
        st.error("The `openai` package is not installed. Run: `pip install openai`")
        st.stop()

    api_key = api_key_input.strip()
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
        st.stop()

    with st.spinner("Analyzing pavement condition with GPT-4o…"):
        try:
            uploaded.seek(0)
            b64, media_type = encode_image(uploaded)
            result = call_openai(api_key, b64, media_type)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()

    pci        = result["pci_estimate_0_100"]
    psci       = result["psci_score"]
    label      = result["condition_label"]
    confidence = result["confidence_0_1"]
    rationale  = result["rationale"]
    surf       = result["surface_defects_pct"]
    pave       = result["pavement_defects_pct"]
    struc      = result["structural_distress_pct"]
    distress   = result["distress_types"]
    badge_color = CONDITION_COLORS.get(label, "#888888")

    st.success("Analysis complete.")

    # ── Score card ──
    st.markdown('<div class="result-card">', unsafe_allow_html=True)

    if location_label:
        st.markdown(f"**Location:** {location_label}")

    # Gauge + metrics side by side
    col_gauge, col_metrics = st.columns([1, 1])

    with col_gauge:
        st.markdown(render_gauge(pci), unsafe_allow_html=True)

    with col_metrics:
        st.markdown("<br>", unsafe_allow_html=True)
        st.metric("PSCI Score (1–10)", f"{psci} / 10")
        st.metric("Confidence", f"{confidence:.0%}")
        st.markdown(
            f'<span class="condition-badge" style="background:{badge_color};">{label}</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Distress breakdown ──
    st.markdown("**Distress breakdown**")
    if surf + pave + struc > 0:
        st.markdown(render_distress_bar(surf, pave, struc), unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Surface defects",     f"{surf:.0f}%")
        c2.metric("Pavement defects",    f"{pave:.0f}%")
        c3.metric("Structural distress", f"{struc:.0f}%")
    else:
        st.write("No significant distress detected.")

    # ── Detected distress types ──
    if distress:
        st.markdown("**Detected distress types**")
        types = distress if isinstance(distress, list) else [d.strip() for d in str(distress).split(";") if d.strip()]
        st.markdown("  \n".join(f"- {t}" for t in types))

    st.divider()

    # ── Rationale ──
    st.markdown("**Model rationale**")
    st.write(rationale)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── JSON download ──
    st.download_button(
        "Download full result (JSON)",
        data=json.dumps(result, indent=2),
        file_name=f"pci_result_{(location_label or 'image').replace(' ', '_')}.json",
        mime="application/json",
    )
