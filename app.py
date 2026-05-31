"""
app.py
------
VibeVision AI — Streamlit entry point.
Run with: streamlit run app.py
"""

import random
from pathlib import Path

import streamlit as st
from PIL import Image

# ─── YOLO loader — uses cached model, never re-downloads ─────────────────────
@st.cache_resource(show_spinner=False)
def load_yolo():
    from ultralytics import YOLO
    candidates = [
        Path("yolov8n.pt"),
        Path.home() / ".cache" / "ultralytics" / "yolov8n.pt",
        Path.home() / "AppData" / "Local" / "Ultralytics" / "yolov8n.pt",
    ]
    for p in candidates:
        if p.exists():
            return YOLO(str(p))
    return YOLO("yolov8n.pt")

def run_yolo(image: Image.Image) -> list[dict]:
    """
    Run YOLO on a PIL image with improved detection:
    - Lower confidence threshold (0.20) to catch more objects
    - Two passes: original size + slightly resized for small objects
    - Returns list of dicts: {name, confidence}
    """
    import numpy as np
    model = load_yolo()
    img_rgb = np.array(image.convert("RGB"))

    seen = {}  # name -> best confidence

    # Pass 1 — full resolution
    for r in model(img_rgb, conf=0.20, verbose=False):
        for box in r.boxes:
            name = r.names[int(box.cls)]
            conf = float(box.conf)
            if name not in seen or conf > seen[name]:
                seen[name] = conf

    # Pass 2 — resized to 1280px wide (catches small/distant objects)
    h, w = img_rgb.shape[:2]
    if w < 1280:
        scale = 1280 / w
        import cv2
        img_large = cv2.resize(img_rgb, (1280, int(h * scale)))
    else:
        img_large = img_rgb

    for r in model(img_large, conf=0.20, imgsz=1280, verbose=False):
        for box in r.boxes:
            name = r.names[int(box.cls)]
            conf = float(box.conf)
            if name not in seen or conf > seen[name]:
                seen[name] = conf

    # Sort by confidence descending
    return [{"name": k, "conf": v} for k, v in sorted(seen.items(), key=lambda x: -x[1])]

# ─── Page config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="VibeVision AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={},
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #0a0a0f;
    --surface:   #13131a;
    --surface2:  #1c1c26;
    --border:    #2a2a3a;
    --accent1:   #7c3aed;
    --accent2:   #ec4899;
    --accent3:   #06b6d4;
    --text:      #e8e8f0;
    --muted:     #6b6b80;
    --success:   #10b981;
    --radius:    16px;
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(124,58,237,0.15) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 110%, rgba(236,72,153,0.10) 0%, transparent 60%),
        var(--bg) !important;
}

/* Hide Streamlit chrome + sidebar */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stSidebar"] { display: none; }

/* ── Typography ── */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

/* ── Block container ── */
.block-container {
    max-width: 1100px !important;
    padding: 2rem 2rem !important;
}

/* ── Header ── */
.vv-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.vv-logo-text {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #ec4899 50%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
}
.vv-tagline {
    font-size: 1.05rem;
    color: var(--muted);
    margin-top: 0.3rem;
    font-weight: 300;
    letter-spacing: 0.3px;
}

/* ── Cards / panels ── */
.vv-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 1.5px dashed var(--accent1) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent2) !important;
    background: rgba(124,58,237,0.05) !important;
}

/* ── Image preview ── */
[data-testid="stImage"] img {
    border-radius: var(--radius) !important;
    border: 1px solid var(--border) !important;
}

/* ── Multiselect ── */
[data-testid="stMultiSelect"] > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
.stMultiSelect [data-baseweb="tag"] {
    background: linear-gradient(135deg, var(--accent1), var(--accent2)) !important;
    border-radius: 20px !important;
    font-size: 0.8rem !important;
}

/* ── Primary button ── */
.stButton > button[kind="primary"],
.stButton > button {
    background: linear-gradient(135deg, var(--accent1) 0%, var(--accent2) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.7rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.35) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(236,72,153,0.4) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Caption cards ── */
.caption-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    margin: 0.6rem 0;
    position: relative;
    transition: border-color 0.2s, transform 0.2s;
}
.caption-card:hover {
    border-color: var(--accent1);
    transform: translateX(4px);
}
.caption-num {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--accent2);
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.caption-text {
    font-size: 1.05rem;
    color: var(--text);
    line-height: 1.5;
    font-weight: 400;
}

/* ── Object pill tags ── */
.obj-pill {
    display: inline-block;
    background: rgba(6,182,212,0.12);
    border: 1px solid rgba(6,182,212,0.3);
    color: var(--accent3);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin: 2px 3px;
    font-weight: 500;
}

/* ── Scene badge ── */
.scene-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(124,58,237,0.12);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    color: #a78bfa;
    font-size: 0.85rem;
    font-weight: 500;
    margin-top: 0.5rem;
}

/* ── Stat row ── */
.stat-row {
    display: flex;
    gap: 1rem;
    margin: 1rem 0;
}
.stat-box {
    flex: 1;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
}
.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-label {
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 2px;
}

/* ── Aura score ── */
.aura-bar-wrap {
    background: var(--surface2);
    border-radius: 50px;
    height: 8px;
    overflow: hidden;
    margin: 0.4rem 0 0.2rem;
}
.aura-bar-fill {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2), var(--accent3));
    transition: width 0.8s ease;
}

/* ── Spinner override ── */
[data-testid="stSpinner"] > div {
    border-top-color: var(--accent2) !important;
}

/* ── Section labels ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Text inputs ── */
[data-testid="stTextInput"] input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
}

/* ── Info / warning boxes ── */
[data-testid="stAlert"] {
    border-radius: var(--radius) !important;
    border: none !important;
}

</style>
""", unsafe_allow_html=True)

# ─── Constants ───────────────────────────────────────────────────────────────
VIBES = [
    "Meme 😂", "Gen Z 🫠", "Sad 🥺", "Romantic 💕",
    "Chill 😌", "Deep 🌊", "Sigma 🪨", "Gym Bro 💪",
    "Soft ☁️", "Savage 🔥",
]
VIBE_SUGGESTIONS = [
    ["Gen Z 🫠", "Meme 😂"],
    ["Sad 🥺", "Deep 🌊"],
    ["Romantic 💕", "Soft ☁️"],
    ["Sigma 🪨", "Savage 🔥"],
    ["Gym Bro 💪", "Chill 😌"],
]
AURA_COMBOS = {
    frozenset(["Gym Bro 💪", "Sigma 🪨"]): ("Sigma Grindset", 98),
    frozenset(["Romantic 💕", "Soft ☁️"]): ("Cottagecore Princess", 91),
    frozenset(["Gen Z 🫠", "Meme 😂"]): ("Chronically Online", 87),
    frozenset(["Sad 🥺", "Deep 🌊"]): ("Certified Overthinker", 82),
    frozenset(["Savage 🔥", "Gen Z 🫠"]): ("Main Character Energy", 95),
}

# ─── Session state defaults ───────────────────────────────────────────────────
for key, default in {
    "captions": [],
    "scene": "",
    "objects": [],
    "generated": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── HEADER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="vv-header">
    <div class="vv-logo-text">✨ VibeVision AI</div>
    <div class="vv-tagline">AI captions that actually match your vibe.</div>
</div>
""", unsafe_allow_html=True)

# ─── MAIN LAYOUT ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ── LEFT: Upload ──────────────────────────────────────────────────────────────
with col_left:
    st.markdown('<div class="section-label">📸 Drop Your Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, use_container_width=True, caption="")

        # Show image stats
        w, h = image.size
        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-box">
                <div class="stat-value">{w}×{h}</div>
                <div class="stat-label">Resolution</div>
            </div>
            <div class="stat-box">
                <div class="stat-value">{round(uploaded.size/1024)}KB</div>
                <div class="stat-label">Size</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:var(--muted);">
            <div style="font-size:2.5rem;">🖼️</div>
            <div style="margin-top:0.5rem;font-size:0.9rem;">JPG, PNG, WEBP supported</div>
        </div>
        """, unsafe_allow_html=True)
        image = None

# ── RIGHT: Vibe picker + generate ─────────────────────────────────────────────
with col_right:
    st.markdown('<div class="section-label">🎭 Choose Your Vibes</div>', unsafe_allow_html=True)

    selected_vibes = st.multiselect(
        "Select vibes",
        options=VIBES,
        default=[],
        max_selections=4,
        label_visibility="collapsed",
        placeholder="Pick 1–4 vibes to mix...",
    )

    # Random vibe suggestion
    if st.button("🎲 Suggest a Vibe Combo"):
        suggestion = random.choice(VIBE_SUGGESTIONS)
        st.session_state["suggested"] = suggestion
        st.info(f"Try: **{' + '.join(suggestion)}**")

    st.markdown("---")

    # ── Ollama status indicator ────────────────────────────────────────────────
    from caption_engine import check_ollama_running
    ollama_ok = check_ollama_running()
    if ollama_ok:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:8px;background:rgba(16,185,129,0.08);'
            'border:1px solid rgba(16,185,129,0.25);border-radius:10px;padding:0.6rem 1rem;'
            'font-size:0.82rem;color:#10b981;">'
            '<span style="font-size:1rem;">🟢</span>'
            '<span><strong>Gemma 2B</strong> · running on Ollama</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:8px;background:rgba(239,68,68,0.08);'
            'border:1px solid rgba(239,68,68,0.25);border-radius:10px;padding:0.6rem 1rem;'
            'font-size:0.82rem;color:#f87171;">'
            '<span style="font-size:1rem;">🔴</span>'
            '<span>Ollama not detected &nbsp;·&nbsp; run <code style="background:rgba(255,255,255,0.08);'
            'padding:1px 6px;border-radius:4px;">ollama serve</code></span>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Vibe meter
    if selected_vibes:
        meter_score = min(100, len(selected_vibes) * 25 + random.randint(10, 25))
        # Aura personality
        frozen = frozenset(selected_vibes)
        personality, aura_score = None, meter_score
        for combo_key, (label, score) in AURA_COMBOS.items():
            if combo_key.issubset(frozen):
                personality, aura_score = label, score
                break

        st.markdown(f"""
        <div class="vv-card" style="padding:1rem 1.2rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="section-label" style="margin:0;">✨ Aura Score</span>
                <span style="font-family:'Syne',sans-serif;font-weight:800;font-size:1.1rem;
                      background:linear-gradient(135deg,#a78bfa,#ec4899);
                      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                      background-clip:text;">{aura_score}</span>
            </div>
            <div class="aura-bar-wrap"><div class="aura-bar-fill" style="width:{aura_score}%;"></div></div>
            <div style="font-size:0.78rem;color:var(--muted);margin-top:4px;">
                {f'Personality: <span style="color:#a78bfa;font-weight:600;">{personality}</span>' if personality else "Vibe combo: " + " + ".join(v.split()[0] for v in selected_vibes)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # GENERATE button
    generate_disabled = not (image and selected_vibes and ollama_ok)
    hint = ""
    if not ollama_ok:
        hint = "⚠️ Start Ollama first: ollama serve"
    elif not image:
        hint = "⚠️ Upload an image first"
    elif not selected_vibes:
        hint = "⚠️ Pick at least one vibe"

    if hint:
        st.caption(hint)

    if st.button("Generate Captions ✨", disabled=generate_disabled, use_container_width=True):
        with st.spinner("Analyzing the vibes... 👀"):
            # Step 1 — YOLO detects objects (two-pass, low threshold)
            detections = run_yolo(image)
            detected_names = [d["name"] for d in detections]

            # Step 2 — Build rich scene description
            from scene_analyzer import build_rich_description, format_objects_for_display
            scene = build_rich_description(detected_names)

            # Step 3 — Clean vibe names (strip emoji for prompt)
            clean_vibes = [v.split()[0] for v in selected_vibes]

            # Step 4 — Gemma 2B caption generation via Ollama
            from caption_engine import generate_captions
            try:
                captions = generate_captions(scene, clean_vibes)
                st.session_state["captions"] = captions
                st.session_state["scene"] = scene
                st.session_state["objects"] = detections
                st.session_state["generated"] = True
            except Exception as e:
                st.error(f"Gemma error: {e}")

# ─── OUTPUT SECTION ──────────────────────────────────────────────────────────
if st.session_state["generated"] and st.session_state["captions"]:
    st.markdown("---")

    st.markdown('<div class="section-label" style="text-align:center;">🎯 Your Captions</div>', unsafe_allow_html=True)

    # Detection summary with confidence scores
    if st.session_state["objects"]:
        pills = ""
        for d in st.session_state["objects"]:
            conf = d["conf"]
            # Color: green >0.7, yellow 0.4–0.7, cyan <0.4
            color = "#10b981" if conf > 0.7 else "#f59e0b" if conf > 0.4 else "#06b6d4"
            border = color.replace(")", ", 0.3)").replace("rgb", "rgba") if "rgb" in color else color
            pills += (
                f'<span class="obj-pill" style="border-color:{color}33;color:{color};">'
                f'{d["name"]} <span style="opacity:0.6;font-size:0.7em;">{int(conf*100)}%</span>'
                f'</span>'
            )
        st.markdown(f"""
        <div style="text-align:center;margin-bottom:0.5rem;">
            <div style="font-size:0.78rem;color:var(--muted);margin-bottom:6px;">
                🔍 Detected {len(st.session_state["objects"])} objects
            </div>
            {pills}
        </div>
        <div style="text-align:center;margin-top:0.6rem;">
            <span class="scene-badge">🎬 {st.session_state["scene"]}</span>
        </div>
        <br/>
        """, unsafe_allow_html=True)

    # Caption cards
    cap_cols = st.columns(3, gap="medium")
    icons = ["1️⃣", "2️⃣", "3️⃣"]
    for i, (col, cap) in enumerate(zip(cap_cols, st.session_state["captions"])):
        with col:
            char_count = len(cap)
            st.markdown(f"""
            <div class="caption-card">
                <div class="caption-num">CAPTION {i+1}</div>
                <div class="caption-text">{cap}</div>
                <div style="margin-top:0.6rem;font-size:0.7rem;color:var(--muted);">{char_count} chars</div>
            </div>
            """, unsafe_allow_html=True)
            # Copy via text area trick
            st.text_area(
                f"Copy caption {i+1}",
                value=cap,
                height=80,
                label_visibility="collapsed",
                key=f"copy_{i}",
            )

    st.markdown("<br/>", unsafe_allow_html=True)
    regen_col, _ = st.columns([1, 2])
    with regen_col:
        if st.button("🔄 Regenerate Captions"):
            st.session_state["generated"] = False
            st.rerun()

    # Hashtag suggestion
    with st.expander("# 🏷️ Suggested Hashtags"):
        scene_words = st.session_state["scene"].replace(" ", "").replace("'", "").replace("é", "e")
        vibe_tags = [f"#{v.split()[0].lower()}" for v in (selected_vibes if selected_vibes else [])]
        base_tags = [f"#{scene_words}", "#vibevision", "#contentcreator", "#fyp", "#aesthetic"]
        all_tags = " ".join(vibe_tags + base_tags)
        st.code(all_tags, language=None)
