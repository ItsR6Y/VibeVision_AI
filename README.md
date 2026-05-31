# ✨ VibeVision AI

> AI captions that actually match your vibe.

A smart, lightweight social media caption generator powered by **YOLOv8** object detection and **Google Gemini AI**. Upload a photo, pick your vibe, get 3 fire captions — instantly.

---

## 🚀 Features

- 🔍 **YOLO object detection** — runs 100% locally, no cost
- 🧠 **Scene analysis** — rule-based, zero API tokens
- ✍️ **Gemini-powered captions** — only ~150 tokens per call
- 🎭 **10 vibe styles** — mix and match up to 4
- 📊 **Aura Score** — personality meter for your vibe combo
- 🏷️ **Auto hashtags** — based on scene + vibes
- 📋 **Copy captions** — one-click copy for each caption
- 🔄 **Regenerate** — get fresh captions instantly

---

## 📦 Installation

```bash
# 1. Clone or download this project
cd vibevision

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🔑 API Key Setup

1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Create a free API key
3. Paste it into the sidebar when running the app

> **Free tier** gives you ~60 requests/minute — more than enough for demos.

---

## ▶️ How to Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 🗂️ Project Structure

```
vibevision/
│
├── app.py              # Streamlit UI + main logic
├── caption_engine.py   # Gemini API integration
├── scene_analyzer.py   # Rule-based scene description
├── requirements.txt    # Python dependencies
├── README.md
│
├── assets/             # Logo and static assets
├── uploads/            # Temp upload storage
└── outputs/            # (Optional) saved outputs
```

---

## ⚡ How It Works (Low-Cost Architecture)

```
User uploads image
       │
       ▼
  YOLOv8 nano  ──► detects objects (local, free)
       │
       ▼
 Scene Analyzer ──► builds scene description (rule-based, free)
       │
       ▼
  Short Prompt  ──► "3 Gen Z meme captions for: student in café"
       │
       ▼
  Gemini Flash  ──► returns 3 captions (~150 tokens total)
       │
       ▼
   Beautiful UI  ──► shows captions + copy buttons
```

**Image is NEVER sent to Gemini** — only a short text description.

---

## 🎭 Available Vibes

| Vibe | Style |
|------|-------|
| Meme 😂 | Internet humour |
| Gen Z 🫠 | Ironic, lowercase |
| Sad 🥺 | Emotional, relatable |
| Romantic 💕 | Soft & poetic |
| Chill 😌 | Laid-back vibes |
| Deep 🌊 | Philosophical |
| Sigma 🪨 | Hustle culture |
| Gym Bro 💪 | Fitness motivation |
| Soft ☁️ | Aesthetic, pastel |
| Savage 🔥 | Bold & unapologetic |

---

## 📸 Screenshots

*(Add your screenshots here)*

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **AI**: Google Gemini 1.5 Flash
- **Vision**: Ultralytics YOLOv8 nano
- **Image**: Pillow + OpenCV

---

## 🎓 College Project Notes

- Built for minimal API credit usage
- ~150 tokens per Gemini call
- YOLO runs on CPU — no GPU needed
- Gemini free tier: 15 requests/min, 1500/day

---

*Made with ✨ for the vibes*
