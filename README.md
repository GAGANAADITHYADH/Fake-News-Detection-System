# 🧠 TruthShield AI — Fake News Detection System
### Multilingual AI-Powered Misinformation Detector for Sri Lanka

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 💡 Problem Statement

Fake news spreads rapidly on social media platforms (Facebook, WhatsApp, TikTok), especially in Sri Lanka. This causes:
- **Ethnic tensions** and social unrest
- **Health misinformation** during crises (e.g., COVID-19)  
- **Economic panic** through false financial news
- **Political manipulation** before elections

This project provides an **AI-powered solution** that detects fake news in **Sinhala, Tamil, and English** — the three main languages of Sri Lanka.

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🌐 **Multilingual** | Supports Sinhala (සිංහල), Tamil (தமிழ்), English |
| 🤖 **AI-Powered** | BERT-based multilingual transformer model |
| 📊 **Credibility Score** | 0–100 visual credibility rating |
| 🚩 **Red Flag Detection** | 15+ pattern categories detected |
| ⚡ **Real-time API** | FastAPI backend with < 200ms response |
| 🌍 **Web App** | Clean, mobile-friendly frontend |
| 📦 **Docker Ready** | One-command deployment |
| 🔄 **Batch Analysis** | Up to 10 articles simultaneously |

---

## 🏗️ Project Structure

```
fake-news-detector/
├── backend/
│   ├── main.py          # FastAPI REST API
│   ├── detector.py      # Core detection engine
│   ├── requirements.txt # Python dependencies
│   └── Dockerfile
├── frontend/
│   └── index.html       # Web application UI
├── model/
│   └── train.py         # Model training script
├── data/                # Training datasets (add your CSV files here)
├── docs/
│   └── API.md           # API documentation
├── docker-compose.yml
└── README.md
```

---

## ⚡ Quick Start

### Option 1: Docker (Recommended)
```bash
git clone https://github.com/yourusername/fake-news-detector
cd fake-news-detector
docker-compose up --build
```
- Web App: http://localhost:3000
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Option 2: Manual Setup
```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Frontend (separate terminal)
cd frontend
python -m http.server 3000
```

---

## 🔌 API Reference

### POST `/detect`
Analyze a single piece of text.

**Request:**
```json
{
  "text": "SHOCKING!!! Vaccine causes 5G!! Share before they delete!!",
  "language": "auto",
  "source_url": "https://example.com/article"
}
```

**Response:**
```json
{
  "verdict": "FAKE",
  "confidence": 0.87,
  "label": "🚨 FAKE NEWS",
  "language_detected": "english",
  "explanation": "This content shows 5 red flags of fake news...",
  "red_flags": ["Conspiracy Language", "Viral Language", "Excessive Capitalization"],
  "credibility_score": 13,
  "processing_time": 0.142
}
```

### GET `/stats`
Get detection statistics.

### POST `/batch-detect`
Analyze up to 10 articles at once.

---

## 🧪 Red Flags Detected

| Category | Description |
|---|---|
| Clickbait Caps | EXCESSIVE CAPITALIZATION in text |
| Viral Language | "share", "forward", "breaking", "urgent" |
| Conspiracy Language | "they don't want you to know", "hidden truth" |
| Emotional Manipulation | "shocking", "unbelievable", "outrage" |
| Anonymous Sources | "unnamed sources", "reportedly" |
| Health Misinformation | "miracle cure", "doctors hate" |
| [SL] Ethnic Tension | Sri Lanka-specific ethnic conflict language |
| [SL] Political Hoax | Local political misinformation patterns |
| [SL] Economic Fear | Rupee/economy collapse scaremongering |

---

## 🤖 Model Architecture

- **Base Model:** `bert-base-multilingual-cased` (supports 104 languages)
- **Fine-tuned on:** Sinhala, Tamil, English fake/real news dataset
- **Hybrid Approach:** Transformer model + Rule-based pattern matching
- **Input:** Raw text (up to 512 tokens)
- **Output:** Binary classification (REAL/FAKE) + confidence score

---

## 📊 Adding Your Own Training Data

Place CSV files in the `data/` folder with columns:
- `text` — the news article text
- `label` — 0 for real, 1 for fake

Then run:
```bash
cd model
python train.py
```

**Recommended Datasets:**
- [LIAR Dataset](https://paperswithcode.com/dataset/liar) (English)
- [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) (English)
- Custom Sinhala/Tamil datasets from local news sources

---

## 🌍 LinkedIn Impact Statement

> "Fake news in Sri Lanka has contributed to ethnic violence (2018 Digana riots), vaccine hesitancy during COVID-19, and economic panic during the 2022 crisis. This AI system helps ordinary citizens verify news in their own language before sharing — potentially preventing real-world harm."

---

## 🛣️ Roadmap

- [ ] Browser extension (Chrome/Firefox)
- [ ] WhatsApp bot integration
- [ ] Telegram bot
- [ ] Sinhala NLP model fine-tuning
- [ ] Image/meme fake detection
- [ ] Source credibility database (local SL media)
- [ ] Real-time social media monitoring

---

## 👤 Author

**[Your Name]**  
AI/ML Engineer | Sri Lanka 🇱🇰  
[LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)

---

## 📄 License

MIT License — Free to use, modify, and distribute.
