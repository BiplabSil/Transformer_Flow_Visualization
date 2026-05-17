# ⚡ Transformer Architecture Visualizer
### A Component-wise Deep Dive · End-to-End Translation Pipeline
**Proprietary of Biplab Sil · LLM Science Series · 2026**

---

## Overview

A full-stack web application that **visualizes every step of the Transformer encoder-decoder pipeline** for a translation task — from raw text input to the final translated output. Every step uses real computation (no mock data):

| Step | Component | What Happens |
|------|-----------|-------------|
| ① | **Input Layer** | Raw UTF-8 text received |
| ② | **Tokenisation** | BPE via `cl100k_base` (tiktoken) → Token IDs |
| ③ | **Input Embedding** | `text-embedding-3-small` (OpenAI) → 1536-dim vectors |
| ④ | **Positional Encoding** | Sinusoidal PE added to embeddings |
| ⑤ | **Encoder Block** | Scaled dot-product attention heatmap + FFN preview |
| ⑥ | **Decoder Block** | Auto-regressive steps via GPT-4o-mini (LangChain) |
| ⑦ | **Linear + Softmax** | Logits → probability distribution visualization |
| ⑧ | **Output** | Final translated text |

---

## Project Structure

```
transformer-viz/
├── backend/
│   ├── main.py          # FastAPI server — all pipeline logic
│   ├── requirements.txt # Python dependencies
│   └── .env             # ← PUT YOUR OPENAI_API_KEY HERE
├── frontend/
│   └── index.html       # Complete single-file web UI
├── start.sh             # One-command startup
└── README.md
```

---

## Setup

### 1. Set your OpenAI API Key

Edit `backend/.env`:
```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

### 2. Install dependencies & start backend

```bash
# Option A — Use the start script
chmod +x start.sh
./start.sh

# Option B — Manual
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Open the frontend

Simply open `frontend/index.html` in your browser.

> **No build step required.** The frontend is a pure HTML/CSS/JS single file.

---

## Usage

1. Type any English text in the **Input Prompt** field
2. Select a **Target Language** (French, German, Spanish, Japanese, Hindi, Bengali, etc.)
3. Make sure **Backend URL** points to your running server (`http://localhost:8000`)
4. Click **▶ Run Pipeline**

Each pipeline step card will animate in sequence. Use:
- **ℹ button** → Toggle the explanation text for that step
- **− / + button** → Collapse or expand the step results

---

## Technical Stack

| Layer | Technology |
|-------|-----------|
| Backend Framework | FastAPI + Uvicorn |
| LLM | GPT-4o-mini via LangChain (`ChatOpenAI`) |
| Embeddings | `text-embedding-3-small` via OpenAI SDK |
| Tokenisation | `tiktoken` cl100k_base (BPE) |
| Positional Encoding | Custom numpy sinusoidal implementation |
| Attention | Scaled dot-product (numpy) for visualization |
| Frontend | Vanilla HTML/CSS/JS (no framework, no build step) |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/pipeline` | Run full transformer pipeline |

### POST /pipeline

**Request:**
```json
{
  "text": "I love to eat apple",
  "target_language": "French"
}
```

**Response:** Full pipeline data including tokenization, embeddings, PE vectors, attention weights, decoder steps, softmax probabilities, and final translation.

---

*Biplab Sil · LLM Science Series · 2026*
