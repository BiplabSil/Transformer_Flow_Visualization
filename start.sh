#!/bin/bash
# ─────────────────────────────────────────────────
#  Transformer Architecture Visualizer — Startup
# ─────────────────────────────────────────────────

echo ""
echo "  ⚡  Transformer Architecture Visualizer"
echo "  ────────────────────────────────────────"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
  echo "  ✗  python3 not found. Please install Python 3.9+"
  exit 1
fi

# Check .env
if [ ! -f backend/.env ]; then
  echo "  ✗  backend/.env not found. Creating template..."
  echo "OPENAI_API_KEY=your_openai_api_key_here" > backend/.env
fi

if grep -q "your_openai_api_key_here" backend/.env; then
  echo "  ⚠   Please set your OPENAI_API_KEY in backend/.env"
  echo ""
fi

# Install dependencies
echo "  →  Installing Python dependencies..."
cd backend
pip install -r requirements.txt -q

# Start server
echo ""
echo "  ✓  Starting FastAPI backend on http://localhost:8000"
echo "  ✓  Open frontend/index.html in your browser"
echo ""
echo "  ─  Press Ctrl+C to stop"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
