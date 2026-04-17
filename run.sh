#!/usr/bin/env bash
# ============================================================
# run.sh  –  Forest Fire Detection  –  Linux / macOS
# ============================================================
set -e

echo "🔥  FireSense AI – Forest Fire Detection System"
echo "================================================"

# 1. Create virtual environment (if not exists)
if [ ! -d "venv" ]; then
    echo "📦  Creating virtual environment …"
    python3 -m venv venv
fi

# 2. Activate venv
echo "✅  Activating virtual environment …"
source venv/bin/activate

# 3. Install dependencies
echo "📥  Installing dependencies …"
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

# 4. Train model
echo "🤖  Training ML model …"
python src/train_model.py

# 5. Launch Flask
echo ""
echo "🚀  Starting Flask server on http://127.0.0.1:5000"
echo "    Press Ctrl+C to stop."
echo ""
python app.py
