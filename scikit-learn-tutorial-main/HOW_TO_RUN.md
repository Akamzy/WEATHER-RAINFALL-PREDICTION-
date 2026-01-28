# How to Run the Project

## Quick Start (Streamlit - Recommended)

### Option 1: PyCharm
1. Open `streamlit_app.py` in PyCharm
2. Right-click → **Run 'streamlit_app'**
3. Browser opens automatically at `http://localhost:8501`

### Option 2: Terminal/Command Prompt
```bash
cd "C:\Users\DELL 7480\Documents\scikit-learn-tutorial-main\scikit-learn-tutorial-main"
streamlit run streamlit_app.py
```

### Option 3: Double-click (Windows)
Double-click `run_streamlit.bat` file

## What You'll See

1. **Three tabs** at the top:
   - 🏥 Medical Charges
   - 🌧️ Rain Prediction (Logistic)
   - 🌳 Rain Prediction (Tree)

2. **For each model:**
   - Click **"Train Model"** button (left side)
   - Wait for training to complete
   - Fill in the input form (right side)
   - Click **"Predict"** button
   - See results!

## Troubleshooting

**Error: "streamlit not found"**
- Run: `pip install streamlit`

**Error: "Module not found"**
- Run: `pip install -r requirements.txt`

**Port 8501 already in use**
- Streamlit will automatically use the next available port (8502, 8503, etc.)

**Browser doesn't open**
- Manually go to: `http://localhost:8501`

## Alternative: Flask API

If you want to use the Flask API instead:
```bash
python app.py
```
Then access: `http://localhost:5000`

