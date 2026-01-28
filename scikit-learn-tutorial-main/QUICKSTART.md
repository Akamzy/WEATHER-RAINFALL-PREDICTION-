# Quick Start Guide

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify data files exist:**
   - `data/medical-charges.csv`
   - `data/weatherAUS.csv`

## Running the Application

### Streamlit (Recommended)

1. **Start the Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **The app will automatically open in your browser**

3. **Use the interface:**
   - Click on a model tab
   - Click "Train Model" (wait for training to complete)
   - Fill in the input fields
   - Click "Predict" to get results

### Flask API (Alternative)

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **Access the API at:**
   ```
   http://localhost:5000
   ```

## Testing Models

Run the test script to verify all models work:
```bash
python test_models.py
```

## API Usage Examples

### Medical Charges Prediction

```bash
# Train model
curl -X POST http://localhost:5000/api/train/medical

# Predict
curl -X POST http://localhost:5000/api/predict/medical \
  -H "Content-Type: application/json" \
  -d '{
    "age": 30,
    "bmi": 25,
    "children": 0,
    "smoker": "no",
    "sex": "male",
    "region": "southwest"
  }'
```

### Rain Prediction

```bash
# Train logistic regression model
curl -X POST http://localhost:5000/api/train/rain/logistic

# Train decision tree model
curl -X POST http://localhost:5000/api/train/rain/tree \
  -H "Content-Type: application/json" \
  -d '{"model_type": "random_forest", "max_depth": 10}'

# Predict rain
curl -X POST http://localhost:5000/api/predict/rain/logistic \
  -H "Content-Type: application/json" \
  -d '{
    "MinTemp": 15,
    "MaxTemp": 25,
    "Rainfall": 0,
    "Humidity9am": 70,
    "Humidity3pm": 50,
    "Pressure9am": 1015,
    "Pressure3pm": 1013,
    "WindSpeed9am": 20,
    "WindSpeed3pm": 25,
    "RainToday": "No",
    "WindDir9am": "N",
    "WindDir3pm": "N"
  }'
```

## Troubleshooting

- **Port 5000 already in use:** Change the port in `app.py`
- **Data file not found:** Ensure CSV files are in the `data/` directory
- **Model training fails:** Check that all dependencies are installed correctly

