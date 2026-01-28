# scikit-learn ML Examples

A collection of machine learning projects and examples using [scikit-learn](https://scikit-learn.org/). This repo includes interactive web interfaces for three ML models.

## Features

- **Linear Regression** - Medical charges prediction
- **Logistic Regression** - Rain prediction
- **Decision Trees & Random Forests** - Rain prediction with tree-based models
- **Interactive Web Interface** - Beautiful frontend to interact with all models
- **RESTful API** - Flask backend for model predictions

## Project Structure

```
├── models/
│   ├── linear_regression_model.py    # Medical charges prediction model
│   ├── logistic_regression_model.py  # Rain prediction (logistic)
│   ├── decision_tree_model.py         # Rain prediction (tree-based)
│   └── __init__.py
├── data/
│   ├── medical-charges.csv            # Medical charges dataset
│   └── weatherAUS.csv                # Weather dataset
├── templates/
│   └── index.html                    # Frontend HTML
├── static/
│   ├── style.css                     # Frontend styles
│   └── script.js                     # Frontend JavaScript
├── app.py                            # Flask backend API
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure data files are in the `data/` directory:**
   - `medical-charges.csv`
   - `weatherAUS.csv`

## Usage

### Running the Web Application (Streamlit - Recommended)

1. **Start the Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **The app will automatically open in your browser at:**
   ```
   http://localhost:8501
   ```

3. **Use the web interface:**
   - Select a model tab (Medical Charges, Rain Prediction)
   - Click "Train Model" to train the selected model
   - Fill in the input fields
   - Click "Predict" to get predictions

### Alternative: Flask Backend (API Only)

If you prefer the Flask API backend:
```bash
python app.py
```
Then access the API at `http://localhost:5000`

### Using the Models Programmatically

```python
from models import MedicalChargesModel, RainPredictionModel, DecisionTreeRainModel

# Medical Charges Model
medical_model = MedicalChargesModel()
medical_model.train(data_path='data/medical-charges.csv')
prediction = medical_model.predict(
    age=30, bmi=25, children=0,
    smoker='no', sex='male', region='southwest'
)
print(f"Predicted charges: ${prediction:.2f}")

# Rain Prediction (Logistic Regression)
rain_model = RainPredictionModel()
rain_model.train(data_path='data/weatherAUS.csv')
result = rain_model.predict(
    MinTemp=15, MaxTemp=25, Rainfall=0,
    Humidity9am=70, Humidity3pm=50,
    Pressure9am=1015, Pressure3pm=1013,
    WindSpeed9am=20, WindSpeed3pm=25,
    RainToday='No', WindDir9am='N', WindDir3pm='N'
)
print(f"Will it rain? {result['prediction']}")
print(f"Probability: {result['probability_rain']*100:.2f}%")

# Rain Prediction (Decision Tree)
tree_model = DecisionTreeRainModel(model_type='random_forest', max_depth=10)
tree_model.train(data_path='data/weatherAUS.csv')
result = tree_model.predict(
    MinTemp=15, MaxTemp=25, Rainfall=0,
    Humidity9am=70, Humidity3pm=50,
    Pressure9am=1015, Pressure3pm=1013,
    WindSpeed9am=20, WindSpeed3pm=25,
    RainToday='No', WindDir9am='N', WindDir3pm='N'
)
print(f"Will it rain? {result['prediction']}")
```

## API Endpoints

### Health Check
```
GET /api/health
```

### Medical Charges Model
```
POST /api/train/medical          # Train the model
POST /api/predict/medical        # Get predictions
```

### Rain Prediction (Logistic Regression)
```
POST /api/train/rain/logistic    # Train the model
POST /api/predict/rain/logistic  # Get predictions
```

### Rain Prediction (Decision Tree)
```
POST /api/train/rain/tree        # Train the model
POST /api/predict/rain/tree      # Get predictions
```

## Model Details

### Medical Charges Prediction
- **Model Type:** Linear Regression
- **Features:** Age, BMI, Children, Smoker status, Sex, Region
- **Target:** Medical charges (USD)
- **Evaluation:** RMSE (Root Mean Squared Error)

### Rain Prediction (Logistic Regression)
- **Model Type:** Logistic Regression
- **Features:** Temperature, Rainfall, Humidity, Pressure, Wind Speed/Direction, etc.
- **Target:** Rain Tomorrow (Yes/No)
- **Evaluation:** Accuracy, Confusion Matrix

### Rain Prediction (Decision Tree)
- **Model Type:** Decision Tree or Random Forest
- **Features:** Temperature, Rainfall, Humidity, Pressure, Wind Speed/Direction, etc.
- **Target:** Rain Tomorrow (Yes/No)
- **Evaluation:** Accuracy, Feature Importance

## Requirements

- Python 3.7+
- Flask 2.0+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- plotly

## Troubleshooting

1. **Data file not found errors:**
   - Ensure `medical-charges.csv` and `weatherAUS.csv` are in the `data/` directory
   - Check file paths in the code if using custom locations

2. **Model training errors:**
   - Ensure all required dependencies are installed
   - Check that data files are not corrupted
   - Verify data file formats match expected structure

3. **Port already in use:**
   - Change the port in `app.py` (default: 5000)
   - Or stop the process using port 5000

## Contributing

Pull requests are welcome! Feel free to open issues or suggest improvements.

## License

This project is open source and available for educational purposes.
