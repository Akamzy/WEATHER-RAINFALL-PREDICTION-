"""
Flask Backend API for ML Models
"""
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import sys

# Add models directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from models import MedicalChargesModel, RainPredictionModel, DecisionTreeRainModel

app = Flask(__name__)
CORS(app)

# Initialize models
medical_model = None
rain_logistic_model = None
rain_tree_model = None

# Data paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEDICAL_DATA_PATH = os.path.join(BASE_DIR, 'data', 'medical-charges.csv')
WEATHER_DATA_PATH = os.path.join(BASE_DIR, 'data', 'weatherAUS.csv')

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/train/medical', methods=['POST'])
def train_medical_model():
    """Train the medical charges prediction model"""
    global medical_model
    try:
        medical_model = MedicalChargesModel()
        results = medical_model.train(data_path=MEDICAL_DATA_PATH)
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predict/medical', methods=['POST'])
def predict_medical():
    """Predict medical charges"""
    if medical_model is None:
        return jsonify({
            'success': False,
            'error': 'Model not trained. Please train the model first.'
        }), 400
    
    try:
        data = request.json
        prediction = medical_model.predict(
            age=float(data.get('age')),
            bmi=float(data.get('bmi')),
            children=int(data.get('children')),
            smoker=data.get('smoker', 'no'),
            sex=data.get('sex', 'male'),
            region=data.get('region', 'southwest')
        )
        return jsonify({
            'success': True,
            'prediction': prediction
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/train/rain/logistic', methods=['POST'])
def train_rain_logistic():
    """Train the logistic regression rain prediction model"""
    global rain_logistic_model
    try:
        rain_logistic_model = RainPredictionModel()
        results = rain_logistic_model.train(data_path=WEATHER_DATA_PATH)
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/train/rain/tree', methods=['POST'])
def train_rain_tree():
    """Train the decision tree rain prediction model"""
    global rain_tree_model
    try:
        data = request.json or {}
        model_type = data.get('model_type', 'decision_tree')
        max_depth = data.get('max_depth', 10)
        
        rain_tree_model = DecisionTreeRainModel(model_type=model_type, max_depth=max_depth)
        results = rain_tree_model.train(data_path=WEATHER_DATA_PATH)
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predict/rain/logistic', methods=['POST'])
def predict_rain_logistic():
    """Predict rain using logistic regression"""
    if rain_logistic_model is None:
        return jsonify({
            'success': False,
            'error': 'Model not trained. Please train the model first.'
        }), 400
    
    try:
        data = request.json
        result = rain_logistic_model.predict(**data)
        return jsonify({
            'success': True,
            **result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/predict/rain/tree', methods=['POST'])
def predict_rain_tree():
    """Predict rain using decision tree"""
    if rain_tree_model is None:
        return jsonify({
            'success': False,
            'error': 'Model not trained. Please train the model first.'
        }), 400
    
    try:
        data = request.json
        result = rain_tree_model.predict(**data)
        return jsonify({
            'success': True,
            **result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': {
            'medical': medical_model is not None,
            'rain_logistic': rain_logistic_model is not None,
            'rain_tree': rain_tree_model is not None
        }
    })

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)

