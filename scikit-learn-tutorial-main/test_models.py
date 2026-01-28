"""
Test script to verify all models work correctly
"""
import os
import sys

# Add models directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

def test_medical_model():
    """Test medical charges model"""
    print("Testing Medical Charges Model...")
    try:
        from models import MedicalChargesModel
        
        model = MedicalChargesModel()
        data_path = os.path.join('data', 'medical-charges.csv')
        
        if not os.path.exists(data_path):
            print(f"  ⚠ Data file not found: {data_path}")
            return False
        
        results = model.train(data_path=data_path)
        print(f"  ✓ Model trained successfully")
        print(f"    Train RMSE: {results['train_rmse']:.2f}")
        print(f"    Test RMSE: {results['test_rmse']:.2f}")
        
        # Test prediction
        prediction = model.predict(
            age=30, bmi=25, children=0,
            smoker='no', sex='male', region='southwest'
        )
        print(f"  ✓ Prediction test: ${prediction:.2f}")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def test_rain_logistic():
    """Test rain prediction logistic model"""
    print("\nTesting Rain Prediction (Logistic Regression)...")
    try:
        from models import RainPredictionModel
        
        model = RainPredictionModel()
        data_path = os.path.join('data', 'weatherAUS.csv')
        
        if not os.path.exists(data_path):
            print(f"  ⚠ Data file not found: {data_path}")
            return False
        
        results = model.train(data_path=data_path)
        print(f"  ✓ Model trained successfully")
        print(f"    Train Accuracy: {results['train_accuracy']*100:.2f}%")
        print(f"    Test Accuracy: {results['test_accuracy']*100:.2f}%")
        
        # Test prediction
        result = model.predict(
            MinTemp=15, MaxTemp=25, Rainfall=0,
            Humidity9am=70, Humidity3pm=50,
            Pressure9am=1015, Pressure3pm=1013,
            WindSpeed9am=20, WindSpeed3pm=25,
            RainToday='No', WindDir9am='N', WindDir3pm='N'
        )
        print(f"  ✓ Prediction test: {result['prediction']} ({result['probability_rain']*100:.2f}% chance)")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_rain_tree():
    """Test rain prediction tree model"""
    print("\nTesting Rain Prediction (Decision Tree)...")
    try:
        from models import DecisionTreeRainModel
        
        model = DecisionTreeRainModel(model_type='decision_tree', max_depth=10)
        data_path = os.path.join('data', 'weatherAUS.csv')
        
        if not os.path.exists(data_path):
            print(f"  ⚠ Data file not found: {data_path}")
            return False
        
        results = model.train(data_path=data_path)
        print(f"  ✓ Model trained successfully")
        print(f"    Train Accuracy: {results['train_accuracy']*100:.2f}%")
        print(f"    Test Accuracy: {results['test_accuracy']*100:.2f}%")
        
        # Test prediction
        result = model.predict(
            MinTemp=15, MaxTemp=25, Rainfall=0,
            Humidity9am=70, Humidity3pm=50,
            Pressure9am=1015, Pressure3pm=1013,
            WindSpeed9am=20, WindSpeed3pm=25,
            RainToday='No', WindDir9am='N', WindDir3pm='N'
        )
        print(f"  ✓ Prediction test: {result['prediction']} ({result['probability_rain']*100:.2f}% chance)")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    print("=" * 50)
    print("Testing ML Models")
    print("=" * 50)
    
    results = []
    results.append(test_medical_model())
    results.append(test_rain_logistic())
    results.append(test_rain_tree())
    
    print("\n" + "=" * 50)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("=" * 50)
    
    if all(results):
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print("\n✗ Some tests failed")
        sys.exit(1)

