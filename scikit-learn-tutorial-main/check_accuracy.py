"""
Quick script to check model accuracy
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from models import RainPredictionModel, DecisionTreeRainModel

print("=" * 60)
print("Training Models and Checking Accuracy")
print("=" * 60)

# Data paths
TRAIN_PATH = 'data/Weather Training Data.csv'
TEST_PATH = 'data/Weather Test Data.csv'

# Test Logistic Regression
print("\n🌧️ Training Logistic Regression Model...")
print("-" * 60)
try:
    lr_model = RainPredictionModel()
    lr_results = lr_model.train(train_path=TRAIN_PATH, test_path=TEST_PATH)
    
    print(f"\n✅ Logistic Regression Results:")
    print(f"   Train Accuracy:     {lr_results['train_accuracy']*100:.2f}%")
    print(f"   Validation Accuracy: {lr_results['val_accuracy']*100:.2f}%")
    if 'test_accuracy' in lr_results:
        print(f"   Test Accuracy:      {lr_results['test_accuracy']*100:.2f}%")
    print(f"   Train Size:         {lr_results['train_size']:,} records")
    print(f"   Validation Size:    {lr_results['val_size']:,} records")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

# Test Decision Tree
print("\n🌳 Training Decision Tree Model...")
print("-" * 60)
try:
    dt_model = DecisionTreeRainModel(model_type='decision_tree', max_depth=10)
    dt_results = dt_model.train(train_path=TRAIN_PATH, test_path=TEST_PATH)
    
    print(f"\n✅ Decision Tree Results:")
    print(f"   Train Accuracy:     {dt_results['train_accuracy']*100:.2f}%")
    print(f"   Validation Accuracy: {dt_results['val_accuracy']*100:.2f}%")
    if 'test_accuracy' in dt_results:
        print(f"   Test Accuracy:      {dt_results['test_accuracy']*100:.2f}%")
    print(f"   Train Size:         {dt_results['train_size']:,} records")
    print(f"   Validation Size:    {dt_results['val_size']:,} records")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

# Test Random Forest
print("\n🌲 Training Random Forest Model...")
print("-" * 60)
try:
    rf_model = DecisionTreeRainModel(model_type='random_forest', max_depth=10)
    rf_results = rf_model.train(train_path=TRAIN_PATH, test_path=TEST_PATH)
    
    print(f"\n✅ Random Forest Results:")
    print(f"   Train Accuracy:     {rf_results['train_accuracy']*100:.2f}%")
    print(f"   Validation Accuracy: {rf_results['val_accuracy']*100:.2f}%")
    if 'test_accuracy' in rf_results:
        print(f"   Test Accuracy:      {rf_results['test_accuracy']*100:.2f}%")
    print(f"   Train Size:         {rf_results['train_size']:,} records")
    print(f"   Validation Size:    {rf_results['val_size']:,} records")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Done!")
print("=" * 60)
