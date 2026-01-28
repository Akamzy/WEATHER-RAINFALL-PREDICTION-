"""
Linear Regression Model for Medical Charges Prediction
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import os

class MedicalChargesModel:
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.numeric_cols = ['age', 'bmi', 'children']
        self.categorical_cols = ['smoker', 'sex', 'region']
        self.is_trained = False
        
    def load_data(self, data_path):
        """Load medical charges dataset"""
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        return pd.read_csv(data_path)
    
    def prepare_data(self, df):
        """Prepare data for training"""
        # Create binary codes for smoker and sex
        smoker_codes = {'no': 0, 'yes': 1}
        sex_codes = {'female': 0, 'male': 1}
        df = df.copy()
        df['smoker_code'] = df['smoker'].map(smoker_codes)
        df['sex_code'] = df['sex'].map(sex_codes)
        
        # One-hot encode region
        region_encoded = self.encoder.fit_transform(df[['region']])
        region_cols = [f'region_{cat[0]}' for cat in self.encoder.categories_]
        for i, col in enumerate(region_cols):
            df[col] = region_encoded[:, i]
        
        return df
    
    def train(self, data_path=None, df=None):
        """Train the model"""
        if df is None:
            if data_path is None:
                data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'medical-charges.csv')
            df = self.load_data(data_path)
        
        df = self.prepare_data(df)
        
        # Scale numeric features
        scaled_numeric = self.scaler.fit_transform(df[self.numeric_cols])
        
        # Prepare categorical features
        cat_cols = ['smoker_code', 'sex_code'] + [col for col in df.columns if col.startswith('region_')]
        categorical_data = df[cat_cols].values
        
        # Combine features
        X = np.concatenate((scaled_numeric, categorical_data), axis=1)
        y = df['charges'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Calculate RMSE
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        train_rmse = np.sqrt(np.mean(np.square(y_train - train_pred)))
        test_rmse = np.sqrt(np.mean(np.square(y_test - test_pred)))
        
        return {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
    
    def predict(self, age, bmi, children, smoker, sex, region):
        """Predict medical charges for a given input"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare input
        smoker_code = 1 if smoker.lower() == 'yes' else 0
        sex_code = 1 if sex.lower() == 'male' else 0
        
        # Scale numeric features
        numeric_input = self.scaler.transform([[age, bmi, children]])
        
        # Encode region (encoder should already be fitted)
        try:
            region_encoded = self.encoder.transform([[region]])
        except:
            # If region not in training data, use zeros (unknown region)
            region_encoded = np.zeros((1, len(self.encoder.categories_[0])))
        
        # Combine features
        cat_features = [smoker_code, sex_code] + region_encoded[0].tolist()
        X = np.concatenate((numeric_input[0], cat_features)).reshape(1, -1)
        
        prediction = self.model.predict(X)[0]
        return float(prediction)
    
    def get_feature_importance(self):
        """Get feature importance (coefficients)"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        feature_names = self.numeric_cols + ['smoker_code', 'sex_code'] + \
                       [f'region_{cat[0]}' for cat in self.encoder.categories_]
        
        return dict(zip(feature_names, self.model.coef_.tolist()))

