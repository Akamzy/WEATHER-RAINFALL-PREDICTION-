"""
Decision Tree Model for Rain Prediction
"""
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

class DecisionTreeRainModel:
    def __init__(self, model_type='decision_tree', max_depth=10):
        """
        Initialize decision tree model
        model_type: 'decision_tree' or 'random_forest'
        """
        if model_type == 'decision_tree':
            self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, max_depth=max_depth, random_state=42)
        else:
            raise ValueError("model_type must be 'decision_tree' or 'random_forest'")
        
        self.model_type = model_type
        self.scaler = MinMaxScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.numeric_cols = None
        self.categorical_cols = None
        self.is_trained = False
        
    def load_data(self, train_path=None, test_path=None):
        """Load weather dataset - supports new train/test split"""
        if train_path is None:
            train_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'Weather Training Data.csv')
        if test_path is None:
            test_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'Weather Test Data.csv')
        
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training data file not found: {train_path}")
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test data file not found: {test_path}")
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        # Convert RainTomorrow from 0/1 to Yes/No if needed
        if 'RainTomorrow' in train_df.columns:
            # Check if it's numeric (0/1) or already string
            if train_df['RainTomorrow'].dtype in ['int64', 'float64']:
                train_df['RainTomorrow'] = train_df['RainTomorrow'].map({0: 'No', 1: 'Yes', 0.0: 'No', 1.0: 'Yes'})
        
        return train_df, test_df
    
    def prepare_data(self, train_df, test_df=None):
        """Prepare data for training"""
        # Use provided train/test split or create validation from train
        if test_df is None:
            # Fallback: split train_df if no test provided
            year = pd.to_datetime(train_df['Date']).dt.year if 'Date' in train_df.columns else None
            if year is not None:
                train_df_split = train_df[year < 2015].copy()
                val_df = train_df[year == 2015].copy()
                test_df = train_df[year > 2015].copy()
            else:
                from sklearn.model_selection import train_test_split
                train_df_split, test_df = train_test_split(train_df, test_size=0.2, random_state=42)
                train_df_split, val_df = train_test_split(train_df_split, test_size=0.25, random_state=42)
        else:
            train_df_split = train_df.copy()
            val_df = train_df.sample(frac=0.2, random_state=42).copy()  # Create validation from train
        
        # Get input and target columns (skip row ID if present)
        input_cols = [col for col in train_df_split.columns if col not in ['RainTomorrow', 'row ID', 'Date']]
        target_col = 'RainTomorrow'
        
        # Separate numeric and categorical columns
        train_inputs = train_df_split[input_cols].copy()
        numeric_cols = train_inputs.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = train_inputs.select_dtypes('object').columns.tolist()
        
        # Remove 'Temp3pm' from numeric_cols if it exists
        if 'Temp3pm' in numeric_cols:
            numeric_cols.remove('Temp3pm')
        
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        
        # Combine all data for fitting preprocessors
        all_data = pd.concat([train_df_split, val_df, test_df], ignore_index=True) if test_df is not None else train_df_split
        
        # Impute missing values in numeric columns
        self.imputer.fit(all_data[numeric_cols])
        train_inputs[numeric_cols] = self.imputer.transform(train_inputs[numeric_cols])
        val_inputs = val_df[input_cols].copy()
        val_inputs[numeric_cols] = self.imputer.transform(val_inputs[numeric_cols])
        test_inputs = test_df[input_cols].copy()
        test_inputs[numeric_cols] = self.imputer.transform(test_inputs[numeric_cols])
        
        # Scale numeric features
        self.scaler.fit(all_data[numeric_cols])
        train_inputs[numeric_cols] = self.scaler.transform(train_inputs[numeric_cols])
        val_inputs[numeric_cols] = self.scaler.transform(val_inputs[numeric_cols])
        test_inputs[numeric_cols] = self.scaler.transform(test_inputs[numeric_cols])
        
        # Encode categorical features
        self.encoder.fit(all_data[categorical_cols])
        encoded_cols = list(self.encoder.get_feature_names_out(categorical_cols))
        
        train_encoded = self.encoder.transform(train_inputs[categorical_cols])
        val_encoded = self.encoder.transform(val_inputs[categorical_cols])
        test_encoded = self.encoder.transform(test_inputs[categorical_cols])
        
        # Combine features
        X_train = np.concatenate((train_inputs[numeric_cols].values, train_encoded), axis=1)
        X_val = np.concatenate((val_inputs[numeric_cols].values, val_encoded), axis=1)
        X_test = np.concatenate((test_inputs[numeric_cols].values, test_encoded), axis=1)
        
        y_train = train_df_split[target_col].values
        y_val = val_df[target_col].values
        y_test = test_df[target_col].values if target_col in test_df.columns else None
        
        return X_train, X_val, X_test, y_train, y_val, y_test, encoded_cols
    
    def train(self, train_path=None, test_path=None):
        """Train the model"""
        train_df, test_df = self.load_data(train_path, test_path)
        X_train, X_val, X_test, y_train, y_val, y_test, encoded_cols = self.prepare_data(train_df, test_df)
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Calculate accuracy
        train_acc = accuracy_score(y_train, self.model.predict(X_train))
        val_acc = accuracy_score(y_val, self.model.predict(X_val))
        test_acc = accuracy_score(y_test, self.model.predict(X_test)) if y_test is not None else None
        
        # Get feature importance
        if self.model_type == 'random_forest':
            feature_importance = dict(zip(
                self.numeric_cols + encoded_cols,
                self.model.feature_importances_
            ))
        else:
            feature_importance = dict(zip(
                self.numeric_cols + encoded_cols,
                self.model.feature_importances_
            ))
        
        result = {
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'train_size': len(X_train),
            'val_size': len(X_val),
            'feature_importance': feature_importance
        }
        if test_acc is not None:
            result['test_accuracy'] = test_acc
            result['test_size'] = len(X_test)
        return result
    
    def predict(self, **kwargs):
        """Predict rain for given weather conditions"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare numeric features (using defaults for missing values)
        numeric_values = []
        for col in self.numeric_cols:
            if col in kwargs:
                numeric_values.append(kwargs[col])
            else:
                # Use mean value if not provided
                numeric_values.append(self.imputer.statistics_[self.numeric_cols.index(col)])
        
        # Scale numeric features
        numeric_scaled = self.scaler.transform([numeric_values])
        
        # Prepare categorical features
        categorical_values = []
        for col in self.categorical_cols:
            if col in kwargs:
                categorical_values.append(kwargs[col])
            else:
                # Use most frequent if not provided
                categorical_values.append('Unknown')
        
        # Encode categorical features
        categorical_encoded = self.encoder.transform([categorical_values])
        
        # Combine features
        X = np.concatenate((numeric_scaled[0], categorical_encoded[0])).reshape(1, -1)
        
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        return {
            'prediction': prediction,
            'probability_no_rain': float(probability[0]),
            'probability_rain': float(probability[1])
        }
    
    def get_feature_importance(self, top_n=10):
        """Get top N most important features"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        feature_names = self.numeric_cols + list(self.encoder.get_feature_names_out(self.categorical_cols))
        importances = self.model.feature_importances_
        
        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_n]
        
        return {
            feature_names[i]: float(importances[i]) 
            for i in indices
        }

