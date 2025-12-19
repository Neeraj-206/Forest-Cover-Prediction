"""
Prediction Script for Forest Cover Type Prediction
Loads trained model and makes predictions on new data
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

class ForestCoverPredictor:
    def __init__(self, model_dir='models'):
        """Initialize predictor with saved model"""
        self.model_dir = Path(model_dir)
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model, scaler, and feature names"""
        try:
            # Load model
            model_path = self.model_dir / 'best_model.pkl'
            self.model = joblib.load(model_path)
            print(f"✓ Loaded model from {model_path}")
            
            # Load scaler
            scaler_path = self.model_dir / 'scaler.pkl'
            self.scaler = joblib.load(scaler_path)
            print(f"✓ Loaded scaler from {scaler_path}")
            
            # Load feature names
            feature_path = self.model_dir / 'feature_names.pkl'
            self.feature_names = joblib.load(feature_path)
            print(f"✓ Loaded feature names from {feature_path}")
            
        except FileNotFoundError as e:
            print(f"Error: Model files not found in {self.model_dir}")
            print("Please run train_model.py first to train and save the model.")
            sys.exit(1)
    
    def prepare_features(self, df):
        """Prepare features for prediction"""
        # Check if Id column exists
        has_id = 'Id' in df.columns
        
        # Extract features (drop Id and Cover_Type if present)
        feature_cols = [col for col in df.columns 
                       if col not in ['Id', 'Cover_Type']]
        
        # Check if all required features are present
        missing_features = set(self.feature_names) - set(feature_cols)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Select and order features
        X = df[self.feature_names].copy()
        
        return X, has_id
    
    def predict(self, input_file, output_file='predictions.csv'):
        """Make predictions on new data"""
        print(f"\nLoading data from {input_file}...")
        df = pd.read_csv(input_file)
        
        print(f"Data shape: {df.shape}")
        
        # Prepare features
        X, has_id = self.prepare_features(df)
        
        # Scale features (if needed - tree-based models don't require scaling)
        # But we'll scale for consistency
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        print("Making predictions...")
        predictions = self.model.predict(X_scaled)
        
        # Create output DataFrame
        if has_id:
            output_df = pd.DataFrame({
                'Id': df['Id'],
                'Cover_Type': predictions
            })
        else:
            output_df = pd.DataFrame({
                'Cover_Type': predictions
            })
        
        # Save predictions
        output_df.to_csv(output_file, index=False)
        print(f"✓ Predictions saved to {output_file}")
        
        # Display prediction distribution
        print("\nPrediction Distribution:")
        print(output_df['Cover_Type'].value_counts().sort_index())
        
        return output_df
    
    def predict_single(self, features_dict):
        """Make prediction for a single sample"""
        # Convert to DataFrame
        df = pd.DataFrame([features_dict])
        
        # Prepare features
        X, _ = self.prepare_features(df)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        
        return {
            'predicted_class': int(prediction),
            'probabilities': {
                f'Class_{i+1}': float(prob) 
                for i, prob in enumerate(probabilities)
            }
        }

def main():
    """Main prediction function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict Forest Cover Type')
    parser.add_argument('input_file', type=str, help='Path to input CSV file')
    parser.add_argument('-o', '--output', type=str, default='predictions.csv',
                       help='Path to output CSV file (default: predictions.csv)')
    parser.add_argument('-m', '--model_dir', type=str, default='models',
                       help='Path to model directory (default: models)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("FOREST COVER TYPE PREDICTION")
    print("="*80)
    
    # Initialize predictor
    predictor = ForestCoverPredictor(model_dir=args.model_dir)
    
    # Make predictions
    predictions = predictor.predict(args.input_file, args.output)
    
    print("\n" + "="*80)
    print("PREDICTION COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()

