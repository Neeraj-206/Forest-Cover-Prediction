"""
Example usage script demonstrating how to use the Forest Cover Predictor
"""

import pandas as pd
from predict import ForestCoverPredictor

def example_single_prediction():
    """Example: Make prediction for a single sample"""
    print("="*80)
    print("EXAMPLE 1: Single Sample Prediction")
    print("="*80)
    
    # Initialize predictor (make sure models are trained first)
    try:
        predictor = ForestCoverPredictor(model_dir='models')
        
        # Example feature values (you would get these from your data)
        sample_features = {
            'Elevation': 2596,
            'Aspect': 51,
            'Slope': 3,
            'Horizontal_Distance_To_Hydrology': 258,
            'Vertical_Distance_To_Hydrology': 0,
            'Horizontal_Distance_To_Roadways': 510,
            'Hillshade_9am': 221,
            'Hillshade_Noon': 232,
            'Hillshade_3pm': 148,
            'Horizontal_Distance_To_Fire_Points': 6279,
            'Wilderness_Area1': 1,
            'Wilderness_Area2': 0,
            'Wilderness_Area3': 0,
            'Wilderness_Area4': 0,
            'Soil_Type1': 0, 'Soil_Type2': 0, 'Soil_Type3': 0, 'Soil_Type4': 0,
            'Soil_Type5': 0, 'Soil_Type6': 0, 'Soil_Type7': 0, 'Soil_Type8': 0,
            'Soil_Type9': 0, 'Soil_Type10': 0, 'Soil_Type11': 0, 'Soil_Type12': 0,
            'Soil_Type13': 0, 'Soil_Type14': 0, 'Soil_Type15': 0, 'Soil_Type16': 0,
            'Soil_Type17': 0, 'Soil_Type18': 0, 'Soil_Type19': 0, 'Soil_Type20': 0,
            'Soil_Type21': 0, 'Soil_Type22': 0, 'Soil_Type23': 0, 'Soil_Type24': 0,
            'Soil_Type25': 0, 'Soil_Type26': 0, 'Soil_Type27': 0, 'Soil_Type28': 0,
            'Soil_Type29': 0, 'Soil_Type30': 0, 'Soil_Type31': 0, 'Soil_Type32': 0,
            'Soil_Type33': 0, 'Soil_Type34': 0, 'Soil_Type35': 0, 'Soil_Type36': 0,
            'Soil_Type37': 0, 'Soil_Type38': 0, 'Soil_Type39': 0, 'Soil_Type40': 0
        }
        
        # Make prediction
        result = predictor.predict_single(sample_features)
        
        print(f"\nPredicted Cover Type: {result['predicted_class']}")
        print("\nClass Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.4f}")
            
    except FileNotFoundError:
        print("Error: Models not found. Please run train_model.py first.")

def example_batch_prediction():
    """Example: Make predictions for multiple samples from CSV"""
    print("\n" + "="*80)
    print("EXAMPLE 2: Batch Prediction from CSV")
    print("="*80)
    
    try:
        predictor = ForestCoverPredictor(model_dir='models')
        
        # Use a subset of training data as example
        # In practice, you would use a separate test file
        print("\nNote: Using first 10 rows of train.csv as example")
        print("In practice, use a separate test file without Cover_Type column")
        
        # Read a small sample
        df = pd.read_csv('train.csv', nrows=10)
        
        # Make predictions
        predictions = predictor.predict('train.csv', 'example_predictions.csv')
        
        print("\nFirst 5 predictions:")
        print(predictions.head())
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run train_model.py first to train the models.")

if __name__ == "__main__":
    print("\n" + "="*80)
    print("FOREST COVER PREDICTION - EXAMPLE USAGE")
    print("="*80)
    print("\nNote: Make sure to run 'python train_model.py' first to train models")
    print("="*80)
    
    # Example 1: Single prediction
    example_single_prediction()
    
    # Example 2: Batch prediction
    # Uncomment the line below to test batch prediction
    # example_batch_prediction()

