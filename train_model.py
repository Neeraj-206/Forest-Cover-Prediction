"""
Main Training Script for Forest Cover Type Prediction
Trains multiple machine learning models and selects the best one
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class ForestCoverPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def load_data(self, file_path='train.csv'):
        """Load and prepare data"""
        print("Loading data...")
        df = pd.read_csv(file_path)
        
        # Separate features and target
        X = df.drop(['Id', 'Cover_Type'], axis=1)
        y = df['Cover_Type']
        
        self.feature_names = X.columns.tolist()
        
        print(f"Dataset shape: {X.shape}")
        print(f"Number of classes: {y.nunique()}")
        print(f"Classes: {sorted(y.unique())}")
        
        return X, y
    
    def prepare_data(self, X, y, test_size=0.2, random_state=42):
        """Split and scale data"""
        print("\nPreparing data...")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train multiple models and evaluate them"""
        print("\n" + "="*80)
        print("TRAINING MODELS")
        print("="*80)
        
        # Initialize models
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                verbose=0
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                verbose=0
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                eval_metric='mlogloss',
                verbosity=0
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        }
        
        results = {}
        
        # Train and evaluate each model
        for name, model in self.models.items():
            print(f"\n{'='*80}")
            print(f"Training {name}...")
            print(f"{'='*80}")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Calculate accuracies
            train_acc = accuracy_score(y_train, y_pred_train)
            test_acc = accuracy_score(y_test, y_pred_test)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy',
                n_jobs=-1
            )
            
            results[name] = {
                'model': model,
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"Train Accuracy: {train_acc:.4f}")
            print(f"Test Accuracy: {test_acc:.4f}")
            print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
            
            # Classification report
            print(f"\nClassification Report for {name}:")
            print(classification_report(y_test, y_pred_test))
        
        return results
    
    def select_best_model(self, results):
        """Select the best model based on cross-validation score"""
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        
        # Create comparison DataFrame
        comparison = pd.DataFrame({
            'Model': list(results.keys()),
            'Train Accuracy': [r['train_accuracy'] for r in results.values()],
            'Test Accuracy': [r['test_accuracy'] for r in results.values()],
            'CV Mean': [r['cv_mean'] for r in results.values()],
            'CV Std': [r['cv_std'] for r in results.values()]
        })
        
        comparison = comparison.sort_values('CV Mean', ascending=False)
        print(comparison.to_string(index=False))
        
        # Select best model
        self.best_model_name = comparison.iloc[0]['Model']
        self.best_model = results[self.best_model_name]['model']
        
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"CV Accuracy: {comparison.iloc[0]['CV Mean']:.4f} (+/- {comparison.iloc[0]['CV Std']*2:.4f})")
        print(f"Test Accuracy: {comparison.iloc[0]['Test Accuracy']:.4f}")
        print(f"{'='*80}")
        
        return comparison
    
    def save_model(self, output_dir='models'):
        """Save the best model and scaler"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save model
        model_path = output_path / 'best_model.pkl'
        joblib.dump(self.best_model, model_path)
        print(f"\n✓ Saved model: {model_path}")
        
        # Save scaler
        scaler_path = output_path / 'scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        print(f"✓ Saved scaler: {scaler_path}")
        
        # Save feature names
        feature_path = output_path / 'feature_names.pkl'
        joblib.dump(self.feature_names, feature_path)
        print(f"✓ Saved feature names: {feature_path}")
        
        # Save model info
        info_path = output_path / 'model_info.txt'
        with open(info_path, 'w') as f:
            f.write(f"Best Model: {self.best_model_name}\n")
            f.write(f"Model Type: {type(self.best_model).__name__}\n")
            f.write(f"Number of Features: {len(self.feature_names)}\n")
        print(f"✓ Saved model info: {info_path}")

def main():
    """Main training pipeline"""
    print("="*80)
    print("FOREST COVER TYPE PREDICTION - MODEL TRAINING")
    print("="*80)
    
    # Initialize predictor
    predictor = ForestCoverPredictor()
    
    # Load data
    X, y = predictor.load_data('train.csv')
    
    # Prepare data
    X_train_scaled, X_test_scaled, X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
    
    # Train models (using unscaled data for tree-based models)
    results = predictor.train_models(X_train, X_test, y_train, y_test)
    
    # Select best model
    comparison = predictor.select_best_model(results)
    
    # Save best model
    predictor.save_model()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()

