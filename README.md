# Forest Cover Type Prediction

A machine learning project to predict forest cover types using cartographic variables. This project implements multiple classification algorithms and selects the best performing model.

## Dataset

The dataset contains 15,120 samples with 55 features:
- **10 Numerical Features**: Elevation, Aspect, Slope, Horizontal/Vertical Distance to Hydrology, Horizontal Distance to Roadways, Hillshade (9am, Noon, 3pm), Horizontal Distance to Fire Points
- **4 Wilderness Area Features**: Binary indicators for 4 wilderness areas
- **40 Soil Type Features**: Binary indicators for 40 different soil types
- **Target Variable**: Cover_Type (7 classes: 1-7)

The dataset is perfectly balanced with 2,160 samples per class.

## Project Structure

```
forest_cover_prediction/
├── train.csv                          # Training dataset
├── explore_data.py                    # Data exploration and visualization
├── train_model.py                     # Model training script
├── predict.py                         # Prediction script
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
├── models/                            # Saved models (created after training)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── model_info.txt
└── plots/                             # Visualization outputs (created after exploration)
    ├── cover_type_distribution.png
    ├── correlation_matrix.png
    ├── feature_distributions.png
    └── elevation_by_cover_type.png
```

## Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Exploration

Explore the dataset and generate visualizations:

```bash
python explore_data.py
```

This will:
- Display dataset statistics
- Show feature distributions
- Generate correlation matrices
- Create visualizations saved in the `plots/` directory

### 2. Model Training

Train multiple machine learning models and select the best one:

```bash
python train_model.py
```

This script will:
- Load and preprocess the data
- Train 4 different models:
  - Random Forest
  - Gradient Boosting
  - XGBoost
  - LightGBM
- Evaluate each model using cross-validation
- Select the best performing model
- Save the best model, scaler, and feature names to the `models/` directory

### 3. Making Predictions

Predict forest cover types for new data:

```bash
python predict.py input_file.csv -o predictions.csv
```

Options:
- `input_file.csv`: Path to input CSV file with features
- `-o, --output`: Output file path (default: predictions.csv)
- `-m, --model_dir`: Model directory path (default: models)

**Input file format**: The input CSV should contain all feature columns (excluding 'Id' and 'Cover_Type'). The script will automatically handle the feature selection and ordering.

## Models Implemented

1. **Random Forest**: Ensemble of decision trees with bagging
2. **Gradient Boosting**: Sequential ensemble of weak learners
3. **XGBoost**: Optimized gradient boosting framework
4. **LightGBM**: Fast gradient boosting framework

All models are evaluated using:
- Training accuracy
- Test accuracy
- 5-fold stratified cross-validation

## Expected Performance

The models typically achieve:
- **Cross-validation accuracy**: 85-95%
- **Test accuracy**: 85-95%

The best model is automatically selected based on cross-validation performance.

## Features

- **Comprehensive EDA**: Statistical analysis and visualizations
- **Multiple Models**: Comparison of 4 different algorithms
- **Model Selection**: Automatic selection of best performing model
- **Easy Prediction**: Simple command-line interface for predictions
- **Model Persistence**: Save and load trained models

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- xgboost
- lightgbm
- joblib

## Notes

- The dataset is already balanced, so no class balancing techniques are needed
- Tree-based models (Random Forest, XGBoost, LightGBM) don't strictly require feature scaling, but scaling is applied for consistency
- The models are trained on the full feature set (55 features)
- Feature engineering can potentially improve performance further

## License

This project is for educational purposes.

## Author

Forest Cover Type Prediction Project

