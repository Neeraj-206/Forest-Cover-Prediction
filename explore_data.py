"""
Data Exploration and Analysis Script for Forest Cover Type Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data(file_path='train.csv'):
    """Load the training data"""
    df = pd.read_csv(file_path)
    return df

def explore_data(df):
    """Perform exploratory data analysis"""
    print("=" * 80)
    print("FOREST COVER TYPE PREDICTION - DATA EXPLORATION")
    print("=" * 80)
    
    # Basic information
    print("\n1. DATASET OVERVIEW")
    print("-" * 80)
    print(f"Shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Check for missing values
    print("\n2. MISSING VALUES")
    print("-" * 80)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("✓ No missing values found!")
    else:
        print(missing[missing > 0])
    
    # Target variable distribution
    print("\n3. TARGET VARIABLE DISTRIBUTION")
    print("-" * 80)
    print(df['Cover_Type'].value_counts().sort_index())
    print(f"\nNumber of classes: {df['Cover_Type'].nunique()}")
    
    # Feature types
    print("\n4. FEATURE TYPES")
    print("-" * 80)
    numerical_features = ['Elevation', 'Aspect', 'Slope', 
                         'Horizontal_Distance_To_Hydrology', 
                         'Vertical_Distance_To_Hydrology',
                         'Horizontal_Distance_To_Roadways',
                         'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm',
                         'Horizontal_Distance_To_Fire_Points']
    
    wilderness_features = [col for col in df.columns if 'Wilderness_Area' in col]
    soil_features = [col for col in df.columns if 'Soil_Type' in col]
    
    print(f"Numerical features: {len(numerical_features)}")
    print(f"Wilderness Area features: {len(wilderness_features)}")
    print(f"Soil Type features: {len(soil_features)}")
    
    # Statistical summary
    print("\n5. STATISTICAL SUMMARY (Numerical Features)")
    print("-" * 80)
    print(df[numerical_features].describe())
    
    # Check for class imbalance
    print("\n6. CLASS BALANCE")
    print("-" * 80)
    class_counts = df['Cover_Type'].value_counts().sort_index()
    print("Class distribution:")
    for class_type, count in class_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  Class {class_type}: {count} samples ({percentage:.2f}%)")
    
    if class_counts.nunique() == 1:
        print("✓ Classes are perfectly balanced!")
    else:
        print("⚠ Classes are imbalanced")
    
    return {
        'numerical_features': numerical_features,
        'wilderness_features': wilderness_features,
        'soil_features': soil_features
    }

def visualize_data(df, feature_groups):
    """Create visualizations"""
    print("\n7. GENERATING VISUALIZATIONS")
    print("-" * 80)
    
    # Create output directory
    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)
    
    # 1. Target distribution
    plt.figure(figsize=(10, 6))
    df['Cover_Type'].value_counts().sort_index().plot(kind='bar', color='steelblue')
    plt.title('Distribution of Forest Cover Types', fontsize=14, fontweight='bold')
    plt.xlabel('Cover Type', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'cover_type_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'cover_type_distribution.png'}")
    plt.close()
    
    # 2. Correlation matrix for numerical features
    plt.figure(figsize=(12, 10))
    corr_matrix = df[feature_groups['numerical_features']].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'correlation_matrix.png'}")
    plt.close()
    
    # 3. Distribution of key numerical features
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    key_features = ['Elevation', 'Aspect', 'Slope', 
                   'Horizontal_Distance_To_Hydrology',
                   'Horizontal_Distance_To_Roadways',
                   'Horizontal_Distance_To_Fire_Points']
    
    for idx, feature in enumerate(key_features):
        df[feature].hist(bins=50, ax=axes[idx], color='steelblue', alpha=0.7)
        axes[idx].set_title(f'Distribution of {feature}', fontweight='bold')
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'feature_distributions.png'}")
    plt.close()
    
    # 4. Elevation vs Cover Type
    plt.figure(figsize=(12, 6))
    df.boxplot(column='Elevation', by='Cover_Type', ax=plt.gca())
    plt.title('Elevation Distribution by Cover Type', fontsize=14, fontweight='bold')
    plt.suptitle('')  # Remove default title
    plt.xlabel('Cover Type', fontsize=12)
    plt.ylabel('Elevation', fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'elevation_by_cover_type.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'elevation_by_cover_type.png'}")
    plt.close()
    
    print(f"\n✓ All visualizations saved to '{output_dir}' directory")

if __name__ == "__main__":
    # Load data
    df = load_data('train.csv')
    
    # Explore data
    feature_groups = explore_data(df)
    
    # Create visualizations
    visualize_data(df, feature_groups)
    
    print("\n" + "=" * 80)
    print("DATA EXPLORATION COMPLETE!")
    print("=" * 80)

