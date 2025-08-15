"""
Data Analysis Module for Credit Card Fraud Detection
Performs exploratory data analysis on the Kaggle dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_data(file_path='creditcard.csv'):
    """Load the credit card fraud detection dataset"""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def analyze_data_structure(df):
    """Analyze basic data structure and characteristics"""
    print("\n=== DATA STRUCTURE ANALYSIS ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\nData types:")
    print(df.dtypes)
    
    print("\nMissing values:")
    missing_values = df.isnull().sum()
    if missing_values.sum() == 0:
        print("No missing values found!")
    else:
        print(missing_values[missing_values > 0])
    
    return df

def analyze_class_distribution(df):
    """Analyze the distribution of fraud vs legitimate transactions"""
    print("\n=== CLASS DISTRIBUTION ANALYSIS ===")
    
    class_counts = df['Class'].value_counts()
    class_percentages = df['Class'].value_counts(normalize=True) * 100
    
    print("Class distribution:")
    print(f"Legitimate transactions (Class 0): {class_counts[0]:,} ({class_percentages[0]:.4f}%)")
    print(f"Fraudulent transactions (Class 1): {class_counts[1]:,} ({class_percentages[1]:.4f}%)")
    
    # Calculate imbalance ratio
    imbalance_ratio = class_counts[0] / class_counts[1]
    print(f"Imbalance ratio (legitimate:fraud): {imbalance_ratio:.2f}:1")
    
    return class_counts, class_percentages

def analyze_feature_distributions(df):
    """Analyze distributions of key features"""
    print("\n=== FEATURE DISTRIBUTION ANALYSIS ===")
    
    # Analyze Time feature
    print("\nTime feature statistics:")
    print(df['Time'].describe())
    
    # Analyze Amount feature
    print("\nAmount feature statistics:")
    print(df['Amount'].describe())
    
    # Check for outliers in Amount
    Q1 = df['Amount'].quantile(0.25)
    Q3 = df['Amount'].quantile(0.75)
    IQR = Q3 - Q1
    outlier_threshold = Q3 + 1.5 * IQR
    outliers_count = (df['Amount'] > outlier_threshold).sum()
    print(f"Amount outliers (>Q3 + 1.5*IQR): {outliers_count:,} ({outliers_count/len(df)*100:.2f}%)")
    
    return df

def create_visualizations(df, save_plots=True):
    """Create and save visualizations for data understanding"""
    print("\n=== CREATING VISUALIZATIONS ===")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create output directory
    if save_plots:
        output_dir = Path("plots")
        output_dir.mkdir(exist_ok=True)
    
    # 1. Class distribution pie chart
    plt.figure(figsize=(10, 6))
    class_counts = df['Class'].value_counts()
    plt.pie(class_counts.values, labels=['Legitimate', 'Fraudulent'], 
            autopct='%1.4f%%', startangle=90)
    plt.title('Transaction Class Distribution')
    plt.axis('equal')
    if save_plots:
        plt.savefig(output_dir / 'class_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Amount distribution by class
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.hist(df[df['Class'] == 0]['Amount'], bins=50, alpha=0.7, label='Legitimate', density=True)
    plt.hist(df[df['Class'] == 1]['Amount'], bins=50, alpha=0.7, label='Fraudulent', density=True)
    plt.xlabel('Amount')
    plt.ylabel('Density')
    plt.title('Amount Distribution by Class')
    plt.legend()
    plt.yscale('log')
    
    # 3. Time distribution
    plt.subplot(1, 2, 2)
    plt.hist(df['Time'], bins=100, alpha=0.7)
    plt.xlabel('Time')
    plt.ylabel('Frequency')
    plt.title('Time Distribution')
    
    plt.tight_layout()
    if save_plots:
        plt.savefig(output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Correlation heatmap (sample of features for readability)
    plt.figure(figsize=(12, 10))
    # Select a subset of V features and key features for correlation analysis
    correlation_features = ['Time', 'Amount', 'Class'] + [f'V{i}' for i in range(1, 11)]
    correlation_df = df[correlation_features]
    
    correlation_matrix = correlation_df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix (Sample)')
    plt.tight_layout()
    if save_plots:
        plt.savefig(output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations created successfully!")

def main():
    """Main function to run the complete data analysis"""
    print("Starting Credit Card Fraud Detection Data Analysis")
    print("=" * 60)
    
    # Load data
    df = load_data()
    
    # Analyze data structure
    df = analyze_data_structure(df)
    
    # Analyze class distribution
    class_counts, class_percentages = analyze_class_distribution(df)
    
    # Analyze feature distributions
    df = analyze_feature_distributions(df)
    
    # Create visualizations
    create_visualizations(df)
    
    print("\n" + "=" * 60)
    print("Data analysis completed successfully!")
    
    return df

if __name__ == "__main__":
    df = main()
