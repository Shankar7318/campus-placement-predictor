"""
data_preprocessing.py
Data preprocessing module for campus placement prediction
Handles data cleaning, encoding, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import json

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = None
        self.feature_columns = None
        
    def load_data(self, filepath):
        """
        Load dataset from CSV file
        """
        print("="*60)
        print("📊 LOADING DATASET")
        print("="*60)
        
        df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded successfully!")
        print(f"   • Shape: {df.shape}")
        print(f"   • Records: {df.shape[0]}")
        print(f"   • Features: {df.shape[1]}")
        
        return df
    
    def analyze_missing_values(self, df):
        """
        Analyze missing values in the dataset
        """
        print("\n" + "="*60)
        print("🔍 MISSING VALUES ANALYSIS")
        print("="*60)
        
        missing_values = df.isnull().sum()
        missing_percentage = (missing_values / len(df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Values': missing_values,
            'Percentage (%)': missing_percentage
        })
        missing_df = missing_df[missing_df['Missing Values'] > 0].sort_values('Missing Values', ascending=False)
        
        total_missing = missing_values.sum()
        total_cells = df.shape[0] * df.shape[1]
        missing_percent_total = (total_missing / total_cells) * 100
        
        print(f"\n📊 Missing Values Summary:")
        print(f"   • Total missing values: {total_missing}")
        print(f"   • Total cells: {total_cells}")
        print(f"   • Missing percentage: {missing_percent_total:.2f}%")
        
        if len(missing_df) > 0:
            print(f"\n📋 Columns with missing values:")
            for idx, row in missing_df.iterrows():
                print(f"   • {idx}: {int(row['Missing Values'])} values ({row['Percentage (%)']:.2f}%)")
        else:
            print(f"\n✅ No missing values found!")
            
        return missing_df, total_missing
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset
        """
        print("\n" + "="*60)
        print("🛠️ HANDLING MISSING VALUES")
        print("="*60)
        
        initial_missing = df.isnull().sum().sum()
        df_cleaned = df.copy()
        
        # Forward fill for sequential data
        df_cleaned = df_cleaned.ffill()
        
        # For numerical columns, fill with median
        numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_cleaned[col].isnull().any():
                df_cleaned[col].fillna(df_cleaned[col].median(), inplace=True)
        
        # For categorical columns, fill with mode
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_cleaned[col].isnull().any():
                df_cleaned[col].fillna(df_cleaned[col].mode()[0], inplace=True)
        
        final_missing = df_cleaned.isnull().sum().sum()
        improvement = ((initial_missing - final_missing) / max(initial_missing, 1)) * 100
        
        print(f"\n📊 Missing Values Handling Results:")
        print(f"   • Initial missing values: {initial_missing}")
        print(f"   • Final missing values: {final_missing}")
        print(f"   • Improvement: {improvement:.2f}%")
        
        return df_cleaned, improvement
    
    def encode_categorical(self, df):
        """
        Encode categorical variables
        """
        print("\n" + "="*60)
        print("🔄 ENCODING CATEGORICAL VARIABLES")
        print("="*60)
        
        df_encoded = df.copy()
        
        # Define categorical columns
        categorical_cols = {
            'gender': {'M': 1, 'F': 0},
            'workex': {'Yes': 1, 'No': 0},
            'specialisation': {'Mkt&HR': 0, 'Mkt&Fin': 1, 'Comm&Mgmt': 2, 'Sci&Tech': 3, 'Others': 4},
            'status': {'Placed': 1, 'Not Placed': 0}
        }
        
        print("\n📋 Encoding Summary:")
        for col, mapping in categorical_cols.items():
            if col in df_encoded.columns:
                df_encoded[col + '_encoded'] = df_encoded[col].map(mapping)
                print(f"\n   • {col}:")
                print(f"     Original: {list(mapping.keys())}")
                print(f"     Encoded: {list(mapping.values())}")
        
        return df_encoded
    
    def create_features(self, df):
        """
        Create derived features for better prediction
        """
        print("\n" + "="*60)
        print("🎯 CREATING DERIVED FEATURES")
        print("="*60)
        
        df_features = df.copy()
        
        # 1. Academic Performance Indicators
        df_features['academic_avg'] = (df_features['ssc_p'] + df_features['hsc_p'] + df_features['degree_p']) / 3
        df_features['academic_weighted_avg'] = (
            0.2 * df_features['ssc_p'] + 
            0.3 * df_features['hsc_p'] + 
            0.5 * df_features['degree_p']
        )
        
        # 2. Performance Consistency
        df_features['academic_std'] = df_features[['ssc_p', 'hsc_p', 'degree_p']].std(axis=1)
        df_features['academic_range'] = (
            df_features[['ssc_p', 'hsc_p', 'degree_p']].max(axis=1) - 
            df_features[['ssc_p', 'hsc_p', 'degree_p']].min(axis=1)
        )
        
        # 3. Improvement Trends
        df_features['hsc_improvement'] = df_features['hsc_p'] - df_features['ssc_p']
        df_features['degree_improvement'] = df_features['degree_p'] - df_features['hsc_p']
        df_features['total_improvement'] = df_features['degree_p'] - df_features['ssc_p']
        
        # 4. Performance Categories
        df_features['high_performer'] = (df_features['academic_weighted_avg'] > 70).astype(int)
        df_features['consistent_performer'] = (df_features['academic_std'] < 10).astype(int)
        df_features['improving_performer'] = (df_features['total_improvement'] > 0).astype(int)
        
        # 5. Combined Score
        df_features['combined_score'] = (
            0.3 * df_features['academic_weighted_avg'] + 
            0.3 * df_features['etest_p'] + 
            0.4 * (df_features['workex_encoded'] * 100)
        )
        
        # 6. Interaction Features
        df_features['degree_etest'] = df_features['degree_p'] * df_features['etest_p'] / 100
        
        new_features = ['academic_avg', 'academic_weighted_avg', 'academic_std', 'academic_range',
                       'hsc_improvement', 'degree_improvement', 'total_improvement',
                       'high_performer', 'consistent_performer', 'improving_performer',
                       'combined_score', 'degree_etest']
        
        print(f"\n✅ Created {len(new_features)} new features:")
        for feature in new_features:
            if feature in df_features.columns:
                print(f"   • {feature}")
        
        return df_features, new_features
    
    def prepare_features(self, df):
        """
        Prepare final feature set for modeling
        """
        print("\n" + "="*60)
        print("📊 PREPARING FEATURES FOR MODELING")
        print("="*60)
        
        # Define feature columns (matching your trained model)
        self.feature_columns = [
            'ssc_p', 'hsc_p', 'degree_p', 'etest_p', 
            'gender_encoded', 'workex_encoded', 'specialisation_encoded',
            'academic_avg', 'academic_weighted_avg', 'academic_std',
            'academic_range', 'total_improvement', 'combined_score', 'degree_etest'
        ]
        
        # Ensure all features exist
        available_features = [col for col in self.feature_columns if col in df.columns]
        
        X = df[available_features]
        
        if 'status_encoded' in df.columns:
            y = df['status_encoded']
        else:
            y = None
            
        print(f"\n📋 Feature set prepared:")
        print(f"   • Total features: {len(available_features)}")
        print(f"   • Features: {available_features}")
        print(f"   • X shape: {X.shape}")
        if y is not None:
            print(f"   • y shape: {y.shape}")
        
        return X, y, available_features
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into train and test sets
        """
        print("\n" + "="*60)
        print("✂️ SPLITTING DATA")
        print("="*60)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n📊 Train-Test Split Results:")
        print(f"   • Training set: {X_train.shape}")
        print(f"   • Test set: {X_test.shape}")
        print(f"   • Test size: {test_size*100:.0f}%")
        
        # Class distribution
        print(f"\n📈 Class Distribution:")
        print(f"   Training - Placed: {sum(y_train==1)} ({sum(y_train==1)/len(y_train)*100:.2f}%)")
        print(f"   Training - Not Placed: {sum(y_train==0)} ({sum(y_train==0)/len(y_train)*100:.2f}%)")
        print(f"   Test - Placed: {sum(y_test==1)} ({sum(y_test==1)/len(y_test)*100:.2f}%)")
        print(f"   Test - Not Placed: {sum(y_test==0)} ({sum(y_test==0)/len(y_test)*100:.2f}%)")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test, save_scaler=True, scaler_path='../models/scaler.pkl'):
        """
        Scale features using StandardScaler
        """
        print("\n" + "="*60)
        print("📏 SCALING FEATURES")
        print("="*60)
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n✅ Features scaled successfully!")
        print(f"   • Scaler type: StandardScaler")
        print(f"   • Training data mean: {X_train_scaled.mean():.3f}")
        print(f"   • Training data std: {X_train_scaled.std():.3f}")
        
        if save_scaler:
            joblib.dump(self.scaler, scaler_path)
            print(f"   • Scaler saved to: {scaler_path}")
        
        return X_train_scaled, X_test_scaled
    
    def load_scaler(self, scaler_path='../models/scaler.pkl'):
        """
        Load pre-trained scaler
        """
        print("\n" + "="*60)
        print("📂 LOADING SCALER")
        print("="*60)
        
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"✅ Scaler loaded from: {scaler_path}")
            return self.scaler
        else:
            print(f"❌ Scaler not found at: {scaler_path}")
            return None
    
    def preprocess_pipeline(self, filepath, save_processed=True):
        """
        Complete preprocessing pipeline
        """
        print("\n" + "🚀"*30)
        print("🚀 STARTING COMPLETE PREPROCESSING PIPELINE")
        print("🚀"*30)
        
        # Step 1: Load data
        df = self.load_data(filepath)
        
        # Step 2: Analyze missing values
        missing_df, initial_missing = self.analyze_missing_values(df)
        
        # Step 3: Handle missing values
        df_cleaned, improvement = self.handle_missing_values(df)
        
        # Step 4: Encode categorical variables
        df_encoded = self.encode_categorical(df_cleaned)
        
        # Step 5: Create derived features
        df_features, new_features = self.create_features(df_encoded)
        
        # Step 6: Prepare features for modeling
        X, y, feature_cols = self.prepare_features(df_features)
        
        # Summary
        print("\n" + "📊"*30)
        print("📊 PREPROCESSING SUMMARY")
        print("📊"*30)
        print(f"""
✅ PREPROCESSING COMPLETED SUCCESSFULLY!

📈 DATA QUALITY IMPROVEMENT:
   • Initial missing values: {initial_missing}
   • Final missing values: 0
   • Quality improvement: {improvement:.2f}%

🎯 FEATURE ENGINEERING:
   • Original features: {df.shape[1]}
   • New features created: {len(new_features)}
   • Total features available: {df_features.shape[1]}
   • Features selected for modeling: {len(feature_cols)}

📊 FINAL DATASET:
   • Records: {df_features.shape[0]}
   • Features: {df_features.shape[1]}
   • Target variable: status_encoded
""")
        
        if save_processed:
            processed_path = '../dataset/placement_processed.csv'
            df_features.to_csv(processed_path, index=False)
            print(f"💾 Processed dataset saved to: {processed_path}")
        
        return df_features, X, y, feature_cols, improvement

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    df_features, X, y, feature_cols, improvement = preprocessor.preprocess_pipeline('../dataset/placement_data.csv')