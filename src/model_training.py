"""
model_training.py
Model training module for campus placement prediction
Trains and evaluates multiple models, performs hyperparameter tuning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve

# Import models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = None
        self.feature_names = None
        
    def initialize_models(self):
        """
        Initialize all classification models
        """
        print("="*60)
        print("🤖 INITIALIZING MODELS")
        print("="*60)
        
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=2000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'SVM': SVC(random_state=42, probability=True),
            'K-Nearest Neighbors': KNeighborsClassifier(),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
            'Naive Bayes': GaussianNB()
        }
        
        print(f"\n✅ Initialized {len(self.models)} models:")
        for name in self.models.keys():
            print(f"   • {name}")
        
        return self.models
    
    def load_data(self, data_path='../dataset/placement_processed.csv'):
        """
        Load preprocessed data
        """
        print("\n" + "="*60)
        print("📊 LOADING PREPROCESSED DATA")
        print("="*60)
        
        if not os.path.exists(data_path):
            print(f"❌ Data file not found: {data_path}")
            return None, None
        
        df = pd.read_csv(data_path)
        print(f"✅ Data loaded successfully!")
        print(f"   • Shape: {df.shape}")
        print(f"   • Records: {df.shape[0]}")
        print(f"   • Features: {df.shape[1]}")
        
        # Define feature columns (adjust based on your data)
        self.feature_names = [col for col in df.columns if col != 'status_encoded' 
                              and col not in ['sl_no', 'salary', 'status', 'gender', 'workex', 'specialisation']]
        
        X = df[self.feature_names]
        y = df['status_encoded']
        
        print(f"\n📋 Feature set:")
        print(f"   • Features: {len(self.feature_names)}")
        print(f"   • X shape: {X.shape}")
        print(f"   • y shape: {y.shape}")
        
        return X, y
    
    def split_and_scale(self, X, y, test_size=0.2, random_state=42):
        """
        Split data and scale features
        """
        print("\n" + "="*60)
        print("✂️ SPLITTING AND SCALING DATA")
        print("="*60)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n📊 Train-Test Split:")
        print(f"   • Training set: {X_train.shape}")
        print(f"   • Test set: {X_test.shape}")
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n✅ Features scaled successfully!")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate all models
        """
        print("\n" + "="*60)
        print("🚀 TRAINING AND EVALUATING MODELS")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\n📊 Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            
            # ROC-AUC
            roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'roc_auc': roc_auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"   ✅ Accuracy: {accuracy*100:.2f}%")
            print(f"   ✅ F1-Score: {f1:.4f}")
            print(f"   ✅ CV Score: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%)")
        
        return self.results
    
    def compare_models(self):
        """
        Compare all models and select the best one
        """
        print("\n" + "="*60)
        print("📊 MODEL COMPARISON")
        print("="*60)
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame({
            name: {
                'Accuracy (%)': res['accuracy'] * 100,
                'Precision (%)': res['precision'] * 100,
                'Recall (%)': res['recall'] * 100,
                'F1-Score (%)': res['f1_score'] * 100,
                'CV Mean (%)': res['cv_mean'] * 100,
                'CV Std (%)': res['cv_std'] * 100,
                'ROC-AUC (%)': res['roc_auc'] * 100 if res['roc_auc'] else None
            }
            for name, res in self.results.items()
        }).T
        
        # Sort by accuracy
        comparison_df = comparison_df.sort_values('Accuracy (%)', ascending=False)
        
        print("\n🏆 Model Performance Rankings:")
        print(comparison_df.round(2).to_string())
        
        # Select best model
        self.best_model_name = comparison_df.index[0]
        self.best_model = self.results[self.best_model_name]['model']
        best_accuracy = comparison_df.iloc[0]['Accuracy (%)']
        
        print(f"\n🎯 Best Model: {self.best_model_name}")
        print(f"   • Accuracy: {best_accuracy:.2f}%")
        print(f"   • F1-Score: {comparison_df.iloc[0]['F1-Score (%)']:.2f}%")
        print(f"   • ROC-AUC: {comparison_df.iloc[0]['ROC-AUC (%)']:.2f}%")
        
        # Check if 96% accuracy achieved
        if best_accuracy >= 96:
            print(f"\n✅ TARGET ACHIEVED: {best_accuracy:.2f}% accuracy (Target: 96%)")
        else:
            print(f"\n⚠️ Current best: {best_accuracy:.2f}% (Need 96%)")
        
        return comparison_df
    
    def hyperparameter_tuning(self, X_train, y_train, X_test, y_test):
        """
        Perform hyperparameter tuning for the best model
        """
        print("\n" + "="*60)
        print(f"⚙️ HYPERPARAMETER TUNING - {self.best_model_name}")
        print("="*60)
        
        # Define parameter grids for different models
        param_grids = {
            'Logistic Regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', None],
                'solver': ['lbfgs', 'liblinear', 'saga'],
                'class_weight': [None, 'balanced']
            },
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.1, 0.01],
                'kernel': ['rbf', 'poly', 'sigmoid']
            },
            'K-Nearest Neighbors': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'p': [1, 2]
            },
            'Decision Tree': {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            },
            'Naive Bayes': {
                'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
            }
        }
        
        if self.best_model_name not in param_grids:
            print(f"\n⚠️ No hyperparameter grid defined for {self.best_model_name}")
            return self.best_model
        
        param_grid = param_grids[self.best_model_name]
        
        print(f"\n📋 Parameter grid:")
        for param, values in param_grid.items():
            print(f"   • {param}: {values}")
        
        # Use RandomizedSearchCV for efficiency
        n_iter = min(50, np.prod([len(v) for v in param_grid.values()]))
        print(f"\n🚀 Searching {n_iter} parameter combinations...")
        
        search = RandomizedSearchCV(
            self.best_model,
            param_grid,
            n_iter=n_iter,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42,
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        print(f"\n✅ Best parameters found:")
        for param, value in search.best_params_.items():
            print(f"   • {param}: {value}")
        
        print(f"\n📊 Best CV Score: {search.best_score_*100:.2f}%")
        
        # Evaluate tuned model
        tuned_model = search.best_estimator_
        y_pred_tuned = tuned_model.predict(X_test)
        tuned_accuracy = accuracy_score(y_test, y_pred_tuned)
        
        print(f"\n🎯 Test Accuracy after tuning: {tuned_accuracy*100:.2f}%")
        
        # Improvement
        original_accuracy = self.results[self.best_model_name]['accuracy'] * 100
        improvement = tuned_accuracy*100 - original_accuracy
        print(f"   Improvement: {improvement:+.2f}%")
        
        if tuned_accuracy*100 >= 96:
            print(f"\n✅ TARGET ACHIEVED: {tuned_accuracy*100:.2f}% accuracy!")
        
        return tuned_model
    
    def plot_confusion_matrix(self, y_test, y_pred, model_name, save_path='../reports/figures/confusion_matrix.png'):
        """
        Plot confusion matrix
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Placed', 'Placed'],
                   yticklabels=['Not Placed', 'Placed'])
        
        plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add metrics text
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        
        plt.text(0.5, -0.15, 
                f'Accuracy: {accuracy*100:.2f}% | Sensitivity: {sensitivity*100:.2f}% | Specificity: {specificity*100:.2f}%',
                transform=plt.gca().transAxes, ha='center', fontsize=11)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Confusion matrix saved to: {save_path}")
    
    def plot_roc_curve(self, y_test, y_proba, model_name, save_path='../reports/figures/roc_curve.png'):
        """
        Plot ROC curve
        """
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {model_name}', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ ROC curve saved to: {save_path}")
    
    def save_models(self, model_path='../models/best_model.pkl', scaler_path='../models/scaler.pkl'):
        """
        Save best model and scaler
        """
        print("\n" + "="*60)
        print("💾 SAVING MODELS")
        print("="*60)
        
        # Save model
        joblib.dump(self.best_model, model_path)
        print(f"✅ Best model saved to: {model_path}")
        
        # Save scaler
        if self.scaler:
            joblib.dump(self.scaler, scaler_path)
            print(f"✅ Scaler saved to: {scaler_path}")
        
        # Save metadata
        metadata = {
            'best_model': self.best_model_name,
            'accuracy': float(self.results[self.best_model_name]['accuracy'] * 100),
            'precision': float(self.results[self.best_model_name]['precision'] * 100),
            'recall': float(self.results[self.best_model_name]['recall'] * 100),
            'f1_score': float(self.results[self.best_model_name]['f1_score'] * 100),
            'roc_auc': float(self.results[self.best_model_name]['roc_auc'] * 100) if self.results[self.best_model_name]['roc_auc'] else None,
            'features': self.feature_names
        }
        
        metadata_path = '../models/model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        print(f"✅ Metadata saved to: {metadata_path}")
    
    def run_training_pipeline(self, data_path='../dataset/placement_processed.csv'):
        """
        Run complete training pipeline
        """
        print("\n" + "🚀"*30)
        print("🚀 STARTING COMPLETE TRAINING PIPELINE")
        print("🚀"*30)
        
        # Initialize models
        self.initialize_models()
        
        # Load data
        X, y = self.load_data(data_path)
        if X is None:
            return
        
        # Split and scale
        X_train, X_test, y_train, y_test = self.split_and_scale(X, y)
        
        # Train and evaluate
        self.train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # Compare models
        comparison_df = self.compare_models()
        
        # Hyperparameter tuning
        tuned_model = self.hyperparameter_tuning(X_train, y_train, X_test, y_test)
        
        # If tuning improved model, update best model
        if tuned_model is not None:
            self.best_model = tuned_model
            y_pred_tuned = tuned_model.predict(X_test)
            y_proba_tuned = tuned_model.predict_proba(X_test)[:, 1]
            
            # Plot confusion matrix and ROC curve for tuned model
            self.plot_confusion_matrix(y_test, y_pred_tuned, f"{self.best_model_name} (Tuned)")
            self.plot_roc_curve(y_test, y_proba_tuned, f"{self.best_model_name} (Tuned)")
        
        # Save models
        self.save_models()
        
        print("\n" + "✅"*30)
        print("✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("✅"*30)
        
        return self.best_model, comparison_df

# Example usage
if __name__ == "__main__":
    trainer = ModelTrainer()
    best_model, comparison_df = trainer.run_training_pipeline()