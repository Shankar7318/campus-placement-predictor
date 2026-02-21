"""
model_evaluation.py
Model evaluation module for campus placement prediction
Evaluates model performance, generates reports, and makes predictions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           confusion_matrix, classification_report, roc_curve, auc,
                           roc_auc_score)
import joblib
import json
import os
from datetime import datetime

class ModelEvaluator:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_names = None
        
    def load_models(self, model_path='../models/best_model.pkl', 
                    scaler_path='../models/scaler.pkl',
                    metadata_path='../models/model_metadata.json'):
        """
        Load trained model, scaler, and metadata
        """
        print("="*60)
        print("📂 LOADING TRAINED MODELS")
        print("="*60)
        
        # Load model
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"✅ Model loaded from: {model_path}")
        else:
            print(f"❌ Model not found at: {model_path}")
            return False
        
        # Load scaler
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"✅ Scaler loaded from: {scaler_path}")
        else:
            print(f"⚠️ Scaler not found at: {scaler_path}")
        
        # Load metadata
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            print(f"✅ Metadata loaded from: {metadata_path}")
            
            self.feature_names = self.metadata.get('features', [])
            print(f"\n📋 Model Information:")
            print(f"   • Best Model: {self.metadata.get('best_model', 'Unknown')}")
            print(f"   • Accuracy: {self.metadata.get('accuracy', 0):.2f}%")
            print(f"   • Features: {len(self.feature_names)}")
        
        return True
    
    def evaluate_on_test_data(self, X_test, y_test):
        """
        Evaluate model performance on test data
        """
        print("\n" + "="*60)
        print("📊 MODEL EVALUATION ON TEST DATA")
        print("="*60)
        
        if self.model is None:
            print("❌ Model not loaded. Please load model first.")
            return None
        
        # Scale features if scaler is available
        if self.scaler is not None:
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        y_proba = self.model.predict_proba(X_test_scaled)[:, 1] if hasattr(self.model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        if y_proba is not None:
            roc_auc = roc_auc_score(y_test, y_proba)
        else:
            roc_auc = None
        
        print(f"\n📈 Performance Metrics:")
        print(f"   • Accuracy: {accuracy*100:.2f}%")
        print(f"   • Precision: {precision*100:.2f}%")
        print(f"   • Recall: {recall*100:.2f}%")
        print(f"   • F1-Score: {f1*100:.2f}%")
        if roc_auc:
            print(f"   • ROC-AUC: {roc_auc*100:.2f}%")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\n📊 Confusion Matrix:")
        print(f"   • True Positives: {tp}")
        print(f"   • True Negatives: {tn}")
        print(f"   • False Positives: {fp}")
        print(f"   • False Negatives: {fn}")
        
        # Derived metrics
        sensitivity = tp / (tp + fn) * 100
        specificity = tn / (tn + fp) * 100
        ppv = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) * 100 if (tn + fn) > 0 else 0
        
        print(f"\n📈 Derived Metrics:")
        print(f"   • Sensitivity (Recall): {sensitivity:.2f}%")
        print(f"   • Specificity: {specificity:.2f}%")
        print(f"   • Positive Predictive Value: {ppv:.2f}%")
        print(f"   • Negative Predictive Value: {npv:.2f}%")
        
        # Classification Report
        print(f"\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Not Placed', 'Placed']))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_proba
        }
    
    def predict_single(self, input_data):
        """
        Make prediction for a single student
        """
        print("\n" + "="*60)
        print("🎯 MAKING SINGLE PREDICTION")
        print("="*60)
        
        if self.model is None:
            print("❌ Model not loaded. Please load model first.")
            return None
        
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        if self.feature_names:
            missing_features = set(self.feature_names) - set(input_df.columns)
            if missing_features:
                print(f"⚠️ Missing features: {missing_features}")
                # Add missing features with default values
                for feature in missing_features:
                    input_df[feature] = 0
        
        # Select only required features
        if self.feature_names:
            input_df = input_df[self.feature_names]
        
        # Scale features
        if self.scaler is not None:
            input_scaled = self.scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(input_scaled)[0]
            confidence = probabilities[1] if prediction == 1 else probabilities[0]
        else:
            probabilities = None
            confidence = None
        
        result = 'Placed' if prediction == 1 else 'Not Placed'
        
        print(f"\n✅ Prediction Result:")
        print(f"   • Status: {result}")
        if confidence:
            print(f"   • Confidence: {confidence*100:.2f}%")
        if probabilities is not None:
            print(f"   • Probability (Placed): {probabilities[1]*100:.2f}%")
            print(f"   • Probability (Not Placed): {probabilities[0]*100:.2f}%")
        
        return {
            'prediction': result,
            'prediction_code': int(prediction),
            'confidence': float(confidence) if confidence else None,
            'probabilities': probabilities.tolist() if probabilities is not None else None
        }
    
    def batch_predict(self, X):
        """
        Make predictions for multiple students
        """
        print("\n" + "="*60)
        print("📦 MAKING BATCH PREDICTIONS")
        print("="*60)
        
        if self.model is None:
            print("❌ Model not loaded. Please load model first.")
            return None
        
        # Scale features
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_scaled)
        else:
            probabilities = None
        
        results = pd.DataFrame({
            'Prediction_Code': predictions,
            'Prediction': ['Placed' if p == 1 else 'Not Placed' for p in predictions]
        })
        
        if probabilities is not None:
            results['Probability_Placed'] = probabilities[:, 1]
            results['Probability_Not_Placed'] = probabilities[:, 0]
            results['Confidence'] = np.max(probabilities, axis=1)
        
        print(f"\n✅ Generated predictions for {len(predictions)} students")
        print(f"\n📊 Prediction Distribution:")
        print(results['Prediction'].value_counts())
        
        return results
    
    def plot_evaluation_results(self, y_test, y_pred, y_proba=None, 
                                save_path='../reports/figures/evaluation_results.png'):
        """
        Plot comprehensive evaluation results
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                   xticklabels=['Not Placed', 'Placed'],
                   yticklabels=['Not Placed', 'Placed'])
        axes[0, 0].set_title('Confusion Matrix', fontweight='bold', fontsize=14)
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC Curve
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            
            axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                           label=f'ROC curve (AUC = {roc_auc:.3f})')
            axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[0, 1].set_xlim([0.0, 1.0])
            axes[0, 1].set_ylim([0.0, 1.05])
            axes[0, 1].set_xlabel('False Positive Rate')
            axes[0, 1].set_ylabel('True Positive Rate')
            axes[0, 1].set_title('ROC Curve', fontweight='bold', fontsize=14)
            axes[0, 1].legend(loc='lower right')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Prediction Distribution
        results_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
        results_df['Correct'] = results_df['Actual'] == results_df['Predicted']
        
        correct_counts = results_df['Correct'].value_counts()
        axes[1, 0].pie(correct_counts.values, labels=['Correct', 'Incorrect'] if False in correct_counts.index else ['Correct'],
                      autopct='%1.1f%%', colors=['#4CAF50', '#f44336'], explode=(0.05, 0.05) if len(correct_counts) > 1 else (0.05,))
        axes[1, 0].set_title('Prediction Accuracy Distribution', fontweight='bold', fontsize=14)
        
        # 4. Metrics Bar Chart
        if y_proba is not None:
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)
            
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
            values = [accuracy, precision, recall, f1, roc_auc]
            
            bars = axes[1, 1].bar(metrics, [v*100 for v in values], 
                                  color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#E91E63'],
                                  edgecolor='black', linewidth=1)
            axes[1, 1].set_ylim([0, 105])
            axes[1, 1].set_ylabel('Percentage (%)')
            axes[1, 1].set_title('Performance Metrics', fontweight='bold', fontsize=14)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            
            axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Evaluation plot saved to: {save_path}")
    
    def generate_evaluation_report(self, results, save_path='../reports/evaluation_report.txt'):
        """
        Generate comprehensive evaluation report
        """
        print("\n" + "="*60)
        print("📝 GENERATING EVALUATION REPORT")
        print("="*60)
        
        report = []
        report.append("="*80)
        report.append("MODEL EVALUATION REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("="*80)
        report.append("")
        
        # Model Information
        report.append("📊 MODEL INFORMATION:")
        report.append(f"   • Model Type: {type(self.model).__name__}")
        if self.metadata:
            report.append(f"   • Best Model: {self.metadata.get('best_model', 'Unknown')}")
            report.append(f"   • Training Accuracy: {self.metadata.get('accuracy', 0):.2f}%")
        report.append("")
        
        # Performance Metrics
        report.append("📈 PERFORMANCE METRICS:")
        report.append(f"   • Accuracy: {results['accuracy']*100:.2f}%")
        report.append(f"   • Precision: {results['precision']*100:.2f}%")
        report.append(f"   • Recall: {results['recall']*100:.2f}%")
        report.append(f"   • F1-Score: {results['f1_score']*100:.2f}%")
        if results['roc_auc']:
            report.append(f"   • ROC-AUC: {results['roc_auc']*100:.2f}%")
        report.append("")
        
        # Confusion Matrix
        cm = results['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        
        report.append("📊 CONFUSION MATRIX:")
        report.append("               Predicted")
        report.append("              Not Placed  Placed")
        report.append(f"Actual Not Placed    {tn:4d}       {fp:4d}")
        report.append(f"       Placed        {fn:4d}       {tp:4d}")
        report.append("")
        
        # Derived Metrics
        sensitivity = tp / (tp + fn) * 100
        specificity = tn / (tn + fp) * 100
        ppv = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) * 100 if (tn + fn) > 0 else 0
        
        report.append("📈 DERIVED METRICS:")
        report.append(f"   • Sensitivity (True Positive Rate): {sensitivity:.2f}%")
        report.append(f"   • Specificity (True Negative Rate): {specificity:.2f}%")
        report.append(f"   • Positive Predictive Value: {ppv:.2f}%")
        report.append(f"   • Negative Predictive Value: {npv:.2f}%")
        report.append(f"   • False Positive Rate: {100-specificity:.2f}%")
        report.append(f"   • False Negative Rate: {100-sensitivity:.2f}%")
        report.append("")
        
        # Classification Report
        report.append("📋 CLASSIFICATION REPORT:")
        report.append(classification_report(y_test, results['predictions'], 
                                           target_names=['Not Placed', 'Placed']))
        report.append("")
        
        # Summary
        report.append("="*80)
        report.append("SUMMARY")
        report.append("="*80)
        
        total_correct = tp + tn
        total_wrong = fp + fn
        total = total_correct + total_wrong
        
        report.append(f"   • Total Predictions: {total}")
        report.append(f"   • Correct Predictions: {total_correct} ({total_correct/total*100:.2f}%)")
        report.append(f"   • Wrong Predictions: {total_wrong} ({total_wrong/total*100:.2f}%)")
        
        if results['accuracy']*100 >= 96:
            report.append(f"\n✅ TARGET ACHIEVED: {results['accuracy']*100:.2f}% accuracy!")
        else:
            remaining = 96 - results['accuracy']*100
            report.append(f"\n⚠️ Current: {results['accuracy']*100:.2f}% (Need {remaining:.2f}% more to reach 96%)")
        
        report.append("")
        report.append("="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        # Save report
        with open(save_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"\n✅ Evaluation report saved to: {save_path}")
        
        # Print report to console
        print('\n'.join(report))
        
        return report
    
    def run_evaluation_pipeline(self, X_test, y_test):
        """
        Run complete evaluation pipeline
        """
        print("\n" + "🚀"*30)
        print("🚀 STARTING COMPLETE EVALUATION PIPELINE")
        print("🚀"*30)
        
        # Evaluate on test data
        results = self.evaluate_on_test_data(X_test, y_test)
        
        if results is None:
            return
        
        # Plot evaluation results
        self.plot_evaluation_results(y_test, results['predictions'], results['probabilities'])
        
        # Generate evaluation report
        self.generate_evaluation_report(results)
        
        print("\n" + "✅"*30)
        print("✅ EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
        print("✅"*30)
        
        return results

# Example usage
if __name__ == "__main__":
    # Load test data
    df = pd.read_csv('../dataset/placement_processed.csv')
    X = df.drop('status_encoded', axis=1)
    y = df['status_encoded']
    
    # Split data (in practice, you'd use the same test set as during training)
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load models
    if evaluator.load_models():
        # Run evaluation pipeline
        results = evaluator.run_evaluation_pipeline(X_test, y_test)
        
        # Example single prediction
        sample_input = X_test.iloc[0].to_dict()
        evaluator.predict_single(sample_input)
        
        # Example batch prediction
        batch_results = evaluator.batch_predict(X_test.head(10))
        print(batch_results)