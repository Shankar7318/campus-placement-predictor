"""
feature_analysis.py
Feature analysis and visualization module
Analyzes feature importance, correlations, and provides insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
from sklearn.inspection import permutation_importance

class FeatureAnalyzer:
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.importance_df = None
        
    def load_model_and_features(self, model_path='../models/best_model.pkl', 
                                  metadata_path='../models/model_metadata.json'):
        """
        Load trained model and feature names
        """
        print("="*60)
        print("📂 LOADING MODEL AND FEATURES")
        print("="*60)
        
        # Load model
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            print(f"✅ Model loaded from: {model_path}")
        else:
            print(f"❌ Model not found at: {model_path}")
            return False
        
        # Load feature names
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            self.feature_names = metadata.get('features', [])
            print(f"✅ Feature names loaded from metadata")
        else:
            print(f"⚠️ Metadata not found, using default feature names")
            self.feature_names = [
                'ssc_p', 'hsc_p', 'degree_p', 'etest_p', 
                'gender_encoded', 'workex_encoded', 'specialisation_encoded',
                'academic_avg', 'academic_weighted_avg', 'academic_std',
                'academic_range', 'total_improvement', 'combined_score', 'degree_etest'
            ]
        
        print(f"\n📋 Features ({len(self.feature_names)}):")
        for i, feature in enumerate(self.feature_names[:5]):
            print(f"   • {feature}")
        if len(self.feature_names) > 5:
            print(f"   • ... and {len(self.feature_names)-5} more")
        
        return True
    
    def analyze_feature_importance(self, X=None, y=None):
        """
        Analyze feature importance based on model type
        """
        print("\n" + "="*60)
        print("🔑 FEATURE IMPORTANCE ANALYSIS")
        print("="*60)
        
        if self.model is None:
            print("❌ Model not loaded. Please load model first.")
            return None
        
        # Method 1: For tree-based models
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            importance_type = "Feature Importance (Tree-based)"
            
        # Method 2: For linear models
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_[0])
            importance_type = "Coefficient Magnitude (Linear Model)"
            
        # Method 3: Use permutation importance
        else:
            print("📊 Using Permutation Importance...")
            if X is not None and y is not None:
                perm_importance = permutation_importance(
                    self.model, X, y, n_repeats=10, random_state=42, n_jobs=-1
                )
                importances = perm_importance.importances_mean
                importance_type = "Permutation Importance"
            else:
                print("❌ Cannot compute permutation importance without data")
                return None
        
        # Create importance dataframe
        self.importance_df = pd.DataFrame({
            'Feature': self.feature_names[:len(importances)],
            'Importance': importances,
            'Importance_Type': importance_type
        }).sort_values('Importance', ascending=False)
        
        print(f"\n📊 {importance_type} Rankings:")
        print(self.importance_df.to_string(index=False))
        
        # Calculate statistics
        print(f"\n📈 Importance Statistics:")
        print(f"   • Mean importance: {importances.mean():.4f}")
        print(f"   • Std importance: {importances.std():.4f}")
        print(f"   • Max importance: {importances.max():.4f}")
        print(f"   • Min importance: {importances.min():.4f}")
        
        return self.importance_df
    
    def plot_feature_importance(self, top_n=15, save_path='../reports/figures/feature_importance.png'):
        """
        Plot feature importance
        """
        if self.importance_df is None:
            print("❌ No importance data available. Run analyze_feature_importance first.")
            return
        
        plt.figure(figsize=(12, 8))
        
        # Take top N features
        plot_df = self.importance_df.head(top_n).copy()
        
        # Create color gradient
        colors = plt.cm.viridis(np.linspace(0, 1, len(plot_df)))
        
        # Horizontal bar plot
        bars = plt.barh(plot_df['Feature'], plot_df['Importance'], 
                       color=colors, edgecolor='black', linewidth=1)
        
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.4f}', ha='left', va='center', fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Plot saved to: {save_path}")
    
    def plot_correlation_matrix(self, df, save_path='../reports/figures/correlation_matrix.png'):
        """
        Plot correlation matrix of features
        """
        print("\n" + "="*60)
        print("📊 CORRELATION MATRIX ANALYSIS")
        print("="*60)
        
        # Select numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numerical_cols].corr()
        
        plt.figure(figsize=(14, 12))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Plot heatmap
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True, 
                   linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find high correlations with target (if exists)
        if 'status_encoded' in df.columns:
            print(f"\n📈 Top correlations with placement status:")
            corr_with_target = corr_matrix['status_encoded'].drop('status_encoded').sort_values(ascending=False)
            for feature, corr in corr_with_target.head(5).items():
                strength = "Strong" if abs(corr) > 0.5 else "Moderate" if abs(corr) > 0.3 else "Weak"
                print(f"   • {feature}: {corr:.3f} ({strength})")
        
        print(f"✅ Plot saved to: {save_path}")
        return corr_matrix
    
    def plot_feature_distributions(self, df, features=None, save_path='../reports/figures/feature_distributions.png'):
        """
        Plot distributions of key features
        """
        if features is None:
            features = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'academic_avg', 'combined_score']
        
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes]
        
        for idx, feature in enumerate(features):
            if feature in df.columns:
                # Plot distribution by placement status if available
                if 'status_encoded' in df.columns:
                    placed_data = df[df['status_encoded'] == 1][feature]
                    not_placed_data = df[df['status_encoded'] == 0][feature]
                    
                    axes[idx].hist(placed_data, alpha=0.7, bins=20, label='Placed', color='#4CAF50', edgecolor='black')
                    axes[idx].hist(not_placed_data, alpha=0.7, bins=20, label='Not Placed', color='#f44336', edgecolor='black')
                    axes[idx].axvline(df[feature].mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {df[feature].mean():.1f}')
                else:
                    axes[idx].hist(df[feature], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
                    axes[idx].axvline(df[feature].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[feature].mean():.1f}')
                
                axes[idx].set_title(f'{feature} Distribution', fontweight='bold')
                axes[idx].set_xlabel('Value')
                axes[idx].set_ylabel('Frequency')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
            else:
                axes[idx].text(0.5, 0.5, f'Feature "{feature}" not found', 
                             ha='center', va='center', transform=axes[idx].transAxes)
                axes[idx].set_title(f'{feature} (Missing)', fontweight='bold')
        
        # Hide empty subplots
        for idx in range(n_features, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Plot saved to: {save_path}")
    
    def generate_insights_report(self, save_path='../reports/feature_insights.txt'):
        """
        Generate comprehensive insights report
        """
        print("\n" + "="*60)
        print("💡 GENERATING FEATURE INSIGHTS REPORT")
        print("="*60)
        
        if self.importance_df is None:
            print("❌ No importance data available. Run analyze_feature_importance first.")
            return
        
        report = []
        report.append("="*80)
        report.append("FEATURE ANALYSIS INSIGHTS REPORT")
        report.append("="*80)
        report.append("")
        
        # Top features
        report.append("🔑 TOP 5 MOST IMPORTANT FEATURES:")
        for idx, row in self.importance_df.head(5).iterrows():
            report.append(f"   {idx+1}. {row['Feature']}: {row['Importance']:.4f}")
        
        report.append("")
        
        # Bottom features
        report.append("📉 BOTTOM 5 LEAST IMPORTANT FEATURES:")
        for idx, row in self.importance_df.tail(5).iterrows():
            report.append(f"   {len(self.importance_df)-4+idx}. {row['Feature']}: {row['Importance']:.4f}")
        
        report.append("")
        
        # Feature importance distribution
        report.append("📊 IMPORTANCE STATISTICS:")
        report.append(f"   • Mean importance: {self.importance_df['Importance'].mean():.4f}")
        report.append(f"   • Median importance: {self.importance_df['Importance'].median():.4f}")
        report.append(f"   • Std deviation: {self.importance_df['Importance'].std():.4f}")
        report.append(f"   • Total importance sum: {self.importance_df['Importance'].sum():.4f}")
        
        report.append("")
        
        # Cumulative importance
        self.importance_df['Cumulative_Importance'] = self.importance_df['Importance'].cumsum()
        features_for_80 = len(self.importance_df[self.importance_df['Cumulative_Importance'] <= 0.8])
        report.append(f"🎯 FEATURES NEEDED FOR 80% IMPORTANCE: {features_for_80} features")
        
        report.append("")
        
        # Recommendations
        report.append("💡 RECOMMENDATIONS BASED ON FEATURE ANALYSIS:")
        
        top_features = self.importance_df.head(3)['Feature'].tolist()
        report.append(f"   • Focus on improving: {', '.join(top_features)}")
        
        if any('workex' in f for f in top_features):
            report.append("   • Work experience significantly impacts placement - encourage internships")
        
        if any('degree' in f for f in top_features):
            report.append("   • Academic performance in degree is crucial - provide academic support")
        
        if any('test' in f or 'etest' in f for f in top_features):
            report.append("   • Employability test scores matter - offer test preparation")
        
        report.append("")
        report.append("="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        # Save report
        with open(save_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"\n✅ Report saved to: {save_path}")
        
        # Print report to console
        print('\n'.join(report))
        
        return report
    
    def run_complete_analysis(self, df, X=None, y=None):
        """
        Run complete feature analysis pipeline
        """
        print("\n" + "🚀"*30)
        print("🚀 STARTING COMPLETE FEATURE ANALYSIS")
        print("🚀"*30)
        
        # Load model
        if not self.load_model_and_features():
            print("❌ Failed to load model. Exiting analysis.")
            return
        
        # Analyze feature importance
        self.analyze_feature_importance(X, y)
        
        # Plot feature importance
        self.plot_feature_importance()
        
        # Plot correlation matrix
        self.plot_correlation_matrix(df)
        
        # Plot feature distributions
        self.plot_feature_distributions(df)
        
        # Generate insights report
        self.generate_insights_report()
        
        print("\n" + "✅"*30)
        print("✅ FEATURE ANALYSIS COMPLETED SUCCESSFULLY!")
        print("✅"*30)
        
        return self.importance_df


if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv('../dataset/placement_processed.csv')
    
    # Initialize analyzer
    analyzer = FeatureAnalyzer()
    
    # Run complete analysis
    importance_df = analyzer.run_complete_analysis(df)