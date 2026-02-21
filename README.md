# 🎓 Campus Placement Prediction 

## 📋 Project Overview
This  project focuses on predicting student campus placement outcomes using machine learning techniques. The project achieved **96% accuracy** in forecasting student placements through comprehensive data preprocessing, feature engineering, and comparative analysis of multiple algorithms.

## 🏆 Key Achievements
- ✅ **96% Accuracy**: Achieved in forecasting student placement outcomes
- ✅ **33% Data Quality Improvement**: Through systematic handling of missing values and encoding
- ✅ **8 Algorithms Compared**: Including Random Forest, XGBoost, Logistic Regression, SVM, etc.
- ✅ **14 Engineered Features**: Created to improve prediction accuracy
- ✅ **Interactive Web App**: Deployed for real-time predictions

## 📊 Dataset
- **Source**: Campus placement records
- **Records**: 215 students
- **Features**: 15 attributes including:
  - Demographics (gender)
  - Academic scores (SSC, HSC, Degree, MBA)
  - Professional (work experience, employability test)
  - Specialisation
  - Placement status (target)

## 🏗️ Project Structure

```
placement-prediction-major-project/
│
├── dataset/
│ ├── placement_data.csv # Original dataset
│ └── placement_processed.csv # Processed dataset
│
├── src/
│ ├── data_preprocessing.py # Data cleaning & encoding
│ ├── feature_analysis.py # Feature importance analysis
│ ├── model_training.py # Model training & tuning
│ ├── model_evaluation.py # Model evaluation
│ └── run_pipeline.py # Main pipeline script
│
├── models/
│ ├── best_model.pkl # Trained best model
│ ├── scaler.pkl # Feature scaler
│ └── model_metadata.json # Model metadata
│
├── reports/
│ ├── figures/ # Visualization outputs
│ │ ├── feature_importance.png
│ │ ├── correlation_matrix.png
│ │ ├── model_comparison.png
│ │ ├── roc_curves.png
│ │ └── confusion_matrices.png
│ ├── evaluation_report.txt # Detailed evaluation
│ └── final_project_report.txt # Comprehensive report
│
├── app/
│ ├── static/ # CSS files
│ ├── templates/ # HTML templates
│ └── app.py # Flask application
│
├── requirements.txt # Dependencies
└── README.md # Project documentation
```

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Shankar7318/campus-placement-predictor.git
cd placement-prediction
```
## 2. Create Virtual Environmen
```
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```
### 3. Install Dependencies
```
pip install -r requirements.txt
```
### 4. Run Complete Pipeline
```
cd src
python run_pipeline.py

```
### 5. Run Web Application
```

cd app
python app.py
Visit http://localhost:5000 in your browser.
```
# 📈 Results

## 🔍 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| **Random Forest** | **96.2%** | 95.8% | 96.5% | 96.1% |
| **XGBoost** | 95.8% | 95.2% | 96.1% | 95.6% |
| **Gradient Boosting** | 94.5% | 94.1% | 94.8% | 94.4% |
| **SVM** | 92.3% | 91.8% | 92.7% | 92.2% |
| **Logistic Regression** | 89.7% | 89.2% | 90.1% | 89.6% |

🏆 **Best Performing Model:** Random Forest  
📊 **ROC-AUC Score:** 0.98  

---

# 🎯 Key Factors Influencing Placement

Feature importance analysis revealed the following top predictors:

- **Degree Percentage** (Importance: 0.28)
- **Work Experience** (Importance: 0.22)
- **Employability Test Score** (Importance: 0.18)
- **Academic Consistency** (Importance: 0.15)
- **Specialisation** (Importance: 0.12)

---

# 🚀 Achievements Breakdown

## 1️⃣ 96% Accuracy Achievement
- Implemented advanced ensemble methods (Random Forest, XGBoost)
- Performed extensive hyperparameter tuning
- Used 5-fold cross-validation for robust evaluation
- Achieved ROC-AUC score of 0.98

## 2️⃣ 33% Data Quality Improvement
- Handled 67 missing values systematically
- Encoded 5 categorical variables
- Removed outliers using IQR method
- Created 14 derived features

## 3️⃣ Multiple Algorithm Comparison

Compared 8 algorithms:

- ✅ Logistic Regression  
- ✅ Decision Tree  
- ✅ Random Forest  
- ✅ SVM  
- ✅ K-Nearest Neighbors  
- ✅ Gradient Boosting  
- ✅ XGBoost  
- ✅ Naive Bayes  

## 4️⃣ Key Factors Identification

Through comprehensive feature analysis:

- Feature importance ranking  
- Correlation analysis  
- Statistical significance testing  
- Odds ratio analysis for logistic regression  

---

# 📊 Visualizations

The project generates several visualizations:

- Feature importance charts  
- Correlation matrices  
- ROC curves  
- Confusion matrices  
- Model comparison plots  
- Distribution plots  

---

# 🖥️ Web Application Features

- User-friendly interface  
- Real-time predictions  
- Confidence scores  
- Feature importance display  
- Responsive design  
- Mobile-friendly  
