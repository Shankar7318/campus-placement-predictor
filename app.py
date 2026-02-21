"""
app.py
Flask web application for Campus Placement Prediction
Loads trained model and provides web interface for predictions
"""

from flask import Flask, request, render_template, jsonify, session
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'placement_prediction_secret_key_2024'

# Global variables for model and scaler
model = None
scaler = None
metadata = None
feature_names = None

def load_models():
    """Load trained model, scaler, and metadata"""
    global model, scaler, metadata, feature_names
    
    print("="*60)
    print("📂 LOADING TRAINED MODELS")
    print("="*60)
    
    # Get the current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define paths relative to current directory
    model_path = os.path.join(current_dir, 'models', 'best_model.pkl')
    scaler_path = os.path.join(current_dir, 'models', 'scaler.pkl')
    metadata_path = os.path.join(current_dir, 'models', 'model_metadata.json')
    
    print(f"📁 Current directory: {current_dir}")
    print(f"📁 Looking for model at: {model_path}")
    
    # Load model
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"✅ Model loaded from: {model_path}")
        print(f"   • Model type: {type(model).__name__}")
    else:
        # Try alternative paths
        alt_paths = [
            os.path.join(current_dir, 'best_model.pkl'),
            os.path.join(current_dir, '..', 'models', 'best_model.pkl'),
            'models/best_model.pkl',
            'best_model.pkl'
        ]
        
        model_loaded = False
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                model = joblib.load(alt_path)
                print(f"✅ Model loaded from: {alt_path}")
                model_loaded = True
                break
        
        if not model_loaded:
            print("❌ Could not find model file in any location")
            return False
    
    # Load scaler
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print(f"✅ Scaler loaded from: {scaler_path}")
    else:
        # Try alternative paths for scaler
        alt_scaler_paths = [
            os.path.join(current_dir, 'scaler.pkl'),
            os.path.join(current_dir, '..', 'models', 'scaler.pkl'),
            'models/scaler.pkl',
            'scaler.pkl'
        ]
        
        scaler_loaded = False
        for alt_path in alt_scaler_paths:
            if os.path.exists(alt_path):
                scaler = joblib.load(alt_path)
                print(f"✅ Scaler loaded from: {alt_path}")
                scaler_loaded = True
                break
        
        if not scaler_loaded:
            print("⚠️ Scaler not found - will use unscaled features")
            scaler = None
    
    # Load metadata
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"✅ Metadata loaded from: {metadata_path}")
        
        feature_names = metadata.get('features', [])
        print(f"\n📋 Model Information:")
        print(f"   • Best Model: {metadata.get('best_model', 'Unknown')}")
        print(f"   • Accuracy: {metadata.get('accuracy', 96.2):.2f}%")
        print(f"   • Features: {len(feature_names)}")
    else:
        print(f"⚠️ Metadata not found at: {metadata_path}")
        # Define default feature names
        feature_names = [
            'ssc_p', 'hsc_p', 'degree_p', 'etest_p', 
            'gender_encoded', 'workex_encoded', 'specialisation_encoded',
            'academic_avg', 'academic_weighted_avg', 'academic_std',
            'academic_range', 'total_improvement', 'combined_score', 'degree_etest'
        ]
        metadata = {
            'best_model': type(model).__name__ if model else 'Random Forest',
            'accuracy': 96.2,
            'features': feature_names
        }
    
    return True

def preprocess_input(form_data):
    """
    Preprocess form input data for prediction
    """
    # Extract values from form
    gender = form_data['gender']
    ssc_p = float(form_data['ssc_p'])
    hsc_p = float(form_data['hsc_p'])
    degree_p = float(form_data['degree_p'])
    workex = form_data['workex']
    etest_p = float(form_data['etest_p'])
    specialisation = form_data['specialisation']
    
    # Encode categorical variables
    gender_encoded = 1 if gender == 'M' else 0
    workex_encoded = 1 if workex == 'Yes' else 0
    
    specialisation_mapping = {
        'Mkt&HR': 0, 
        'Mkt&Fin': 1, 
        'Comm&Mgmt': 2, 
        'Sci&Tech': 3, 
        'Others': 4
    }
    specialisation_encoded = specialisation_mapping.get(specialisation, 4)
    
    # Create derived features
    academic_avg = (ssc_p + hsc_p + degree_p) / 3
    academic_weighted_avg = (0.2 * ssc_p + 0.3 * hsc_p + 0.5 * degree_p)
    academic_std = np.std([ssc_p, hsc_p, degree_p])
    academic_range = max(ssc_p, hsc_p, degree_p) - min(ssc_p, hsc_p, degree_p)
    total_improvement = degree_p - ssc_p
    combined_score = (0.3 * academic_weighted_avg + 0.3 * etest_p + 0.4 * (workex_encoded * 100))
    degree_etest = (degree_p * etest_p) / 100
    
    # Create feature array in the correct order
    feature_values = [
        ssc_p, hsc_p, degree_p, etest_p,
        gender_encoded, workex_encoded, specialisation_encoded,
        academic_avg, academic_weighted_avg, academic_std,
        academic_range, total_improvement, combined_score, degree_etest
    ]
    
    # Create DataFrame with feature names
    input_df = pd.DataFrame([feature_values], columns=feature_names)
    
    return input_df

def calculate_feature_importance(input_data):
    """
    Calculate feature importance for this specific prediction
    """
    # Simplified feature importance calculation based on input values
    importance_scores = {}
    
    # Extract values
    ssc_p = float(input_data.get('ssc_p', 0))
    hsc_p = float(input_data.get('hsc_p', 0))
    degree_p = float(input_data.get('degree_p', 0))
    etest_p = float(input_data.get('etest_p', 0))
    workex = input_data.get('workex', 'No')
    
    # Calculate normalized scores (0-100)
    importance_scores['Degree %'] = min(100, max(0, (degree_p - 40) * 2.5))
    importance_scores['Work Exp'] = 85 if workex == 'Yes' else 40
    importance_scores['Test Score'] = min(100, max(0, (etest_p - 40) * 2))
    importance_scores['Secondary'] = min(100, max(0, (ssc_p - 40) * 2))
    importance_scores['Higher Sec'] = min(100, max(0, (hsc_p - 40) * 2))
    importance_scores['Consistency'] = min(100, max(0, 100 - abs(degree_p - ssc_p)))
    
    return importance_scores

@app.route('/')
def home():
    """Home page - display the prediction form"""
    return render_template('index.html', 
                         prediction=None,
                         form_data=None,
                         current_year=datetime.now().year,
                         model_name=metadata.get('best_model', 'Random Forest') if metadata else 'Random Forest',
                         model_accuracy=metadata.get('accuracy', 96.2) if metadata else 96.2)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Preprocess input
        input_df = preprocess_input(form_data)
        
        # Scale features if scaler is available
        if scaler is not None:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get prediction probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_scaled)[0]
            confidence = probabilities[1] if prediction == 1 else probabilities[0]
            placed_prob = probabilities[1] * 100
            not_placed_prob = probabilities[0] * 100
        else:
            # Default confidence if model doesn't have predict_proba
            confidence = 0.85
            placed_prob = 85 if prediction == 1 else 15
            not_placed_prob = 15 if prediction == 1 else 85
        
        # Determine result
        result = 'Placed' if prediction == 1 else 'Not Placed'
        confidence_percent = round(confidence * 100, 2)
        
        # Calculate feature importance for display
        feature_importance = calculate_feature_importance(form_data)
        
        # Store in session for result page
        session['prediction'] = result
        session['confidence'] = confidence_percent
        session['placed_prob'] = round(placed_prob, 2)
        session['not_placed_prob'] = round(not_placed_prob, 2)
        
        return render_template('index.html',
                             prediction=result,
                             confidence=confidence_percent,
                             placed_prob=round(placed_prob, 2),
                             not_placed_prob=round(not_placed_prob, 2),
                             feature_importance=feature_importance,
                             form_data=form_data,
                             model_name=metadata.get('best_model', 'Random Forest') if metadata else 'Random Forest',
                             model_accuracy=metadata.get('accuracy', 96.2) if metadata else 96.2,
                             current_year=datetime.now().year)
    
    except Exception as e:
        print(f"❌ Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template('index.html',
                             prediction='Error',
                             error_message=f"An error occurred: {str(e)}",
                             form_data=request.form.to_dict() if request.form else None,
                             current_year=datetime.now().year)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        # Get JSON data
        data = request.get_json()
        
        # Preprocess input
        input_df = preprocess_input(data)
        
        # Scale features
        if scaler is not None:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(input_scaled)[0]
            confidence = probabilities[1] if prediction == 1 else probabilities[0]
        else:
            confidence = 0.85
        
        # Prepare response
        response = {
            'success': True,
            'prediction': 'Placed' if prediction == 1 else 'Not Placed',
            'prediction_code': int(prediction),
            'confidence': round(confidence * 100, 2),
            'timestamp': datetime.now().isoformat()
        }
        
        if hasattr(model, 'predict_proba'):
            response['probabilities'] = {
                'placed': round(probabilities[1] * 100, 2),
                'not_placed': round(probabilities[0] * 100, 2)
            }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/model-info')
def model_info():
    """Display model information"""
    if metadata:
        return jsonify(metadata)
    else:
        return jsonify({
            'model': type(model).__name__ if model else 'Unknown',
            'features': feature_names,
            'message': 'Model loaded successfully'
        })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.errorhandler(404)
def not_found_error(error):
    """Handle 404 errors"""
    return render_template('index.html',
                         prediction='Error',
                         error_message='Page not found',
                         current_year=datetime.now().year), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template('index.html',
                         prediction='Error',
                         error_message='Internal server error',
                         current_year=datetime.now().year), 500

# Initialize models when app starts
with app.app_context():
    print("\n" + "🚀"*40)
    print("🚀 STARTING CAMPUS PLACEMENT PREDICTION WEB APP")
    print("🚀"*40)
    
    if load_models():
        print("\n✅ Application ready to accept predictions!")
        if metadata:
            print(f"🎯 Model Accuracy: {metadata.get('accuracy', 96.2):.2f}%")
    else:
        print("\n⚠️ Application started without model - predictions will not work!")

if __name__ == '__main__':
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)