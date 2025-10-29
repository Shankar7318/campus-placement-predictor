from flask import Flask, request, render_template
import pandas as pd
from joblib import load
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load the trained model
model = load('placement_model.joblib')

# Initialize Flask app
app = Flask(__name__)

# Define the home route
@app.route('/')
def home():
    return render_template('index.html', prediction=None)

# Define the predict route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from the form
        gender = request.form['gender']
        ssc_p = float(request.form['ssc_p'])
        hsc_p = float(request.form['hsc_p'])
        degree_p = float(request.form['degree_p'])
        workex = request.form['workex']
        etest_p = float(request.form['etest_p'])
        specialisation = request.form['specialisation']

        # Map inputs to numeric values
        gender = 1 if gender == 'M' else 0
        workex = 1 if workex == 'Yes' else 0
        specialisation_mapping = {'Mkt&HR': 0, 'Mkt&Fin': 1, 'Comm&Mgmt': 2, 'Sci&Tech': 3, 'Others': 4}
        specialisation = specialisation_mapping[specialisation]

        # Create a DataFrame for the input
        input_data = pd.DataFrame([[gender, ssc_p, hsc_p, degree_p, workex, etest_p, specialisation]],
                                 columns=['gender', 'ssc_p', 'hsc_p', 'degree_p', 'workex', 'etest_p', 'specialisation'])

        # Scale the input data (Note: You should use the same scaler from training)
        # For production, you should save and load the scaler
        scaler = StandardScaler()
        
        # Fit with some dummy data to initialize, then transform input
        # In production, load the scaler used during training
        dummy_data = np.array([[0, 0, 0, 0, 0, 0, 0]])
        scaler.fit(dummy_data)
        input_data_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_data_scaled)
        prediction_proba = model.predict_proba(input_data_scaled)

        # Return the result
        result = 'Placed' if prediction[0] == 1 else 'Not Placed'
        confidence = prediction_proba[0][1] if prediction[0] == 1 else prediction_proba[0][0]
        confidence_percent = round(confidence * 100, 2)
        
        return render_template('index.html', 
                             prediction=result, 
                             confidence=confidence_percent,
                             form_data=request.form)
    
    except Exception as e:
        return render_template('index.html', 
                             prediction='Error', 
                             error_message=str(e),
                             form_data=request.form)

if __name__ == '__main__':
    app.run(debug=True)