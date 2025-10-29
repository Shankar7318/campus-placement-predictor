import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from joblib import dump

# Load dataset
data = pd.read_csv('placement_data.csv')

# Convert categorical variables to numerical
data['gender'] = data['gender'].map({'M': 1, 'F': 0})
data['workex'] = data['workex'].map({'Yes': 1, 'No': 0})
data['status'] = data['status'].map({'Placed': 1, 'Not Placed': 0})
data['specialisation'] = data['specialisation'].map({'Mkt&HR': 0, 'Mkt&Fin': 1, 'Comm&Mgmt': 2, 'Sci&Tech': 3, 'Others': 4})

# Check for missing values and fill them
data.fillna(method='ffill', inplace=True)

# Select relevant features
features = ['gender', 'ssc_p', 'hsc_p', 'degree_p', 'workex', 'etest_p', 'specialisation']
X = data[features]
y = data['status']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save the model using joblib
dump(model, 'placement_model.joblib')

print("Model trained and saved successfully.")