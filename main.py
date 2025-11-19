import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Generate synthetic data
data = {
    'age': np.random.randint(30, 70, 100),
    'sex': np.random.choice(['Male', 'Female'], 100),
    'chest_pain': np.random.choice(['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'], 100),
    'resting_bp': np.random.randint(120, 180, 100),
    'cholesterol': np.random.randint(150, 300, 100),
    'fasting_bs': np.random.choice([0, 1], 100),
    'resting_ecg': np.random.choice(['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'], 100),
    'max_hr': np.random.randint(90, 180, 100),
    'exercise_angina': np.random.choice([0, 1], 100),
    'oldpeak': np.random.uniform(0.0, 5.0, 100),
    'st_slope': np.random.choice(['Up', 'Flat', 'Down'], 100),
    'cardiovascular_disease': np.random.choice([0, 1], 100)  # 0: No disease, 1: Disease
}

df = pd.DataFrame(data)

# Preprocess the data
le = LabelEncoder()
df['sex'] = le.fit_transform(df['sex']) # Male: 1, Female: 0
df['chest_pain'] = le.fit_transform(df['chest_pain'])
df['resting_ecg'] = le.fit_transform(df['resting_ecg'])
df['st_slope'] = le.fit_transform(df['st_slope'])

# Split data into features (X) and target (y)
X = df.drop('cardiovascular_disease', axis=1)
y = df['cardiovascular_disease']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Example prediction for a new patient
new_patient = pd.DataFrame({
    'age': [55],
    'sex': [1], # Male
    'chest_pain': [0], # Typical Angina
    'resting_bp': [140],
    'cholesterol': [220],
    'fasting_bs': [0],
    'resting_ecg': [1], # ST-T Wave Abnormality
    'max_hr': [150],
    'exercise_angina': [1],
    'oldpeak': [2.5],
    'st_slope': [1] # Flat
})

# Predict the probability of having cardiovascular disease
probability = model.predict_proba(new_patient)[0, 1]
print(f"Probability of cardiovascular disease for the new patient: {probability:.4f}")