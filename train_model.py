"""
===========================================
Heart Disease Prediction Model Training
===========================================

This script:

1. Loads dataset
2. Splits data
3. Scales features
4. Trains Random Forest
5. Evaluates accuracy
6. Saves trained model
7. Saves scaler

Run:
python train_model.py
"""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ---------------------------------------------------
# Create model directory
# ---------------------------------------------------

os.makedirs("model", exist_ok=True)

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("dataset/heart.csv")

print("\nDataset Loaded Successfully")
print(df.head())

# ---------------------------------------------------
# Features and Target
# ---------------------------------------------------

X = df.drop("target", axis=1)
y = df["target"]

# ---------------------------------------------------
# Train Test Split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ---------------------------------------------------
# Feature Scaling
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------

print("\nTraining Random Forest...\n")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, pred)

print("\nAccuracy : {:.2f}%".format(accuracy * 100))

print("\nClassification Report\n")
print(classification_report(y_test, pred))

# ---------------------------------------------------
# Save Model
# ---------------------------------------------------

joblib.dump(model, "model/heart_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nModel Saved Successfully!")
print("Location : model/heart_model.pkl")