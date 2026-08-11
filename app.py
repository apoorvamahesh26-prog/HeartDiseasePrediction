import sqlite3
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# -----------------------------
# Initialize Database
# -----------------------------
def init_db():
    conn = sqlite3.connect("heart.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age REAL,
            sex REAL,
            result TEXT,
            confidence REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model/heart_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# -----------------------------
# Home
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# Predict Page
# -----------------------------
@app.route("/predict")
def predict():
    return render_template("predict.html")

# -----------------------------
# Prediction
# -----------------------------
@app.route("/result", methods=["POST"])
def result():

    try:

        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"])
        ]

        data = np.array(features).reshape(1, -1)
        data = scaler.transform(data)

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0]

        confidence = round(max(probability) * 100, 2)

        if prediction == 1:
            result_text = "High Risk of Heart Disease ❤️"
        else:
            result_text = "Low Risk ❤️"

        # Save prediction
        conn = sqlite3.connect("heart.db")
        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO predictions(age, sex, result, confidence, created_at)
        VALUES (?, ?, ?, ?, ?)
        """, (
            features[0],
            features[1],
            result_text,
            confidence,
            datetime.now().strftime("%d-%m-%Y %H:%M")
        ))

        conn.commit()
        conn.close()

        return render_template(
            "result.html",
            prediction=result_text,
            confidence=confidence
        )

    except Exception as e:
        return f"Error: {e}"

# -----------------------------
# Dashboard
# -----------------------------
@app.route("/dashboard")
def dashboard():

    conn = sqlite3.connect("heart.db")
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM predictions")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM predictions WHERE result LIKE '%High%'")
    high = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM predictions WHERE result LIKE '%Low%'")
    low = cursor.fetchone()[0]

    cursor.execute("""
        SELECT age, sex, result, confidence, created_at
        FROM predictions
        ORDER BY id DESC
    """)

    history = cursor.fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        accuracy=91.8,
        total=total,
        high=high,
        low=low,
        history=history
    )

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)