from flask import Flask, render_template, request
import pandas as pd
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load dataset
df = pd.read_csv("healthcare_disease_prediction_dataset.csv")

# Preprocessing
df.replace({
    'Male': 1, 'Female': 0,
    'Yes': 1, 'No': 0,
    'High': 2, 'Normal': 1, 'Low': 0
}, inplace=True)

# Features
X = df[['Age','Gender','Blood Pressure','Cholesterol','Glucose',
        'Smoking','Alcohol Consumption','Exercise','BMI','Family History']]

# Labels
y = df[['Heart Disease','Diabetes','Stroke','Kidney Disease','Cancer',
        "Alzheimer's Disease",'COPD','Liver Disease',
        "Parkinson's Disease",'Tuberculosis']]

# Train model
model = MultiOutputClassifier(RandomForestClassifier())
model.fit(X, y)

diseases = y.columns

# Guidance function
def guidance(disease):
    tips = {
        "Heart Disease": "Maintain healthy diet and exercise.",
        "Diabetes": "Control sugar and avoid sweets.",
        "Stroke": "Monitor BP and avoid stress.",
        "Cancer": "Consult specialist immediately."
    }
    return tips.get(disease, "Consult a doctor.")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    # Get form data
    data = {
        'Age': int(request.form['age']),
        'Gender': 1 if request.form['gender'] == "Male" else 0,
        'Blood Pressure': 2 if request.form['bp'] == "High" else 1 if request.form['bp']=="Normal" else 0,
        'Cholesterol': 1,
        'Glucose': 1,
        'Smoking': 0,
        'Alcohol Consumption': 0,
        'Exercise': 1,
        'BMI': 25,
        'Family History': 0
    }

    input_df = pd.DataFrame([data])

    # Prediction
    pred = model.predict(input_df)[0]
    probs = model.predict_proba(input_df)

    results = []
    advice_list = []

    for i in range(len(diseases)):
        prob = probs[i][0][1] * 100   # probability of YES

        if pred[i] == 1:
            results.append(f"{diseases[i]} ({prob:.2f}%)")
            advice_list.append(guidance(diseases[i]))

    if not results:
        results.append("No Disease Detected")

    return render_template("index.html",
                           diseases=results,
                           advice=advice_list)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)