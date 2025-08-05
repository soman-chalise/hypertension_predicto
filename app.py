from flask import Flask, render_template, request
import pickle
import pandas as pd

# Load model + encoders
with open("model.pkl", "rb") as f:
    model, label_encoders = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Get form data
        data = {
            'Age': int(request.form['Age']),
            'Salt_Intake': float(request.form['Salt_Intake']),
            'Stress_Score': int(request.form['Stress_Score']),
            'BP_History': request.form['BP_History'],
            'Sleep_Duration': float(request.form['Sleep_Duration']),
            'BMI': float(request.form['BMI']),
            'Medication': request.form['Medication'],
            'Family_History': request.form['Family_History'],
            'Exercise_Level': request.form['Exercise_Level'],
            'Smoking_Status': request.form['Smoking_Status']
        }

        df = pd.DataFrame([data])

        # Encode text fields
        for col in df.columns:
            if col in label_encoders:
                df[col] = label_encoders[col].transform(df[col])

        # Predict
        pred = model.predict(df)[0]
        result = "Yes" if pred == 1 else "No"

        return render_template("index.html", result=result)

    return render_template("index.html", result=None)

if __name__ == "__main__":
    app.run(debug=True)
