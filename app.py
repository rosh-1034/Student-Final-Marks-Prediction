
from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open("student_marks_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html", prediction=None, error=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        attendance = float(request.form["Attendance"])
        previous_marks = float(request.form["Previous_Marks"])
        study_hours = float(request.form["Study_Hours"])
        assignment = float(request.form["Assignment"])

        input_data = pd.DataFrame({
            "Attendance": [attendance],
            "Previous_Marks": [previous_marks],
            "Study_Hours": [study_hours],
            "Assignment": [assignment]
        })

        prediction = round(float(model.predict(input_data)[0]), 2)

        return render_template(
            "index.html",
            prediction=prediction,
            error=None
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=None,
            error=str(e)
        )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
