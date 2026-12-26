


from flask import Flask, render_template, request
import pandas as pd
import pickle
from pathlib import Path

# Correct project folder
BASE_DIR = Path(r"C:\Users\bhosa\Student_Final_Marks_Prediction")

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates")
)

# Load trained ML model
MODEL_PATH = BASE_DIR / "student_marks_model.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

print("ML Model loaded successfully!")
print("Model features:", model.feature_names_in_)

@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        prediction=None,
        error=None
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        attendance = float(request.form["Attendance"])
        previous_marks = float(request.form["Previous_Marks"])
        study_hours = float(request.form["Study_Hours"])
        assignment = float(request.form["Assignment"])

        # Match model training feature order
        input_data = pd.DataFrame({
            "Study_Hours": [study_hours],
            "Attendance": [attendance],
            "Previous_Marks": [previous_marks],
            "Assignment": [assignment]
        })

        prediction = float(model.predict(input_data)[0])
        prediction = round(prediction, 2)

        print("Prediction:", prediction)

        return render_template(
            "index.html",
            prediction=prediction,
            error=None
        )

    except Exception as e:
        print("ERROR:", str(e))

        return render_template(
            "index.html",
            prediction=None,
            error=str(e)
        )

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
