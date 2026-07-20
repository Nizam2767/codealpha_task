from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        
        age = float(request.form["age"])
        sex = float(request.form["sex"])
        cp = float(request.form["cp"])
        trestbps = float(request.form["trestbps"])
        chol = float(request.form["chol"])
        fbs = float(request.form["fbs"])
        restecg = float(request.form["restecg"])
        thalach = float(request.form["thalach"])
        exang = float(request.form["exang"])
        oldpeak = float(request.form["oldpeak"])
        slope = float(request.form["slope"])
        ca = float(request.form["ca"])
        thal = float(request.form["thal"])

        data = np.array([[age, sex, cp, trestbps, chol,
                          fbs, restecg, thalach, exang,
                          oldpeak, slope, ca, thal]])

        data = scaler.transform(data)

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][prediction] * 100

        if prediction == 1:
            result = "⚠️ High Risk of Heart Disease"
            color = "red"
        else:
            result = "✅ Low Risk of Heart Disease"
            color = "green"

        return render_template(
            "index.html",
            prediction_text=result,
            probability=round(probability, 2),
            color=color
        )

    except Exception as e:
        return str(e)


if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)
