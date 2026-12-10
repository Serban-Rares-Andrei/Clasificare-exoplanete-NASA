import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Încărcăm modelul pre-antrenat
pachet_ml = joblib.load("model_kepler.pkl")
model = pachet_ml["model_avansat"]

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Preluăm cei 4 parametri principali din formular și completăm restul cu valori medii tipice
    perioada = float(request.form["koi_period"])
    raza = float(request.form["koi_prad"])
    temperatura = float(request.form["koi_teq"])
    snr = float(request.form["koi_model_snr"])

    # Vectorul complet cu cele 13 caracteristici (valori standard pentru restul coloanelor)
    caracteristici = np.array([[
        perioada, 150.0, 0.5, 3.5, 500.0, raza, temperatura, 10.0, snr, 5700.0, 4.4, 1.0, 14.5
    ]])

    probabilitate = model.predict_proba(caracteristici)[0][1] * 100
    clasa = "PLANETĂ CONFIRMATĂ" if probabilitate > 50 else "ALARMĂ FALSĂ"

    return render_template(
        "index.html",
        prediction_text=f"Rezultat: {clasa} (Probabilitate: {probabilitate:.1f}%)"
    )

if __name__ == "__main__":
    app.run(debug=True)