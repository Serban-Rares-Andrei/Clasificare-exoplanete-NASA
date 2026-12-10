import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

# Import Person 1's single-row feature & median helper to guarantee zero train/serving skew
from data_pipeline import ALL_FEATURES, compute_single_signal

app = Flask(__name__)

# Load Person 2's trained ML bundle
pachet_ml = joblib.load("model_kepler.pkl")
model_hgb = pachet_ml["model_avansat"]
model_knn = pachet_ml["model"]
scaler = pachet_ml["scaler"]
expected_features = pachet_ml.get("features", ALL_FEATURES)

# Load Person 1 & Person 2's scored candidate catalog
CAND_PATH = os.path.join("data", "processed_candidates.csv")
cand_df = pd.read_csv(CAND_PATH)

if "planet_prob" not in cand_df.columns:
    cand_df["planet_prob"] = model_hgb.predict_proba(cand_df[expected_features])[:, 1]


def load_json_safe(path: str, fallback: dict) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return fallback


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)

    # Compute exact 19-feature vector using Person 1's helper & training medians
    X_input = compute_single_signal(
        payload,
        medians_path=os.path.join("data", "feature_medians.json"),
        expected_feature_count=len(expected_features),
    )

    prob_hgb = float(model_hgb.predict_proba(X_input)[0][1]) * 100
    X_scaled = scaler.transform(X_input)
    prob_knn = float(model_knn.predict_proba(X_scaled)[0][1]) * 100

    prad = float(payload.get("koi_prad", 1.5))
    teq = float(payload.get("koi_teq", 265.0))

    if prad <= 1.75:
        size_class = "Rocky (Earth-Sized)"
    elif prad <= 3.5:
        size_class = "Super-Earth / Mini-Neptune"
    elif prad <= 12.0:
        size_class = "Gas Giant (Jupiter-Sized)"
    else:
        size_class = "Too Large (Likely a Double Star)"
        
    habitable = (prad <= 2.0) and (200 <= teq <= 320)

    return jsonify({
        "prob_hgb": round(prob_hgb, 1),
        "prob_knn": round(prob_knn, 1),
        "verdict": "LIKELY REAL PLANET" if prob_hgb >= 50 else "LIKELY FALSE ALARM",
        "size_class": size_class,
        "habitable_zone": habitable,
    })


def api_candidates():
    min_prob = float(request.args.get("min_prob", 0.90))
    habitable_only = request.args.get("habitable", "false").lower() == "true"
    search = request.args.get("q", "").strip().lower()

    df = cand_df[cand_df["planet_prob"] >= min_prob].copy()

    if habitable_only:
        if "is_habitable_zone" in df.columns:
            df = df[df["is_habitable_zone"] == True]
        else:
            df = df[(df["koi_prad"] <= 2.0) & (df["koi_teq"].between(200, 320))]

    if search:
        df = df[df["kepoi_name"].str.lower().str.contains(search, na=False)]

    ascending = request.args.get("sort", "desc") == "asc"
    df = df.sort_values(by="planet_prob", ascending=ascending)
    cols = [
        "kepoi_name", "planet_prob", "koi_period", "koi_prad",
        "koi_teq", "koi_model_snr", "koi_impact", "koi_duration",
        "koi_depth", "koi_srad", "size_class",
    ]
    available_cols = [c for c in cols if c in df.columns]

    return jsonify({
        "total_matched": int(len(df)),
        "candidates": df[available_cols].head(60).round(3).to_dict(orient="records"),
    })


@app.route("/api/bootstrap", methods=["GET"])
def api_bootstrap():
    """Loads Person 1's overview/presets and Person 2's model evaluation in one request."""
    overview = load_json_safe(os.path.join("data", "web_overview.json"), {})
    presets = load_json_safe(os.path.join("data", "presets.json"), {})
    evaluation = load_json_safe(os.path.join("data", "model_evaluation.json"), {})

    cand_sample = cand_df.dropna(subset=["koi_period", "koi_prad", "planet_prob"]).head(500)

    return jsonify({
        "overview": overview,
        "presets": presets,
        "evaluation": evaluation,
        "candidate_scatter": {
            "periods": cand_sample["koi_period"].round(3).tolist(),
            "radii": cand_sample["koi_prad"].round(3).tolist(),
            "probs": (cand_sample["planet_prob"] * 100).round(1).tolist(),
            "names": cand_sample["kepoi_name"].tolist(),
        },
        "all_candidate_probs": (cand_df["planet_prob"].dropna() * 100).round(1).tolist(),
        "high_conf_count": int((cand_df["planet_prob"] > 0.90).sum()),
        "total_candidates": int(len(cand_df)),
    })


if __name__ == "__main__":
    app.run(debug=True)