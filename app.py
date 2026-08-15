import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "diabetes_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

app = Flask(__name__, template_folder="templates")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run 'python train_model.py' first."
    )

_artifact = joblib.load(MODEL_PATH)
model = _artifact["model"]
FEATURES = _artifact["features"]

METRICS = {}
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, encoding="utf-8") as fh:
        METRICS = json.load(fh)

# Plausible physiological bounds. Anything outside these is a data-entry
# mistake, not a measurement, so it is rejected instead of being scored.
VALID_RANGES = {
    "Pregnancies": (0, 25),
    "Glucose": (1, 400),
    "BloodPressure": (1, 200),
    "SkinThickness": (0, 110),
    "Insulin": (0, 900),
    "BMI": (5, 100),
    "DiabetesPedigreeFunction": (0, 3),
    "Age": (1, 120),
}


def parse_features(payload):
    """Validate the request body and return values in training-feature order.

    Raises ValueError with a user-facing message on the first problem found.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    values = []
    for name in FEATURES:
        raw = payload.get(name)
        # A missing or blank field used to be silently coerced to 0, which the
        # model then scored as a real reading of zero.
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raise ValueError(f"{name} is required.")

        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.")

        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be a finite number.")

        low, high = VALID_RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")

        values.append(value)

    return values


@app.route("/")
def home():
    """Render the main HTML page."""
    return render_template("index.html", metrics=METRICS)


@app.route("/health")
def health():
    """Liveness probe for the hosting platform."""
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """Score one patient record."""
    try:
        values = parse_features(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    row = pd.DataFrame([values], columns=FEATURES)
    probability = float(model.predict_proba(row)[0][1])
    is_diabetic = probability >= 0.5

    return jsonify(
        {
            "prediction": "Diabetic" if is_diabetic else "Not Diabetic",
            "probability": round(probability, 4),
        }
    )


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    # Local development only. Render runs this through gunicorn instead.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
