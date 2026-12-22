import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Only load pickle files you trust: loading one can run code
BASE_DIR = Path(__file__).resolve().parent


def find_model():
    """Use random.pkl, or else the only .pkl file next to app.py."""
    preferred = BASE_DIR / "random.pkl"
    if preferred.is_file():
        return preferred
    others = sorted(BASE_DIR.glob("*.pkl"))
    if len(others) == 1:
        return others[0]
    files = ", ".join(sorted(p.name for p in BASE_DIR.iterdir()))
    raise FileNotFoundError(
        f"Model file not found. Add random.pkl beside app.py. Files there now: {files}"
    )


with open(find_model(), "rb") as f:
    model = pickle.load(f)

# A value's position in its list is the number sent to the model (LabelEncoder order).
# Check these against your training notebook.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}
FEATURES = list(model.feature_names_in_)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  body { font-family: system-ui, sans-serif; min-height: 100vh; padding: 32px 16px;
         background: linear-gradient(135deg, #0f766e, #1e3a8a); color: #1f2937; }
  .card { max-width: 720px; margin: auto; background: #fff; border-radius: 20px;
          overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,.3); }
  header { padding: 28px; background: #ecfdf5; text-align: center; }
  header p { margin-top: 6px; color: #4b5563; }
  form { padding: 28px; display: grid; gap: 18px;
         grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
  label { display: block; font-size: 14px; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font-size: 16px; border: 1px solid #d1d5db;
                  border-radius: 10px; background: #fff; }
  input:focus, select:focus { outline: 3px solid #99f6e4; border-color: #0f766e; }
  button { grid-column: 1 / -1; padding: 14px; font-size: 17px; font-weight: 700; border: 0;
           border-radius: 10px; background: #0f766e; color: #fff; cursor: pointer; }
  button:hover { background: #115e59; }
  .result, .error { margin: 0 28px 28px; padding: 20px; border-radius: 12px; }
  .result { background: #eff6ff; }
  .error { background: #fef2f2; color: #991b1b; }
  .result h2 { margin-bottom: 14px; }
  .bar { height: 10px; background: #dbeafe; border-radius: 9px; margin: 4px 0 10px; }
  .bar span { display: block; height: 100%; background: #1d4ed8; border-radius: 9px; }
  footer { padding: 0 28px 24px; font-size: 13px; color: #6b7280; text-align: center; }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>&#129658; Test Result Predictor</h1>
    <p>Enter the patient details and get the model's prediction.</p>
  </header>
  <form method="post">
    {% for name in features %}
    <div>
      <label for="f{{ loop.index }}">{{ name }}</label>
      {% if name in choices %}
      <select id="f{{ loop.index }}" name="{{ name }}" required>
        {% for option in choices[name] %}
        <option {% if values.get(name) == option %}selected{% endif %}>{{ option }}</option>
        {% endfor %}
      </select>
      {% else %}
      <input id="f{{ loop.index }}" name="{{ name }}" type="number" required
             value="{{ values.get(name, '') }}"
             {% if name == 'Age' %}min="0" max="120" step="1"{% else %}step="any"{% endif %}>
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if error %}<div class="error">{{ error }}</div>{% endif %}
  {% if prediction %}
  <section class="result">
    <h2>Prediction: {{ prediction }}</h2>
    {% for label, pct in scores %}
    <div>{{ label }}: {{ pct }}%</div>
    <div class="bar"><span style="width: {{ pct }}%"></span></div>
    {% endfor %}
  </section>
  {% endif %}
  <footer>Demo only. Not a medical diagnosis.</footer>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction, scores, error = None, [], None
    if request.method == "POST":
        try:
            row = []
            for name in FEATURES:
                raw = request.form[name]
                value = CHOICES[name].index(raw) if name in CHOICES else float(raw)
                if not math.isfinite(value):
                    raise ValueError
                row.append(value)
            probs = model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0]
            prediction = model.classes_[probs.argmax()]
            scores = [(c, round(float(p) * 100, 1)) for c, p in zip(model.classes_, probs)]
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(
        PAGE, features=FEATURES, choices=CHOICES, values=request.form,
        prediction=prediction, scores=scores, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))   
