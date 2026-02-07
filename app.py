from flask import Flask, request, render_template_string
import joblib
import numpy as np

app = Flask(__name__)

# Load model + scaler
model = joblib.load("aqi_model_pm_temp.pkl")
scaler = joblib.load("scaler_pm_temp.pkl")

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <title>AQI Predictor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <style>
        body {
            margin: 0;
            font-family: "Poppins", sans-serif;
            background: linear-gradient(to right, #1e3c72, #2a5298);
            color: white;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }

        .container {
            width: 90%;
            max-width: 450px;
            background: rgba(255, 255, 255, 0.15);
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0px 8px 25px rgba(0,0,0,0.3);
            text-align: center;
            backdrop-filter: blur(10px);
            animation: fadeIn 1.2s ease-in-out;
        }

        h2 {
            font-size: 28px;
            margin-bottom: 5px;
        }

        p {
            font-size: 14px;
            opacity: 0.9;
            margin-bottom: 20px;
        }

        input {
            width: 90%;
            padding: 12px;
            margin: 8px 0;
            border: none;
            border-radius: 12px;
            outline: none;
            font-size: 15px;
            text-align: center;
        }

        button {
            width: 95%;
            padding: 12px;
            margin-top: 15px;
            border: none;
            border-radius: 12px;
            background: #00c6ff;
            background: linear-gradient(to right, #00c6ff, #0072ff);
            color: white;
            font-size: 16px;
            cursor: pointer;
            transition: 0.3s;
        }

        button:hover {
            transform: scale(1.05);
            background: linear-gradient(to right, #0072ff, #00c6ff);
        }

        .result {
            margin-top: 25px;
            padding: 15px;
            border-radius: 15px;
            background: rgba(255,255,255,0.2);
            animation: popUp 0.8s ease;
        }

        .badge {
            display: inline-block;
            padding: 8px 15px;
            margin-top: 10px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 14px;
        }

        .good { background: #2ecc71; }
        .satisfactory { background: #f1c40f; }
        .moderate { background: #e67e22; }
        .poor { background: #e74c3c; }
        .verypoor { background: #8e44ad; }
        .severe { background: #2c3e50; }

        @keyframes fadeIn {
            from {opacity: 0; transform: translateY(30px);}
            to {opacity: 1; transform: translateY(0);}
        }

        @keyframes popUp {
            from {transform: scale(0.8);}
            to {transform: scale(1);}
        }
    </style>
</head>

<body>

<div class="container">
    <h2>🌍 AQI Predictor</h2>
    <p>Predict Air Quality Index using Pollution & Weather Data</p>

    <form method="POST">
        <input type="number" step="any" name="pm25" placeholder="Enter PM2.5" required>
        <input type="number" step="any" name="pm10" placeholder="Enter PM10" required>
        <input type="number" step="any" name="temp" placeholder="Enter Temperature (°C)" required>
        <input type="number" step="any" name="humidity" placeholder="Enter Humidity (%)" required>

        <button type="submit">✨ Predict AQI</button>
    </form>

    {% if prediction is not none %}
    <div class="result">
        <h3>Predicted AQI: {{ prediction }}</h3>

        <span class="badge {{ badge_class }}">
            {{ category }}
        </span>
    </div>
    {% endif %}
</div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    category = None
    badge_class = ""

    if request.method == "POST":
        pm25 = float(request.form["pm25"])
        pm10 = float(request.form["pm10"])
        temp = float(request.form["temp"])
        humidity = float(request.form["humidity"])

        data = np.array([[pm25, pm10, temp, humidity]])
        data_scaled = scaler.transform(data)

        prediction = round(model.predict(data_scaled)[0], 2)

        if prediction <= 50:
            category = "Good 😊"
            badge_class = "good"
        elif prediction <= 100:
            category = "Satisfactory 🙂"
            badge_class = "satisfactory"
        elif prediction <= 200:
            category = "Moderate 😐"
            badge_class = "moderate"
        elif prediction <= 300:
            category = "Poor 😷"
            badge_class = "poor"
        elif prediction <= 400:
            category = "Very Poor 🤒"
            badge_class = "verypoor"
        else:
            category = "Severe ☠️"
            badge_class = "severe"

    return render_template_string(
        HTML,
        prediction=prediction,
        category=category,
        badge_class=badge_class
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
