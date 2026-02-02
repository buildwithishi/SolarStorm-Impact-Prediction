from flask import Flask, render_template, request
import pickle
import numpy as np
from knn_model import KNNClassifier
import pickle

model_data = pickle.load(open("knn_model.pkl", "rb"))
knn = model_data["knn"]


app = Flask(__name__)

# Load saved model
model_data = pickle.load(open("knn_model.pkl", "rb"))
X_mean = model_data["X_mean"]
X_std = model_data["X_std"]
knn = model_data["knn"]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        solar_flare_class = float(request.form['solar_flare_class'])
        flare_intensity = float(request.form['flare_intensity'])
        geomagnetic_index_Kp = float(request.form['geomagnetic_index_Kp'])
        solar_wind_speed = float(request.form['solar_wind_speed'])
        solar_wind_density = float(request.form['solar_wind_density'])
        flare_duration_minutes = float(request.form['flare_duration_minutes'])

        # Create input array and scale it
        x_input = np.array([solar_flare_class, flare_intensity, geomagnetic_index_Kp,
                            solar_wind_speed, solar_wind_density, flare_duration_minutes])
        x_scaled = (x_input - X_mean) / X_std

        # Predict
        pred = knn.predict(np.array([x_scaled]))[0]

        # Label mapping
        mapping = {0: "No Disruption", 1: "Minor Disruption", 2: "Moderate Disruption"}
        result = mapping.get(pred, "Unknown")

        return render_template('result.html', result=result)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
