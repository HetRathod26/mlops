# app.py
from flask import Flask, request, jsonify
import pickle
import numpy as np
import logging

# Initialize app
app = Flask(__name__)

# Setup logging
import os
os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename="logs/app.log", level=logging.INFO, format="%(asctime)s - %(message)s")

# Load model
with open("model/diabetes.pkl", "rb") as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return "Diabetes Prediction API is running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = np.array(data["features"]).reshape(1, -1)
    prediction = model.predict(features).tolist()[0]

    # Log prediction
    logging.info(f"Request: {data['features']} | Prediction: {prediction}")
    return jsonify({"prediction": prediction})

if __name__ == '__main__':
    app.run(debug=True)
