"""Simple Flask inference API."""
from flask import Flask, request, jsonify
import joblib
import numpy as np
from src.features import preprocess
import pandas as pd
import os

MODEL_PATH = os.environ.get('MODEL_PATH', 'models/model.joblib')
model = None

def load_model():
    global model
    if model is None:
        model = joblib.load(MODEL_PATH)
    return model

app = Flask(__name__)

@app.route('/health')
def health():
    return jsonify({'status':'ok'})

@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json()
    if not payload or 'data' not in payload:
        return jsonify({'error':'send JSON with key "data" containing list of records'}), 400
    df = pd.DataFrame(payload['data'])
    X = preprocess(df)
    clf = load_model()
    probs = clf.predict_proba(X)[:,1].tolist()
    preds = clf.predict(X).tolist()
    return jsonify({'predictions': preds, 'probabilities': probs})

if __name__=='__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
