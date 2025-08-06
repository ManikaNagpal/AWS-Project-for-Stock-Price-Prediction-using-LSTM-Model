# predict.py

import json
import numpy as np
import tensorflow as tf
import pickle
import os

# Load model and scaler at container startup
MODEL_PATH = '/opt/ml/model'
model = tf.keras.models.load_model(MODEL_PATH)
with open(os.path.join(MODEL_PATH, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

# Inference handler
def model_fn(model_dir):
    return model

def input_fn(request_body, content_type='application/json'):
    if content_type == 'application/json':
        data = json.loads(request_body)
        return np.array(data['inputs'])
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data, model):
    scaled_input = scaler.transform(input_data)

    time_step = 60
    X_test = []
    for i in range(time_step, len(scaled_input)):
        X_test.append(scaled_input[i - time_step:i])

    X_test = np.array(X_test)
    predictions = model.predict(X_test)
    return predictions.tolist()

def output_fn(prediction, accept='application/json'):
    return json.dumps({'predictions': prediction})
