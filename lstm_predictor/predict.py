import json
import numpy as np
import tensorflow as tf
import os

# Load model once at container startup
MODEL_PATH = '/opt/ml/model'
model = tf.keras.models.load_model(MODEL_PATH)

# Return model (SageMaker uses this)
def model_fn(model_dir):
    return model

# Parse input from request
def input_fn(request_body, content_type='application/json'):
    if content_type == 'application/json':
        data = json.loads(request_body)
        return np.array(data)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

# Run prediction (no scaling here)
def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return predictions.tolist()

# Format output
def output_fn(prediction, accept='application/json'):
    return json.dumps({'predictions': prediction})
