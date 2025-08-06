import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

MODEL_PATH = os.path.join(os.environ.get('MODEL_DIR', '.'), 'lstm_predictor.h5')

def model_fn(model_dir):
    model = load_model(MODEL_PATH)
    return model

def input_fn(request_body, request_content_type):
    if request_content_type == "text/csv":
        data = pd.read_csv(request_body)
        return data.values
    raise ValueError("Unsupported content type: {}".format(request_content_type))

def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return predictions

def output_fn(prediction, content_type):
    if content_type == "text/csv":
        return ",".join(map(str, prediction.flatten()))
    raise ValueError("Unsupported content type: {}".format(content_type))
