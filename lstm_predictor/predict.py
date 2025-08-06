import os
import numpy as np
import pandas as pd
import tensorflow as tf

# Load SavedModel from model_dir
def model_fn(model_dir):
    model = tf.keras.models.load_model(model_dir)
    return model

# Parse CSV input
def input_fn(request_body, request_content_type):
    if request_content_type == "text/csv":
        # Read CSV from string (works when calling endpoint from SDK or HTTP)
        from io import StringIO
        csv_buffer = StringIO(request_body.decode("utf-8"))
        df = pd.read_csv(csv_buffer, header=None)
        return df.values
    raise ValueError("Unsupported content type: {}".format(request_content_type))

# Run prediction
def predict_fn(input_data, model):
    return model.predict(input_data)

# Format response
def output_fn(prediction, content_type):
    if content_type == "text/csv":
        return ",".join(map(str, prediction.flatten()))
    raise ValueError("Unsupported content type: {}".format(content_type))
