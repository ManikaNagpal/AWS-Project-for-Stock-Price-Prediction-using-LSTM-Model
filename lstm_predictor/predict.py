import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_input, postprocess_output

MODEL_PATH = "lstm_model.h5"

def predict(input_df):
    model = load_model(MODEL_PATH)
    X = preprocess_input(input_df)
    y_pred = model.predict(X)
    return postprocess_output(y_pred)

if __name__ == "__main__":
    sample = pd.read_csv("sample_input.csv")
    predictions = predict(sample)
    print("Predictions:", predictions)
