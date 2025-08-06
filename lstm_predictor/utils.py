import numpy as np
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler(feature_range=(0, 1))

def preprocess_input(df, feature_cols=['Open', 'High', 'Low']):
    data = df[feature_cols].values
    scaled_data = scaler.fit_transform(data)

    X = []
    time_step = 60
    for i in range(time_step, len(scaled_data)):
        X.append(scaled_data[i-time_step:i])
    return np.array(X)

def postprocess_output(predictions):
    return predictions.flatten()
