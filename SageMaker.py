import boto3
import pandas as pd
import numpy as np
import pickle
import json

# File paths
CSV_FILE = 'test_input.csv'
SCALER_PATH = 'scaler.pkl'
ENDPOINT_NAME = 'your-endpoint-name'  # 🔁 Change this after deploying your model

# Step 1: Load test CSV
df = pd.read_csv(CSV_FILE)
feature_cols = ['Open', 'High', 'Low']  # 🔁 Update if your columns are different
data = df[feature_cols].values

# Step 2: Load the scaler and transform the data
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)
scaled_data = scaler.transform(data)

# Step 3: Create time-stepped sequences
time_step = 60
X_test = []
for i in range(time_step, len(scaled_data)):
    X_test.append(scaled_data[i - time_step:i])

X_test = np.array(X_test)

# Optional: print shape
print(f"Input shape for prediction: {X_test.shape}")

# Step 4: Convert to JSON for SageMaker endpoint
payload = json.dumps(X_test.tolist())

# Step 5: Invoke the SageMaker endpoint
client = boto3.client('sagemaker-runtime')

response = client.invoke_endpoint(
    EndpointName=ENDPOINT_NAME,
    ContentType='application/json',
    Body=payload
)

# Step 6: Parse predictions
result = json.loads(response['Body'].read().decode())
predictions = result['predictions']

# Step 7: Show predictions
print("\nPredictions:")
for pred in predictions:
    print(pred)
