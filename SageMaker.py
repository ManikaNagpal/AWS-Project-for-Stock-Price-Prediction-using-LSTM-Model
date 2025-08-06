# SageMaker.py

import sagemaker
from sagemaker.tensorflow.model import TensorFlowModel
import boto3
import pandas as pd
import json
import os

# Set up session and role
sagemaker_session = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = sagemaker_session.default_bucket()
prefix = 'lstm-model-deploy'

# Upload model and scaler to S3
model_artifact = sagemaker_session.upload_data(path='lstm_model_deploy.tar', key_prefix=prefix)
print("Model uploaded to:", model_artifact)

# Upload scaler
scaler_path = sagemaker_session.upload_data(path='scaler.pkl', key_prefix=prefix)
print("Scaler uploaded to:", scaler_path)

# Define model
model = TensorFlowModel(model_data=model_artifact,
                        role=role,
                        entry_point='predict.py',
                        source_dir='.',  # current dir has scaler.pkl
                        framework_version='2.11',
                        py_version='py39')

# Deploy endpoint
predictor = model.deploy(initial_instance_count=1,
                         instance_type='ml.m5.large')

# Read input data and send to endpoint
df = pd.read_csv('test_input.csv')  # Should have Open, High, Low
input_data = df[['Open', 'High', 'Low']].values.tolist()

# Prepare payload
payload = {
    "inputs": input_data
}

# Invoke endpoint
runtime = boto3.client('sagemaker-runtime')
response = runtime.invoke_endpoint(
    EndpointName=predictor.endpoint_name,
    ContentType='application/json',
    Body=json.dumps(payload)
)

result = json.loads(response['Body'].read())
print("Prediction result:", result)

# Optional cleanup
# predictor.delete_endpoint()


