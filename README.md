# Stock Price Prediction with LSTM

This project demonstrates how to train an LSTM model to predict stock prices using historical data. The model is trained on Google Colab and deployed using AWS SageMaker.

---

## 📁 Project Structure

```plaintext
train_model.ipynb        # Train LSTM in Google Colab
lstm_predictor/
├── predict.py           # AWS-ready prediction script
├── utils.py             # Helper functions
├── requirements.txt     # Dependencies for SageMaker
├── config.yaml          # S3 paths (optional)
```

---

## 📍 Instructions

---

### 1. Train on Google Colab

Use `train_model.ipynb`

Save your model with:

```python
model.save("lstm_model.h5")
```

Upload to S3:

```bash
aws s3 cp lstm_model.h5 s3://your-bucket-name/models/
```

---

### 2. Deploy on AWS SageMaker

Upload the `lstm_predictor/` folder to your SageMaker instance

Install dependencies:

```bash
pip install -r requirements.txt
```

Run predictions:

```bash
python predict.py
```

---

### 3. Optional: Serve via Flask or API Gateway

You can turn `predict.py` into a REST API using **Flask** or **FastAPI**, and deploy it using one of the following:

#### Option A: Amazon EC2

Launch an EC2 instance  
Host your Flask/FastAPI app using `gunicorn` or `uvicorn`

#### Option B: AWS Lambda + API Gateway

Package your model and inference logic  
Use **AWS SAM** or **Serverless Framework** to deploy

#### Option C: SageMaker Hosted Endpoints

Refactor your code into a `Predictor` class  
Deploy using `sagemaker.Model.deploy()` with `boto3` or the `sagemaker` SDK

---
