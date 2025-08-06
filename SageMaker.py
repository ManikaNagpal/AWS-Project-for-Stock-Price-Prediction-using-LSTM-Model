import sagemaker
from sagemaker.tensorflow.model import TensorFlowModel

role = sagemaker.get_execution_role()

model = TensorFlowModel(model_data='s3://your-bucket-name/models/lstm/lstm_predictor_deploy.tar.gz',
                        role=role,
                        entry_point='inference.py',
                        framework_version='2.11',
                        source_dir='.',
                        py_version='py39')

predictor = model.deploy(initial_instance_count=1,
                         instance_type='ml.m5.large')
