import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
#import tensorflow as tf
#import keras
print(f"NumPy版本: {np.__version__}")
#print(f"TensorFlow版本: {tf.__version__}")
#print(f"keras版本: {keras.__version__}")
#print(f"GPU可用: {len(tf.config.list_physical_devices('GPU')) > 0}")
import os
import sys

os.environ['PATH'] = r'D:\Code\Anaconda\envs\lisnny\Library\bin;' + os.environ['PATH']
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")