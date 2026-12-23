import pickle
import numpy as np
import os, random, datetime
from tqdm import tqdm
import warnings
from time import time
warnings.simplefilter('ignore')
import dgl

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import *
from evaluate import *
from dataset import *


gpus = list(range(torch.cuda.device_count()))
print("Available GPUs", gpus)

NN_config = {
    'model_class': 'GraphSAGE',
    'hidden_dim': 768,
    'feature_dim':116,
    'dropout': 0.2,
    'weight_decay': 1e-5,
    'lr': 2e-4,
    'obj_max': 1,   # optimization object: max is better
    'epochs': 30,
    'patience': 5,
    'batch_size': 20, 
    'model_strcutute':'',
    'config_s':''
}

def Seed_everything(seed=2022):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def Write_log(logFile,text,isPrint=True):
    if isPrint:
        print(text)
    logFile.write(text)
    logFile.write('\n')

