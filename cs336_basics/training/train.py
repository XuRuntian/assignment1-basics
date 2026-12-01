from .data_loader import TokenBatchSampler
from .losses import CrossEntropyLoss
from cs336_basics.model.transformer import TransformerLM
import numpy as np
batch_size = 1
context_length = 1
vocab_size = 1
d_model = 1
num_layers = 1
num_heads = 1 
d_ff = 1 
rope_theta = 1

data_loader = TokenBatchSampler(batch_size=batch_size, context_length=context_length)
model = TransformerLM(vocab_size=vocab_size,
                      context_length=context_length,
                      d_model=d_model,
                      num_layers=num_layers,
                      num_heads=num_heads,
                      d_ff=d_ff,
                      rope_theta=rope_theta  
                      )
cross_entropyloss = CrossEntropyLoss()
dataset = np.load("xxxx", mmap_mode="r")
def train_step(dataset, ):
    # 1. 准备数据
    
    batch = data_loader.get_batch(dataset=dataset)
    # 2. 前向传播
    model.forward()
    