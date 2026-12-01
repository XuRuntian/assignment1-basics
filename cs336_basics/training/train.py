from .data_loader import TokenBatchSampler
from .losses import CrossEntropyLoss
from cs336_basics.model.transformer import TransformerLM
from .optimizer import AdamW
from .gradient_clipping import GradClip
import numpy as np
batch_size = 1
context_length = 1
vocab_size = 1
d_model = 1
num_layers = 1
num_heads = 1 
d_ff = 1 
rope_theta = 1

lr = 0.01
weight_decay = 0.01
betas = (0.1, 0.1)
eps = 1e-8
max_l2_norm = 100
data_loader = TokenBatchSampler(batch_size=batch_size, context_length=context_length)
model = TransformerLM(vocab_size=vocab_size,
                      context_length=context_length,
                      d_model=d_model,
                      num_layers=num_layers,
                      num_heads=num_heads,
                      d_ff=d_ff,
                      rope_theta=rope_theta  
                      )
opt = AdamW(params=model.parameters(),lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
clip = GradClip(max_l2_norm=max_l2_norm, eps=eps)
cross_entropyloss = CrossEntropyLoss()

dataset = np.load("xxxx", mmap_mode="r")
def train_step(dataset, ):
    opt.zero_grad()
    # 1. 准备数据
    
    batch = data_loader.get_batch(dataset=dataset)
    inputs = batch[0]
    targets = batch[1]
    # 2. 前向传播
    out = model(inputs)

    # 3. loss
    loss = cross_entropyloss(out, targets)
    
    # 4. 反向传播
    loss.backward()
    
    #5. 梯度裁剪
    clip.gradient_clipping(model.parameters())

    # 6. 更新参数
    opt.step()

    return loss

def train_loop(steps):
    for i in range(steps):
        train_step(dataset=dataset)