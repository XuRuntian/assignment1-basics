from .data_loader import TokenBatchSampler
from .losses import CrossEntropyLoss
from cs336_basics.model.transformer import TransformerLM
from .optimizer import AdamW
from .gradient_clipping import GradClip
from .learning_rate_schedule import LrCosSchedule
import numpy as np

class Training():
    def __init__(self):
        batch_size = 1
        context_length = 1
        vocab_size = 1
        d_model = 1
        num_layers = 1
        num_heads = 1 
        d_ff = 1 
        rope_theta = 1

        max_learning_rate = 0.01
        min_learning_rate = 0.001
        warmup_iters = 100
        cosine_cycle_iters = 1000
        self.lr_schedule = LrCosSchedule(max_learning_rate=max_learning_rate,
                   min_learning_rate=min_learning_rate,
                   warmup_iters=warmup_iters,
                   cosine_cycle_iters=cosine_cycle_iters)

        weight_decay = 0.01
        betas = (0.1, 0.1)
        eps = 1e-8
        max_l2_norm = 100
        self.data_loader = TokenBatchSampler(batch_size=batch_size, context_length=context_length)
        self.model = TransformerLM(vocab_size=vocab_size,
                            context_length=context_length,
                            d_model=d_model,
                            num_layers=num_layers,
                            num_heads=num_heads,
                            d_ff=d_ff,
                            rope_theta=rope_theta  
                            )
        self.opt = AdamW(params=model.parameters(),lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
        self.clip = GradClip(max_l2_norm=max_l2_norm, eps=eps)
        self.cross_entropyloss = CrossEntropyLoss()

        self.dataset = np.load("xxxx", mmap_mode="r")
    def train_step(self, dataset, ):
        self.opt.zero_grad()
        # 1. 准备数据
        
        batch = self.data_loader.get_batch(dataset=dataset)
        inputs = batch[0]
        targets = batch[1]
        # 2. 前向传播
        out = self.model(inputs)

        # 3. loss
        loss = self.cross_entropyloss(out, targets)
        
        # 4. 反向传播
        loss.backward()
        
        #5. 梯度裁剪
        self.clip.gradient_clipping(self.model.parameters())

        # 6. 更新参数
        self.opt.step()

        return loss

    def train_loop(self, steps, dataset):
        # 训练循环
        for i in range(steps):

            loss = self.train_step(dataset=dataset)
            print(f"loss={loss}")

        