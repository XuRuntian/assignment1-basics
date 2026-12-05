from .data_loader import TokenBatchSampler
from .losses import CrossEntropyLoss
from cs336_basics.model.transformer import TransformerLM
from .optimizer import AdamW
from .gradient_clipping import GradClip
from .learning_rate_schedule import LrCosSchedule
from .checkpoint import load_checkpoint, save_checkpoint
import numpy as np
import torch
import yaml

class Training():
    def __init__(self,
                 device, 
                 batch_size,
                 context_length,
                 vocab_size,
                 d_model,
                 num_layers,
                 d_ff,
                 rope_theta,
                 max_learning_rate,
                 min_learning_rate,
                 warmup_iters,
                 cosine_cycle_iters,
                 weight_decay,
                 betas,
                 eps,
                 dir_save_checkpoint,
                 training_data_dir,
                 validation_data_dir
                 ):
        with open("training_config.yaml", "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = 1
        self.context_length = 1
        self.vocab_size = 1
        self.d_model = 1
        self.num_layers = 1
        self.num_heads = 1 
        self.d_ff = 1 
        self.rope_theta = 1

        self.max_learning_rate = 0.01
        self.min_learning_rate = 0.001
        self.warmup_iters = 100
        self.cosine_cycle_iters = 1000

        self.lr_schedule = LrCosSchedule(max_learning_rate=self.max_learning_rate,
                   min_learning_rate=self.min_learning_rate,
                   warmup_iters=self.warmup_iters,
                   cosine_cycle_iters=self.cosine_cycle_iters)

        self.weight_decay = 0.01
        self.betas = (0.1, 0.1)
        self.eps = 1e-8
        self.max_l2_norm = 100
        self.dir_save_checkpoint = ""
        self.data_loader = TokenBatchSampler(batch_size=self.batch_size, 
                                             context_length=self.context_length, 
                                             device=self.device
                                             )
        


        self.model = TransformerLM(vocab_size=self.vocab_size,
                            context_length=self.context_length,
                            d_model=self.d_model,
                            num_layers=self.num_layers,
                            num_heads=self.num_heads,
                            d_ff=self.d_ff,
                            rope_theta=self.rope_theta,
                            device=self.device
                            )
        self.opt = AdamW(params=self.model.parameters(), 
                         lr=self.lr_schedule.get_lr(0), 
                         weight_decay=self.weight_decay, 
                         betas=self.betas, 
                         eps=self.eps,
                         )

        
        self.clip = GradClip(max_l2_norm=self.max_l2_norm, eps=self.eps)
        self.cross_entropyloss = CrossEntropyLoss()
        

        self.dataset = np.load("xxxx", mmap_mode="r")
        self.validation_data = np.load("xxxx", mmap_mode="r")
    def train_step(self,):
        self.opt.zero_grad()
        # 1. 准备数据
        
        batch = self.data_loader.get_batch(dataset=self.dataset)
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

    def train_loop(self, steps):
        # 训练循环
        for step in range(steps):
            
            lr = self.lr_schedule.get_lr(step)
            for group in self.opt.param_groups:
                group["lr"] = lr
            self.model.train()
            loss = self.train_step()
            if step > 0:
                if step % 10 == 0:
                    print(loss, lr)
                
                if step % 100 == 0:
                    self.model.eval()        # 评估模式：不再随机丢弃

                    batch = self.data_loader.get_batch(self.validation_data)
                    inputs = batch[0]
                    targets = batch[1]
                    # 2. 前向传播
                    with torch.no_grad():
                        out = self.model(inputs)

                        # 3. loss
                        loss_validation = self.cross_entropyloss(out, targets)
                        print(loss_validation)
                # 保存checkpoint
                if step % 1000 == 0:
                    save_checkpoint(model=self.model, optimizer=self.opt, iteration=step+1, out=self.dir_save_checkpoint)
                

        