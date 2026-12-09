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
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class Training():
    def __init__(self, config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = config["training"]["batch_size"]
        self.context_length = config["model"]["context_length"]
        self.vocab_size = config["model"]["vocab_size"]
        self.d_model = config["model"]["d_model"]
        self.num_layers = config["model"]["num_layers"]
        self.num_heads = config["model"]["num_heads"]
        self.d_ff = config["model"]["d_ff"]
        self.rope_theta = config["model"]["rope_theta"]
        self.steps = config["training"]["steps"]
        self.max_learning_rate = config["scheduler"]["max_learning_rate"]
        self.min_learning_rate = config["scheduler"]["min_learning_rate"]
        self.warmup_iters = config["scheduler"]["warmup_iters"]
        self.cosine_cycle_iters = config["scheduler"]["cosine_cycle_iters"]
        self.lr_schedule = LrCosSchedule(max_learning_rate=self.max_learning_rate,
                   min_learning_rate=self.min_learning_rate,
                   warmup_iters=self.warmup_iters,
                   cosine_cycle_iters=self.cosine_cycle_iters)

        self.weight_decay = config["optimizer"]["weight_decay"]
        self.betas = config["optimizer"]["betas"]
        self.eps = config["optimizer"]["eps"]
        self.max_l2_norm = config["training"]["max_l2_norm"]
        self.dir_save_checkpoint = config["checkpoint"]["save_dir"]
        self.checkpoint_interval = config["checkpoint"]["checkpoint_interval"]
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
        

        self.dataset = np.load(config["data"]["training_data_dir"], mmap_mode="r")
        self.validation_data = np.load(config["data"]["validation_data_dir"], mmap_mode="r")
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

    def train_loop(self,):
        # 训练循环
        for step in range(self.steps):
            
            lr = self.lr_schedule.get_lr(step)
            for group in self.opt.param_groups:
                group["lr"] = lr
            self.model.train()
            loss = self.train_step()
            if (step + 1) % 10 == 0:
                logger.info("step=%d train_loss=%.6f learning_rate=%.8g", step + 1, loss.item(), lr)
            
            if (step + 1) % 100 == 0:
                self.model.eval()        # 评估模式：不再随机丢弃

                batch = self.data_loader.get_batch(self.validation_data)
                inputs = batch[0]
                targets = batch[1]
                # 2. 前向传播
                with torch.no_grad():
                    out = self.model(inputs)

                    # 3. loss
                    loss_validation = self.cross_entropyloss(out, targets)
                    logger.info("step=%d validation_loss=%.6f", step + 1, loss_validation.item())
            # 保存checkpoint
            if (step + 1) % self.checkpoint_interval == 0:
                save_checkpoint(model=self.model, optimizer=self.opt, iteration=step + 1, out=self.dir_save_checkpoint)
                logger.info("step=%d checkpoint=%s", step + 1, self.dir_save_checkpoint)
        if self.steps > 0  and self.steps % self.checkpoint_interval != 0:        
            save_checkpoint(model=self.model, optimizer=self.opt, iteration=self.steps, out=self.dir_save_checkpoint)
            logger.info("step=%d checkpoint=%s", self.steps, self.dir_save_checkpoint)
    
