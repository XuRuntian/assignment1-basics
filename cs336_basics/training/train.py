from .data_loader import TokenBatchSampler
from .losses import CrossEntropyLoss
from cs336_basics.model.transformer import TransformerLM
from .optimizer import AdamW
from .gradient_clipping import GradClip
from .learning_rate_schedule import LrCosSchedule
from .checkpoint import load_checkpoint, save_checkpoint
import numpy as np
import torch
import os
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
        self.log_interval = config["training"].get("log_interval", 10)
        self.validation_interval = config["training"].get("validation_interval", 100)
        if self.log_interval < 1 or self.validation_interval < 1:
            raise ValueError("log_interval and validation_interval must be positive")
        self.validation_batches = config["training"].get("validation_batches", 10)
        self.validation_seed = config["training"].get("validation_seed", 42)
        if self.validation_batches < 1:
            raise ValueError("validation_batches must be positive")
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
        self.optimizer_eps = config["optimizer"]["optimizer_eps"]
        self.grad_clip_eps = config["optimizer"]["grad_clip_eps"]

        self.max_l2_norm = config["training"]["max_l2_norm"]
        self.dir_save_checkpoint = config["checkpoint"]["save_dir"]
        self.checkpoint_interval = config["checkpoint"]["checkpoint_interval"]
        self.keep_last = config["checkpoint"].get("keep_last", 3)
        if type(self.keep_last) is not int or self.keep_last < 1:
            raise ValueError("checkpoint.keep_last must be a positive integer")
        self.load_dir = config["checkpoint"]["load_dir"]
        self.resume = False
        self.resume_step = 0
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
                                eps=self.optimizer_eps,
                                )

        
        self.clip = GradClip(max_l2_norm=self.max_l2_norm, eps=self.grad_clip_eps)
        self.cross_entropyloss = CrossEntropyLoss()
        
        if self.load_dir is not None:
            self.resume_step = load_checkpoint(src=self.load_dir, model=self.model, optimizer=self.opt, sampler=self.data_loader)
            self.resume = True
        self.dataset = np.load(config["data"]["training_data_dir"], mmap_mode="r")
        self.validation_data = np.load(config["data"]["validation_data_dir"], mmap_mode="r")

    def save_training_checkpoint(self, step):
        root = Path(self.dir_save_checkpoint)
        checkpoint = root / str(step) / "checkpoint.pt"
        temporary = checkpoint.with_name("checkpoint.tmp")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model=self.model, optimizer=self.opt, iteration=step, out=temporary, sampler=self.data_loader)
        os.replace(temporary, checkpoint)
        logger.info("step=%d checkpoint=%s", step, checkpoint)

        candidates = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()
                      and p.name.isascii() and p.name.isdecimal()
                      and (p / "checkpoint.pt").is_file() and not (p / "checkpoint.pt").is_symlink()]
        candidates.sort(key=lambda p: int(p.name), reverse=True)
        retained = {checkpoint.parent, *[p for p in candidates if p != checkpoint.parent][:self.keep_last - 1]}
        for directory in candidates:
            if directory not in retained:
                (directory / "checkpoint.pt").unlink()
                try:
                    directory.rmdir()
                except OSError:
                    pass
                logger.info("Removed old checkpoint: %s", directory / "checkpoint.pt")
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
        l2_norm = self.clip.gradient_clipping(self.model.parameters())

        # 6. 更新参数
        self.opt.step()

        return loss, l2_norm

    def train_loop(self,):
        # 训练循环
        if self.resume_step < self.steps:
            for step in range(self.resume_step, self.steps):
                
                lr = self.lr_schedule.get_lr(step)
                for group in self.opt.param_groups:
                    group["lr"] = lr
                self.model.train()
                loss, l2_norm = self.train_step()
                if (step + 1) % self.log_interval == 0:
                    logger.info("step=%d train_loss=%.6f learning_rate=%.8g l2_norm=%.8g", step + 1, loss.item(), lr, l2_norm)
                
                if (step + 1) % self.validation_interval == 0:
                    self.model.eval()        # 评估模式：不再随机丢弃

                    validation_sampler = TokenBatchSampler(
                        batch_size=self.batch_size, context_length=self.context_length,
                        device=self.device, seed=self.validation_seed,
                    )
                    validation_total = 0.0
                    with torch.no_grad():
                        for _ in range(self.validation_batches):
                            inputs, targets = validation_sampler.get_batch(self.validation_data)
                            out = self.model(inputs)
                            validation_total += self.cross_entropyloss(out, targets).item()
                    loss_validation = validation_total / self.validation_batches
                    logger.info("step=%d validation_loss=%.6f", step + 1, loss_validation)
                # 保存checkpoint
                if (step + 1) % self.checkpoint_interval == 0:
                    self.save_training_checkpoint(step + 1)

            if self.steps > 0  and self.steps % self.checkpoint_interval != 0:
                self.save_training_checkpoint(self.steps)
        
        elif  self.resume_step == self.steps:
            logger.info("训练已完成：checkpoint 步数=%d，目标总步数=%d，无需继续训练", self.resume_step, self.steps)
            return 
        elif self.resume_step > self.steps:
            raise ValueError(
                f"checkpoint 步数={self.resume_step} 超过目标总步数={self.steps}，请检查训练配置"
            )
