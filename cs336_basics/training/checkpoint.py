import torch
import os
import typing

def save_checkpoint(model:torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    iteration: int, 
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    sampler=None
                    ):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration
    }
    if sampler is not None:
        checkpoint["sampler_rng_state"] = sampler.rng.bit_generator.state
        checkpoint["torch_rng_state"] = torch.get_rng_state()
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(obj=checkpoint, f=out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    sampler=None
                    ):
    checkpoint = torch.load(f=src, map_location="gpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if sampler is not None and "sampler_rng_state" in checkpoint:
        sampler.rng.bit_generator.state = checkpoint["sampler_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    return checkpoint["iteration"]



        
        