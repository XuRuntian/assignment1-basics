from cs336_basics.model.softmax import SoftMax
from cs336_basics.model.transformer import TransformerLM
import torch
import yaml
class Generate():
    def __init__(self, checkpoint_path, training_config_path, device=None):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        with open(training_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.model = TransformerLM(
            vocab_size=config["model"]["vocab_size"],
            context_length=config["model"]["context_length"],
            d_model=config["model"]["d_model"],
            num_layers=config["model"]["num_layers"],
            num_heads=config["model"]["num_heads"],
            d_ff=config["model"]["d_ff"],
            rope_theta=config["model"]["rope_theta"],
            device=device
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def decode(self, prompts: list[int], max_generate_length: int, temperature: float, top_p: float):
        pass
