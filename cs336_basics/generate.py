from cs336_basics.model.softmax import SoftMax
from cs336_basics.tokenizer.bpe_tokenizer import BPETokenizer
from cs336_basics.model.transformer import TransformerLM
import math
import torch
import yaml
class Generate():
    def __init__(self, 
                 checkpoint_path, 
                 training_config_path, 
                 vocab_path,
                 merges_path,
                 special_tokens=None,
                 device=None):
        # load model
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        if special_tokens is None:
            special_tokens = ["<|endoftext|>"]
        if "<|endoftext|>" not in special_tokens:
            raise ValueError("special_tokens must include <|endoftext|>")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        with open(training_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        self.context_length = config["model"]["context_length"]
        if self.context_length < 1:
            raise ValueError("context_length must be positive")
        self.model = TransformerLM(
            vocab_size=config["model"]["vocab_size"],
            context_length=config["model"]["context_length"],
            d_model=config["model"]["d_model"],
            num_layers=config["model"]["num_layers"],
            num_heads=config["model"]["num_heads"],
            d_ff=config["model"]["d_ff"],
            rope_theta=config["model"]["rope_theta"],
            device=self.device
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        # tokenizer
        
        self.tokenizer = BPETokenizer.from_files(vocab_filepath=vocab_path,
                                            merges_filepath=merges_path,
                                            special_tokens=special_tokens
                                            )
        # softmax 
        self.softmax = SoftMax(dim=-1)
        # 结束
        self.end_token_id = self.tokenizer.encode("<|endoftext|>")[0]
        if self.end_token_id >= config["model"]["vocab_size"]:
            raise ValueError("end-of-text token ID exceeds model vocabulary size")
    def sample_next_token(self,
                prompts_token: torch.Tensor,
                temperature: float,
                top_p: float,
                 ):

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1")
        logits = self.model(prompts_token)[:, -1, :]
        logits_softmax = self.softmax(logits / temperature)
        values, indices = torch.sort(logits_softmax, dim=-1, descending=True)

        cumulative_probs = torch.cumsum(values, dim=-1)

        mask = cumulative_probs >= top_p
        shifted = torch.empty_like(mask)
        shifted[:, 0] = False
        shifted[:, 1:] = mask[:, :-1]
        values = values * ~shifted
        select = torch.multinomial(values, num_samples=1,)
        token_id = torch.gather(indices, dim=-1, index=select)
        return token_id
    
    @torch.inference_mode()
    def generate(
            self,
            prompts: str,
            max_new_tokens: int,
            temperature: float,
            top_p: float,      
    ):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1")
        new_tokens = torch.empty((1, 0), dtype=torch.long, device=self.device)
        prompts_token = self.tokenizer.encode(prompts)
        if not prompts_token:
            raise ValueError("prompt must encode to at least one token")
        prompts_token = torch.tensor(prompts_token, dtype=torch.long, device=self.device)
        prompts_token = prompts_token.unsqueeze(0)
        while new_tokens.shape[1] < max_new_tokens:
           
            context = prompts_token[:, -self.context_length:]
            new_token = self.sample_next_token(prompts_token=context, temperature=temperature, top_p=top_p)
            if new_token == self.end_token_id:
                break
            new_tokens = torch.cat((new_tokens, new_token), dim=-1)

            prompts_token = torch.cat((prompts_token, new_token), dim=-1)
        return self.tokenizer.decode(new_tokens[0].tolist())
        