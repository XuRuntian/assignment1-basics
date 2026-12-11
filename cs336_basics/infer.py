import argparse
from pathlib import Path

from cs336_basics.generate import Generate


def main():
    parser = argparse.ArgumentParser(description="Generate text from a trained Transformer model.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the model checkpoint")
    parser.add_argument("--config", type=Path, required=True, help="Path to the training configuration")
    parser.add_argument("--vocab", type=Path, required=True, help="Path to the tokenizer vocabulary")
    parser.add_argument("--merges", type=Path, required=True, help="Path to the tokenizer merges")
    parser.add_argument("--prompt", required=True, help="Starting text")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default=None, help="Device, for example cpu or cuda")
    parser.add_argument(
        "--special-token", action="append", default=None,
        help="Special token used during training; specify once per token",
    )
    args = parser.parse_args()

    generator = Generate(
        checkpoint_path=args.checkpoint,
        training_config_path=args.config,
        vocab_path=args.vocab,
        merges_path=args.merges,
        special_tokens=args.special_token,
        device=args.device,
    )
    continuation = generator.generate(
        prompts=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(args.prompt + continuation)


if __name__ == "__main__":
    main()
