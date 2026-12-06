import argparse
import json
import logging
from pathlib import Path
import resource
import time

from cs336_basics.tokenizer.train import train_bpe


def main():
    parser = argparse.ArgumentParser(description="Train a TinyStories BPE tokenizer.")
    parser.add_argument("input_path", type=Path, help="Path to the training text file")
    parser.add_argument("--output-dir", type=Path, default=Path("tokenizer_output"))
    parser.add_argument("--vocab-size", type=int, default=10000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    special_tokens = ["<|endoftext|>"]
    log.info("Training BPE: input=%s target_vocab_size=%d", args.input_path, args.vocab_size)

    start = time.perf_counter()
    vocab, merges = train_bpe(
        input_path=args.input_path, vocab_size=args.vocab_size, special_token=special_tokens
    )
    elapsed = time.perf_counter() - start
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    longest = max(vocab.values(), key=len)

    vocab_path = args.output_dir / "vocab.json"
    merges_path = args.output_dir / "merges.txt"
    encoded_vocab = {token.hex(): token_id for token_id, token in vocab.items()}
    if len(encoded_vocab) != len(vocab):
        raise ValueError("Vocabulary contains duplicate byte sequences and cannot be serialized losslessly")
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump(encoded_vocab, f, ensure_ascii=False)
    with merges_path.open("w", encoding="utf-8") as f:
        f.write("# cs336-bpe-hex-v1\n")
        for left, right in merges:
            f.write(f"{left.hex()} {right.hex()}\n")

    log.info("Training time: %.3f seconds", elapsed)
    log.info("Process historical peak RSS: %.2f MiB (Linux; excludes child processes)", peak_kib / 1024)
    log.info("Vocabulary size: %d; merges: %d", len(vocab), len(merges))
    log.info("Longest token: %r (%d bytes)", longest, len(longest))
    log.info("Saved vocabulary and merges: %s, %s", vocab_path, merges_path)


if __name__ == "__main__":
    main()
