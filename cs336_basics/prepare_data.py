import argparse
import json
import logging
from pathlib import Path
import numpy as np

from cs336_basics.tokenizer.bpe_tokenizer import BPETokenizer

def main():

    parser = argparse.ArgumentParser(description="encoder text")
    parser.add_argument("--vocab_path", type=Path, help="Path to vocab path", required=True)
    parser.add_argument("--merges_path", type=Path, required=True)
    parser.add_argument("--input_path", type=Path, help="Path to the training text file", required=True)
    parser.add_argument("--output_path", type=Path, help="Path to the save token file", required=True)

    args = parser.parse_args()


    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    special_tokens = ["<|endoftext|>"] #这里写死
    log.info("prepare data: vocab_path=%s merges_path=%s", args.vocab_path, args.merges_path)

    tokenizer = BPETokenizer.from_files(vocab_filepath=args.vocab_path,merges_filepath=args.merges_path,special_tokens=special_tokens,)

    with open(args.input_path, encoding='utf-8') as f:
        token_ids = list(tokenizer.encode_iterable(f))
    
    tokens = np.asanyarray(token_ids, dtype=np.int64)
    if tokens.size and (tokens.min() < 0 or tokens.max() > np.iinfo(np.uint16).max):
        raise ValueError("token ID 超出 uint16 范围")
    
    np.save(args.output_path, tokens.astype(np.uint16))

if __name__ == "__main__":
    main()