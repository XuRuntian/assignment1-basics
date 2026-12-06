from collections.abc import Iterable, Iterator
# from cs336_basics.tokenizer.train import *
import json
import logging
import regex as re
class BPETokenizer():
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_token: list[str] | None =None):
        self.vocab = vocab
        self.merges = merges
        self.spcial_token = special_token
        self.vocab_trun = {v: k for k, v in self.vocab.items()}
        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None =None):
        with open(vocab_filepath, encoding="utf-8") as f:
            content = json.load(f)
        with open(merges_filepath, encoding="utf-8") as f:
            lines = f.readlines()
        hex_format = bool(lines and lines[0].strip() == "# cs336-bpe-hex-v1")
        if hex_format:
            vocab = {token_id: bytes.fromhex(token) for token, token_id in content.items()}
        else:
            vocab = {token_id: token.encode("utf-8") for token, token_id in content.items()}
        for token in special_tokens or []:
            encoded = token.encode("utf-8")
            if encoded not in vocab.values():
                vocab[max(vocab, default=-1) + 1] = encoded
        merges = []
        for line in lines:
            line = line.strip()
            if not line or (hex_format and line == "# cs336-bpe-hex-v1"):
                continue
            tokens = line.split()
            if len(tokens) != 2:
                raise ValueError(f"Invalid BPE merge line: {line!r}")
            if hex_format:
                merges.append((bytes.fromhex(tokens[0]), bytes.fromhex(tokens[1])))
            else:
                merges.append((tokens[0].encode("utf-8"), tokens[1].encode("utf-8")))

        return cls(vocab, merges, special_tokens)
            
    def encode(self, text: str) -> list[int]:
        text_split_vocabulary_bytes = [] # [[b'a',b'v'],[b'c']]
        merged_vocabulary = []
        if self.spcial_token:
            pattern = "("+ "|".join(re.escape(token) for token in sorted(self.spcial_token, key=len, reverse=True)) + ")" #正则表达组捕获
            parts = re.split(pattern, text)
        else:
            parts = [text]
            self.spcial_token = []
        ids = []
        # 分割为每个词语
        for part in parts:
            if part in self.spcial_token:
                text_split_vocabulary_bytes.extend([part.encode('utf-8')]) # 特殊token作为整体送入
                continue
            matches = re.finditer(self.PAT, part)
            text_split_vocabulary_bytes.extend(vocabulary.group().encode('utf-8') for vocabulary in matches)
                
        for i in range(len(text_split_vocabulary_bytes)):
            vocabulary = text_split_vocabulary_bytes[i] 
            if vocabulary.decode('utf-8') in self.spcial_token:
                text_split_vocabulary_bytes[i] = [vocabulary]
                continue
            text_split_vocabulary_bytes[i] = []
            for j in range(len(vocabulary)):
                text_split_vocabulary_bytes[i].append(vocabulary[j:j+1])
        
        merged_vocabulary = []
        for vocabulary in text_split_vocabulary_bytes:
            while len(vocabulary) > 1:
                pairs = []
                for i in range(len(vocabulary) - 1):
                    pairs.append((vocabulary[i], vocabulary[i+1]))
                # 合并
                for merge in self.merges:
                    if merge in pairs:
                        index = pairs.index(merge)
                        vocabulary[index:index+2] = [vocabulary[index] + vocabulary[index+1]] #合并为一个byte元素放入，而不是数值相加
                        break
                else:
                    break
            merged_vocabulary.extend(token for token in vocabulary)

        # token化
        for vocabulary in merged_vocabulary:
            if vocabulary in self.vocab_trun:
                ids.append(self.vocab_trun[vocabulary])
            else:
                logging.getLogger(__name__).warning("Token missing from vocabulary: %r", vocabulary)

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for iter in iterable:
            tokens =  self.encode(iter)
            for token in tokens:
                yield token


    def decode(self, ids: list[int]) -> str:
        text_encode = b""
        for id in ids:
            text_encode += self.vocab[id]

        return text_encode.decode('utf-8', errors="replace")
