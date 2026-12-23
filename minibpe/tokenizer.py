"""Byte-level BPE. Ids 0..255 are raw bytes, every merge adds one id after that."""
import json
import re
from collections import Counter, defaultdict

# Text is cut into word-like chunks first so merges never cross a word boundary.
# It also lets training work on unique chunks with counts instead of the raw text,
# which is what makes 2000 merges on 50 KB fast.
CHUNK = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")


def chunks(text):
    return [m.group(0).encode("utf-8") for m in CHUNK.finditer(text)]


def merge_pair(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text, vocab_size):
    """Learn vocab_size - 256 merges. Returns a Tokenizer."""
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256")
    counts = Counter(chunks(text))
    words = [list(w) for w in counts]
    freqs = [counts[w] for w in counts]

    pair_counts = Counter()
    where = defaultdict(set)  # pair -> indexes of words that contain it
    for idx, w in enumerate(words):
        for pair in zip(w, w[1:]):
            pair_counts[pair] += freqs[idx]
            where[pair].add(idx)

    merges = []
    for new_id in range(256, vocab_size):
        if not pair_counts:
            break
        # highest count wins, ties go to the smallest pair so training is deterministic
        best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
        if pair_counts[best] < 1:
            break
        merges.append(best)
        for idx in list(where[best]):
            w = words[idx]
            for pair in zip(w, w[1:]):
                pair_counts[pair] -= freqs[idx]
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
            new_w = merge_pair(w, best, new_id)
            words[idx] = new_w
            for pair in zip(new_w, new_w[1:]):
                pair_counts[pair] += freqs[idx]
                where[pair].add(idx)
        where.pop(best, None)
        pair_counts.pop(best, None)
    return Tokenizer(merges)


class Tokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.cache = {}

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def encode_chunk(self, data):
        if data in self.cache:
            return self.cache[data]
        ids = list(data)
        while len(ids) >= 2:
            # apply the earliest-learned merge that is present
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, float("inf")))
            if pair not in self.rank:
                break
            ids = merge_pair(ids, pair, 256 + self.rank[pair])
        self.cache[data] = ids
        return ids

    def encode(self, text):
        ids = []
        for c in chunks(text):
            ids.extend(self.encode_chunk(c))
        return ids

    def decode(self, ids):
        data = b"".join(self.vocab[i] for i in ids)
        # a partial id list can cut a character in half, so don't crash on that
        return data.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["merges"])
