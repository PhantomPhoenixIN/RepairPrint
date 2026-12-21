"""Exact set-Jaccard candidate filtering for near-duplicate public sources."""
from collections import Counter, defaultdict
from math import ceil

def shingle(tokens, width=5):
    return {tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)}

def near_pairs(documents, threshold=0.9):
    frequencies = Counter()
    for values in documents:
        frequencies.update(values)
    index = defaultdict(list)
    for i, values in enumerate(documents):
        size = len(values)
        if size == 0:
            continue
        ordered = sorted(values, key=lambda key: (frequencies[key], key))
        prefix = ordered[:size - ceil(threshold * size) + 1]
        candidates = set()
        for key in prefix:
            candidates.update(index[key])
            index[key].append(i)
        for j in sorted(candidates):
            other = documents[j]
            if min(size, len(other)) < threshold * max(size, len(other)):
                continue
            common = len(values & other)
            if common >= threshold * (size + len(other) - common):
                yield j, i
