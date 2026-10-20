"""Node features that depend only on the k-mer string.

The same k-mer gets the same vector in every sample. Sample composition
belongs on the edge weights, not here.
"""
import functools
from collections import Counter
from enum import IntEnum

import numpy as np

# Place-value order for kmer_to_index. A is 0, C is 1, G is 2, T is 3.
DNA_ALPHABET = ("A", "C", "G", "T")
DNA5_ALPHABET = ("A", "C", "G", "T", "N")
_BASE4 = {base: i for i, base in enumerate(DNA_ALPHABET)}
_BASE5 = {base: i for i, base in enumerate(DNA5_ALPHABET)}
ROPE_DIM = 32


class EmbeddingMethod(IntEnum):
    SUBKMER = 0
    SUBKMER_POS = 1
    ROPE = 2


def kmer_to_index(kmer: str, skip_N: bool = True) -> int:
    """Map a k-mer to its base-4 index, or base-5 when N is kept."""
    table = _BASE4 if skip_N else _BASE5
    radix = 4 if skip_N else 5
    index = 0
    for char in kmer:
        index = radix * index + table[char]
    return index


def _vector_size(subkmer_len: int, skip_N: bool) -> int:
    radix = 4 if skip_N else 5
    return radix ** subkmer_len


def subkmer_frequencies_in_kmer(kmer: str, subkmer_len: int, skip_N: bool = True,
                                normalize: bool = True) -> np.ndarray:
    """Count of each sub-k-mer. Order inside the k-mer is discarded."""
    n_windows = len(kmer) - subkmer_len + 1
    counts = Counter(kmer[i:i + subkmer_len] for i in range(max(n_windows, 0)))
    frequencies = np.zeros(_vector_size(subkmer_len, skip_N), dtype=np.float32)
    for subkmer, count in counts.items():
        frequencies[kmer_to_index(subkmer, skip_N=skip_N)] = count
    if normalize and n_windows:
        frequencies = frequencies / n_windows
    return frequencies


def subkmer_frequencies_in_kmer_positional(kmer: str, subkmer_len: int, skip_N: bool = True,
                                           normalize: bool = False) -> np.ndarray:
    """Sub-k-mer counts multiplied by 1-based start offset.

    Repeated sub-k-mers still land in one bin, so this is not RoPE.
    """
    frequencies = np.zeros(_vector_size(subkmer_len, skip_N), dtype=np.float32)
    n_windows = len(kmer) - subkmer_len + 1
    for i in range(max(n_windows, 0)):
        subkmer = kmer[i:i + subkmer_len]
        frequencies[kmer_to_index(subkmer, skip_N=skip_N)] += (i + 1)
    if normalize:
        norm = np.linalg.norm(frequencies)
        if norm:
            frequencies = frequencies / norm
    return frequencies


def _base_table(dim: int) -> np.ndarray:
    # One-hot in the leading coordinates. The remaining dims give RoPE pairs room to rotate.
    table = np.zeros((len(DNA5_ALPHABET), dim), dtype=np.float32)
    for i in range(len(DNA5_ALPHABET)):
        table[i, i] = 1.0
    return table


def rope_kmer_embedding(kmer: str, subkmer_len: int = 2, skip_N: bool = True,
                        normalize: bool = True, dim: int = ROPE_DIM) -> np.ndarray:
    """Sum of per-base vectors rotated by their offset inside the k-mer.

    subkmer_len is accepted so the graph builder can pass the same arguments
    it passes to the frequency features. RoPE is applied to bases, not sub-k-mers.
    """
    if dim % 2:
        raise ValueError(f"RoPE dim must be even, got {dim}")
    table = _base_table(dim)
    inv_freq = 1.0 / (10000 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    out = np.zeros(dim, dtype=np.float32)
    for pos, base in enumerate(kmer):
        if skip_N and base == "N":
            continue
        vec = table[_BASE5[base]].copy()
        angles = pos * inv_freq
        x1 = vec[0::2]
        x2 = vec[1::2]
        cos = np.cos(angles)
        sin = np.sin(angles)
        vec[0::2] = x1 * cos - x2 * sin
        vec[1::2] = x1 * sin + x2 * cos
        out += vec
    if normalize:
        norm = np.linalg.norm(out)
        if norm:
            out = out / norm
    return out


def node_feature_method_selector(method_name: str, *args, **kwargs):
    methods = {
        "subkmer_freq": subkmer_frequencies_in_kmer,
        "subkmer_freq_positional": subkmer_frequencies_in_kmer_positional,
        "rope": rope_kmer_embedding,
    }
    picked = methods.get(method_name, subkmer_frequencies_in_kmer)
    return functools.partial(picked, *args, **kwargs)


def get_k_mer_embedding(k_mer: str, method: str | None = None, *args, **kwargs) -> np.ndarray:
    if method is None:
        method = "subkmer_freq"
    return node_feature_method_selector(method, *args, **kwargs)(k_mer)
