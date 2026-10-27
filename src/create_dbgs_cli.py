import os
import re
import json
import pickle
import logging
import pathlib
import argparse
import functools
from collections import defaultdict
from collections.abc import Iterable, Sized
# from tqdm import tqdm # TODO: use correctly with multiprocessing
from multiprocessing import Pool

import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils.convert import from_networkx

import utils.utils as ut
from node_embedding_methods.sub_k_mer_freq import (
    DNA_ALPHABET,
    DNA5_ALPHABET,
    kmer_to_index,
    node_feature_method_selector,
)


logging.basicConfig(**ut.LOGGER_CONFIGURATION)
logger = logging.getLogger(__name__)

# Mate marker must sit immediately before the fastq extension: sample_1.fastq.gz.
# Names like sample_1_subsampled_20_percent.fastq stay single-end.
_FASTQ_EXTS = (".fastq.gz", ".fastq", ".fq.gz", ".fq")
_MATE_STEM = re.compile(r"^(?P<base>.+)_(?P<mate>[12])$")


# supported sample exts
# TODO: add more
SUPPORTED_SAMPLE_EXTS = ('.fastq', '.fastq.gz')

def get_args():
    """Get DBG construction args from the command line using argparse.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=pathlib.Path,
        help='directory with samples')
    parser.add_argument('-k', '--kmer_len', type=int, default=4,
        help='k-mer length to build the de Bruijn Graph')
    parser.add_argument('-s', '--subkmer_len', type=int, default=2,
        help='sub k-mer length to initialize node features')
    parser.add_argument('-N', '--skip_N',
        help='skip k-mers with padding nucleotide N', action='store_true')
    parser.add_argument('-n', '--normalization_method', choices=['source', 'sum', 'max'],
        help='edge weight normalization. source: each node outgoing weights sum to 1',
        default='source')
    parser.add_argument('-f', '--node_feature_method',
        choices=['subkmer_freq', 'subkmer_freq_positional', 'rope'],
        help='node feature initialization method', default='subkmer_freq')
    parser.add_argument('-m', '--normalize_node_features',
        help='normalize node features', action='store_true')
    parser.add_argument('--unitigs',
        help='collapse non-branching paths. Coverage sits on nodes; branch edges are binary',
        action='store_true')
    parser.add_argument('--min_count', type=int, default=1,
        help='drop k-mers counted fewer than this many times. 1 keeps every k-mer')
    parser.add_argument('--branches',
        help='keep unitigs of degree at least 3 and put the junction probability on those edges',
        action='store_true')
    parser.add_argument('-t', '--threads', type=int, default=4,
        help='number of threads to build graphs in parallel')
    parser.add_argument('-o', '--outdir', type=pathlib.Path,
        help='output directory to store DBGs')
    parser.add_argument('-v', '--verbose', 
        help='verbosity level', action='count', default=0) # TODO: add different levels of logging

    args = parser.parse_args()
    return args


# Function to generate k-mers from a sequence
def generate_kmers(sequence: str, k: int, skip_N: bool = True) -> list:
    if skip_N:
        return [sequence[i:i+k] for i in range(len(sequence) - k + 1) if 'N' not in sequence[i:i+k]]

    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]


# A=00, C=01, G=10, T=11. A 32-mer fills a 64-bit word; longer k stays on strings.
_BASE2 = {"A": 0, "C": 1, "G": 2, "T": 3}
_BASE_CHARS = "ACGT"


def _decode_kmer(code: int, k: int) -> str:
    chars = [""] * k
    for index in range(k - 1, -1, -1):
        chars[index] = _BASE_CHARS[code & 3]
        code >>= 2
    return "".join(chars)


def _mix64(key: int) -> int:
    """Deterministic 64-bit mix. Python's hash is salted, so it cannot be used here."""
    x = key & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


class _PackedCounts:
    """Open-addressed k-mer and edge counts.

    An occupied flag marks empty slots, so a real k-mer is never used as a sentinel.
    Capacity is a power of two and doubles past a load of about 0.7.
    """

    def __init__(self, capacity: int = 1024):
        self._init_nodes(capacity)
        self._init_edges(capacity)

    def _init_nodes(self, capacity: int) -> None:
        self.node_cap = capacity
        self.node_mask = capacity - 1
        self.node_limit = int(capacity * 0.7)
        self.n_nodes = 0
        self.node_keys = np.zeros(capacity, dtype=np.uint64)
        self.node_counts = np.zeros(capacity, dtype=np.uint32)
        self.indeg = np.zeros(capacity, dtype=np.uint32)
        self.outdeg = np.zeros(capacity, dtype=np.uint32)
        self.node_occ = np.zeros(capacity, dtype=np.uint8)

    def _init_edges(self, capacity: int) -> None:
        self.edge_cap = capacity
        self.edge_mask = capacity - 1
        self.edge_limit = int(capacity * 0.7)
        self.n_edges = 0
        self.edge_src = np.zeros(capacity, dtype=np.uint64)
        self.edge_dst = np.zeros(capacity, dtype=np.uint64)
        self.edge_count = np.zeros(capacity, dtype=np.uint32)
        self.edge_occ = np.zeros(capacity, dtype=np.uint8)

    def _probe(self, occ, keys, key_u: np.uint64, start: int, mask: int):
        i = start
        for _ in range(len(occ)):
            if not occ[i]:
                return i, False
            if keys[i] == key_u:
                return i, True
            i = (i + 1) & mask
        raise RuntimeError("hash table is full")

    def add_node(self, key: int) -> None:
        key_u = np.uint64(key)
        slot, found = self._probe(
            self.node_occ, self.node_keys, key_u, _mix64(key) & self.node_mask, self.node_mask)
        if found:
            self.node_counts[slot] += 1
            return
        if self.n_nodes + 1 > self.node_limit:
            self._grow_nodes()
            slot, found = self._probe(
                self.node_occ, self.node_keys, key_u, _mix64(key) & self.node_mask, self.node_mask)
            if found:
                self.node_counts[slot] += 1
                return
        self.node_occ[slot] = 1
        self.node_keys[slot] = key_u
        self.node_counts[slot] = 1
        self.n_nodes += 1

    def _grow_nodes(self) -> None:
        old_occ = self.node_occ
        old_keys = self.node_keys
        old_counts = self.node_counts
        old_in = self.indeg
        old_out = self.outdeg
        self._init_nodes(self.node_cap * 2)
        for i in range(len(old_occ)):
            if not old_occ[i]:
                continue
            slot, _ = self._probe(
                self.node_occ, self.node_keys, old_keys[i],
                _mix64(int(old_keys[i])) & self.node_mask, self.node_mask)
            self.node_occ[slot] = 1
            self.node_keys[slot] = old_keys[i]
            self.node_counts[slot] = old_counts[i]
            self.indeg[slot] = old_in[i]
            self.outdeg[slot] = old_out[i]
            self.n_nodes += 1

    def find_node(self, key: int):
        key_u = np.uint64(key)
        slot, found = self._probe(
            self.node_occ, self.node_keys, key_u, _mix64(key) & self.node_mask, self.node_mask)
        return slot if found else None

    def add_edge(self, src: int, dst: int) -> None:
        mixed = _mix64(src ^ (_mix64(dst) + 0x9E3779B97F4A7C15))
        src_u = np.uint64(src)
        dst_u = np.uint64(dst)
        slot, found = self._probe_edge(mixed & self.edge_mask, src_u, dst_u)
        if found:
            self.edge_count[slot] += 1
            return
        if self.n_edges + 1 > self.edge_limit:
            self._grow_edges()
            slot, found = self._probe_edge(mixed & self.edge_mask, src_u, dst_u)
            if found:
                self.edge_count[slot] += 1
                return
        self.edge_occ[slot] = 1
        self.edge_src[slot] = src_u
        self.edge_dst[slot] = dst_u
        self.edge_count[slot] = 1
        self.n_edges += 1
        src_slot = self.find_node(src)
        dst_slot = self.find_node(dst)
        self.outdeg[src_slot] += 1
        self.indeg[dst_slot] += 1

    def _probe_edge(self, start: int, src_u: np.uint64, dst_u: np.uint64):
        i = start
        occ = self.edge_occ
        srcs = self.edge_src
        dsts = self.edge_dst
        mask = self.edge_mask
        for _ in range(len(occ)):
            if not occ[i]:
                return i, False
            if srcs[i] == src_u and dsts[i] == dst_u:
                return i, True
            i = (i + 1) & mask
        raise RuntimeError("edge table is full")

    def _grow_edges(self) -> None:
        old_occ = self.edge_occ
        old_src = self.edge_src
        old_dst = self.edge_dst
        old_count = self.edge_count
        self._init_edges(self.edge_cap * 2)
        for i in range(len(old_occ)):
            if not old_occ[i]:
                continue
            mixed = _mix64(int(old_src[i]) ^ (_mix64(int(old_dst[i])) + 0x9E3779B97F4A7C15))
            slot, _ = self._probe_edge(mixed & self.edge_mask, old_src[i], old_dst[i])
            self.edge_occ[slot] = 1
            self.edge_src[slot] = old_src[i]
            self.edge_dst[slot] = old_dst[i]
            self.edge_count[slot] = old_count[i]
            self.n_edges += 1

    def sorted_keys(self) -> list[int]:
        keys = np.sort(self.node_keys[self.node_occ != 0])
        return [int(key) for key in keys]

    def iter_weights(self, normalization_method: str):
        """Yield source, destination, and the normalized edge weight."""
        mask = self.edge_occ != 0
        if not np.any(mask):
            return
        src = self.edge_src[mask]
        dst = self.edge_dst[mask]
        count = self.edge_count[mask].astype(np.float64)
        order = np.argsort(src, kind="stable")
        src = src[order]
        dst = dst[order]
        count = count[order]
        if normalization_method == "source":
            change = np.empty(len(src), dtype=bool)
            change[0] = True
            if len(src) > 1:
                change[1:] = src[1:] != src[:-1]
            starts = np.flatnonzero(change)
            ends = np.append(starts[1:], len(src))
            for start, end in zip(starts, ends):
                total = float(count[start:end].sum())
                for index in range(int(start), int(end)):
                    yield int(src[index]), int(dst[index]), (count[index] / total if total else 0.0)
            return
        if normalization_method == "sum":
            scale = float(count.sum())
        elif normalization_method == "max":
            scale = float(count.max())
        else:
            raise ValueError(f"Normalization method {normalization_method} is not recognized.")
        for index in range(len(src)):
            yield int(src[index]), int(dst[index]), count[index] / scale

    def drop_below(self, min_count: int) -> None:
        """Drop k-mers seen fewer than `min_count` times, and the edges that touch them."""
        if min_count <= 1:
            return
        kept_nodes = []
        for index in range(self.node_cap):
            if self.node_occ[index] and int(self.node_counts[index]) >= min_count:
                kept_nodes.append((int(self.node_keys[index]), int(self.node_counts[index])))
        kept_keys = {key for key, _ in kept_nodes}
        kept_edges = []
        for index in range(self.edge_cap):
            if not self.edge_occ[index]:
                continue
            src = int(self.edge_src[index])
            dst = int(self.edge_dst[index])
            if src in kept_keys and dst in kept_keys:
                kept_edges.append((src, dst, int(self.edge_count[index])))
        self._init_nodes(_table_capacity(len(kept_nodes)))
        self._init_edges(_table_capacity(len(kept_edges)))
        for key, count in kept_nodes:
            self._place_node(key, count)
        for src, dst, count in kept_edges:
            self._place_edge(src, dst, count)

    def _place_node(self, key: int, count: int) -> None:
        key_u = np.uint64(key)
        slot, found = self._probe(
            self.node_occ, self.node_keys, key_u, _mix64(key) & self.node_mask, self.node_mask)
        if found:
            raise RuntimeError("duplicate k-mer while rebuilding the count table")
        self.node_occ[slot] = 1
        self.node_keys[slot] = key_u
        self.node_counts[slot] = count
        self.n_nodes += 1

    def _place_edge(self, src: int, dst: int, count: int) -> None:
        mixed = _mix64(src ^ (_mix64(dst) + 0x9E3779B97F4A7C15))
        src_u = np.uint64(src)
        dst_u = np.uint64(dst)
        slot, found = self._probe_edge(mixed & self.edge_mask, src_u, dst_u)
        if found:
            raise RuntimeError("duplicate edge while rebuilding the count table")
        self.edge_occ[slot] = 1
        self.edge_src[slot] = src_u
        self.edge_dst[slot] = dst_u
        self.edge_count[slot] = count
        self.n_edges += 1
        self.outdeg[self.find_node(src)] += 1
        self.indeg[self.find_node(dst)] += 1

    def compact(self, k: int, source_norm: bool = False) -> tuple[list[dict], list]:
        """Unitigs from a compressed sparse row of edges. Degrees stay on the node table."""
        mask = self.edge_occ != 0
        if not np.any(mask):
            self._init_edges(1)
            return [], []
        src = self.edge_src[mask]
        dst = self.edge_dst[mask]
        edge_count = self.edge_count[mask]
        order = np.argsort(src, kind="stable")
        src = src[order]
        dst = dst[order]
        edge_count = edge_count[order]
        self._init_edges(1)
        n_edges = len(src)
        change = np.empty(n_edges, dtype=bool)
        change[0] = True
        if n_edges > 1:
            change[1:] = src[1:] != src[:-1]
        starts = np.flatnonzero(change)
        offsets = np.empty(len(starts) + 1, dtype=np.int64)
        offsets[:-1] = starts
        offsets[-1] = n_edges
        group_src = src[starts]
        used = np.zeros(n_edges, dtype=np.uint8)

        def outgoing(node: int) -> tuple[int, int]:
            key = np.uint64(node)
            index = int(np.searchsorted(group_src, key))
            if index >= group_src.size or group_src[index] != key:
                return 0, 0
            return int(offsets[index]), int(offsets[index + 1])

        def internal(node: int) -> bool:
            slot = self.find_node(node)
            if slot is None:
                return False
            return self.indeg[slot] == 1 and self.outdeg[slot] == 1

        def walk(edge_i: int) -> list[int]:
            path = [int(src[edge_i]), int(dst[edge_i])]
            used[edge_i] = 1
            node = path[-1]
            while internal(node):
                start, end = outgoing(node)
                if start == end or used[start]:
                    break
                used[start] = 1
                node = int(dst[start])
                path.append(node)
            return path

        walks = []
        for group in range(len(group_src)):
            source = int(group_src[group])
            if internal(source):
                continue
            start, end = int(offsets[group]), int(offsets[group + 1])
            for edge_i in range(start, end):
                if not used[edge_i]:
                    walks.append((walk(edge_i), int(edge_count[edge_i])))
        for edge_i in range(n_edges):
            if not used[edge_i]:
                walks.append((walk(edge_i), int(edge_count[edge_i])))

        unitigs = []
        for path, junction_count in walks:
            circular = len(path) > 2 and path[0] == path[-1]
            members = path[:-1] if circular else path
            total = 0
            for member in members:
                slot = self.find_node(member)
                total += int(self.node_counts[slot]) if slot is not None else 0
            rep, spelling = _rep_and_spelling(members, k)
            unitigs.append({
                "rep": rep,
                "spelling": spelling,
                "length": len(members),
                "coverage": float(total / len(members)),
                "start": path[0],
                "end": path[-1],
                "circular": circular,
                "junction_count": junction_count,
            })
        return unitigs, _link_unitig_edges(unitigs, source_norm=source_norm)


def _table_capacity(n_items: int) -> int:
    capacity = 1024
    while int(capacity * 0.7) < max(n_items, 1):
        capacity *= 2
    return capacity


def _count_packed(seqs, k: int, log_every: int = 100_000, sample_name: str = ""):
    """One pass into open-addressed tables. `seqs` may be a list or a stream."""
    table = _PackedCounts()
    mask = (1 << (2 * k)) - 1
    add_node = table.add_node
    add_edge = table.add_edge
    base2 = _BASE2
    for idx, seq in enumerate(seqs):
        if idx % log_every == 0:
            logger.info(f'{sample_name}: processed {idx} reads')
        window = 0
        valid = 0
        prev = None
        for base in seq:
            bits = base2.get(base)
            if bits is None:
                # Drop this window. The next kept k-mer still links to the previous one,
                # which is what filtering N out of the k-mer list used to do.
                valid = 0
                continue
            window = ((window << 2) | bits) & mask
            valid += 1
            if valid < k:
                continue
            add_node(window)
            if prev is not None:
                add_edge(prev, window)
            prev = window
    logger.info(f'{sample_name}: {table.n_nodes} k-mers and {table.n_edges} edges')
    return table


def _count_strings(seqs: list[str], k: int, skip_N: bool, log_every: int = 100_000, sample_name: str = ""):
    """In-place string counts for N-keeping graphs and for k that does not fit in 64 bits."""
    nodes = {}
    transitions = {}
    for idx, seq in enumerate(seqs):
        if idx % log_every == 0:
            logger.info(f'{sample_name}: processed {idx} reads')
        prev = None
        last = len(seq) - k + 1
        for start in range(max(last, 0)):
            kmer = seq[start:start + k]
            if skip_N and "N" in kmer:
                continue
            nodes[kmer] = nodes.get(kmer, 0) + 1
            if prev is not None:
                dests = transitions.get(prev)
                if dests is None:
                    dests = {}
                    transitions[prev] = dests
                dests[kmer] = dests.get(kmer, 0) + 1
            prev = kmer
    return nodes, transitions



def fastq_stem(filename: str) -> str:
    for ext in _FASTQ_EXTS:
        if filename.endswith(ext):
            return filename[:-len(ext)]
    return os.path.splitext(filename)[0]


def paired_base(stem: str) -> str | None:
    match = _MATE_STEM.match(stem)
    if match is None:
        return None
    return match.group("base")


def group_paired_samples(sample_files: list[str]) -> list[list[str]]:
    """Pair `_1` and `_2` fastqs that share a base name into one sample."""
    groups = {}
    order = []
    for path in sorted(sample_files):
        base = paired_base(fastq_stem(os.path.basename(path)))
        key = base if base is not None else path
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(path)
    return [groups[key] for key in order]


def output_stem(sample) -> str:
    paths = sample if isinstance(sample, (list, tuple)) else [sample]
    stem = fastq_stem(os.path.basename(paths[0]))
    base = paired_base(stem)
    return base if base is not None else stem


def get_labeled_reads_from_dir_with_samples(indir: str, filesize_lim_mb: int = None) -> dict:
    """
    """
    reads_for_samples = {} # dict
    id_to_code, code_to_id = ut.parse_train_labels(data_path=indir, save_to_json=False) # id_to_code not used here
    num_classes = len(code_to_id)
    logger.info(f'{num_classes = }')
    
    files_in_dir = os.listdir(indir)

    # TODO: use tqdm
    # TODO: improve logging
    # TODO: run in parallel
    for file in files_in_dir:
        logger.info(f'processing file {file}')
        skip_based_on_filesize = False
        if filesize_lim_mb:
            skip_based_on_filesize = os.path.getsize(os.path.join(indir, file)) / (1024.0 * 1024.0) > filesize_lim_mb
        
        file_ext = '.' + file.split('.', maxsplit=1)[1]
        if file_ext not in SUPPORTED_SAMPLE_EXTS or skip_based_on_filesize:
            logger.info(f'skipping {file} because not a sample')
            continue

        city_code = ut.sample_class_code(file)
        sample_name = os.path.splitext(os.path.basename(file))[0]
        logger.info(f'{sample_name = } DEBUG')

        int_label = int(code_to_id[city_code])

        logger.info(f'{city_code = } ; {int_label = }')
        logger.info(f'getting reads')

        reads = ut.get_reads_from_fq_or_gzed_fq(os.path.join(indir, file))
        logger.info(f'saving labelled reads')

        reads_for_samples[sample_name] = [int_label, reads]

    return reads_for_samples

def samples_from_indir(indir: str, outdir: str = None) -> tuple[list, dict]:
    """Get paired sample file lists and a sorted city label map.

    City codes are sorted before numbering so a rebuild writes the same
    `code_to_id.json`. The integer stored on an already built graph is not
    recomputed from this map.
    """
    id_to_code, code_to_id = ut.parse_train_labels(
        data_path=indir, outdir=outdir, save_to_json=outdir is not None)
    logger.info(f'{len(code_to_id) = }')

    sample_files = []
    for file in os.listdir(indir):
        logger.info(f'processing file {file}')
        file_ext = '.' + file.split('.', maxsplit=1)[1]
        if file_ext not in SUPPORTED_SAMPLE_EXTS:
            logger.info(f'skipping {file} because not a sample')
            continue
        sample_files.append(os.path.join(indir, file))

    return group_paired_samples(sample_files), code_to_id

def filter_out_built_graphs(sample_paths: list, outdir: str):
    filtered_samples = []
    for sample in sample_paths:
        built_graph_full_path = os.path.join(outdir, output_stem(sample) + '.labeled_dbg')
        if os.path.exists(built_graph_full_path):
            logger.info(f'skipping {built_graph_full_path}')
            continue
        filtered_samples.append(sample)
    return filtered_samples

def get_labelled_reads_from_file(sample, code_to_id: dict):
    """Read one sample. A sample may be a single fastq or both mates."""
    paths = list(sample) if isinstance(sample, (list, tuple)) else [sample]
    sample_name = output_stem(paths)
    city_code = ut.sample_class_code(sample_name)
    logger.info(f'{sample_name = }')

    int_label = int(code_to_id[city_code])

    def _reads():
        for path in paths:
            logger.info(f'reading {path}')
            yield from ut.iter_reads_from_fq_or_gzed_fq(path)

    return sample_name, int_label, _reads()


def get_labelled_reads_and_build_graph(sample, code_to_id: dict, 
                                       skip_N: bool = True, outdir: str = None, 
                                       kmer_len: int = 4,
                                       subkmer_len: int = 2,
                                       normalization_method: str = 'source',
                                       savefile_ext: str = None,
                                       log_every_n_reads: int = 100_000,
                                       edge_weight_dtype: torch.dtype = torch.float32,
                                       node_feature_method: str = 'subkmer_freq',
                                       normalize_node_features: bool = True,
                                       compact_unitigs: bool = False,
                                       min_count: int = 1,
                                       branch_only: bool = False,
                                    ):
    """Get reads from a sample and build a DBG labelled with a city ID.
    """
    sample_name, city_code, reads = get_labelled_reads_from_file(sample, code_to_id)

    build_graph_max(sample_name=sample_name, city_code=city_code, seqs=reads, 
                    skip_N=skip_N, outdir=outdir,
                    kmer_len=kmer_len, subkmer_len=subkmer_len, normalization_method=normalization_method, 
                    savefile_ext=savefile_ext, log_every_n_reads=log_every_n_reads, 
                    edge_weight_dtype=edge_weight_dtype,
                    node_feature_method=node_feature_method, 
                    normalize_node_features=normalize_node_features,
                    compact_unitigs=compact_unitigs,
                    min_count=min_count,
                    branch_only=branch_only)

# TODO: move to util
def get_normalization_val(data: Iterable[int], method: str = 'sum') -> float:
    data_np = np.array(list(data))
    if method == 'sum':
        return np.sum(data_np)
    elif method == 'max':
        return np.max(data_np)
    else:
        raise ValueError(f'Normalization method {method} is not recognized.')

def _spell_unitig(kmers: list[str]) -> str:
    if not kmers:
        return ""
    spelled = kmers[0]
    for kmer in kmers[1:]:
        spelled += kmer[-1]
    return spelled


def _is_internal(node: str, indeg: dict, outdeg: dict) -> bool:
    return indeg.get(node, 0) == 1 and outdeg.get(node, 0) == 1


def _rep_and_spelling(members: list, k: int) -> tuple[str, str]:
    """Spell one finished unitig. Intermediate k-mers stay packed."""
    if not members:
        return "", ""
    if isinstance(members[0], str):
        return members[0], _spell_unitig(members)
    rep = _decode_kmer(members[0], k)
    spelling = rep
    for code in members[1:]:
        spelling += _BASE_CHARS[code & 3]
    return rep, spelling


def compact_to_unitigs(transitions: dict, kmer_counts: dict, k: int, source_norm: bool = False) -> tuple[list[dict], list]:
    """Collapse paths whose internal nodes have in-degree 1 and out-degree 1.

    Each returned node is one unitig. Edges are binary links at the branch
    k-mer where one unitig ends and the next begins. `transitions` maps a
    source k-mer to destination k-mer to count.
    """
    succ = defaultdict(list)
    pred = defaultdict(list)
    for src, dests in transitions.items():
        for dst, count in dests.items():
            succ[src].append((dst, count))
            pred[dst].append((src, count))
    nodes = set(succ) | set(pred)
    indeg = {node: len(pred[node]) for node in nodes}
    outdeg = {node: len(succ[node]) for node in nodes}
    used = set()

    def walk(src: str, dst: str, count: int) -> tuple[list[str], list[float]]:
        path = [src, dst]
        edge_counts = [float(count)]
        used.add((src, dst))
        while _is_internal(dst, indeg, outdeg):
            nxt, nxt_count = succ[dst][0]
            if (dst, nxt) in used:
                break
            used.add((dst, nxt))
            path.append(nxt)
            edge_counts.append(float(nxt_count))
            dst = nxt
        return path, edge_counts

    walks = []
    for src in sorted(nodes):
        if _is_internal(src, indeg, outdeg):
            continue
        for dst, count in succ.get(src, []):
            if (src, dst) not in used:
                walks.append(walk(src, dst, count))
    for src in sorted(succ):
        for dst, count in succ[src]:
            if (src, dst) not in used:
                walks.append(walk(src, dst, count))

    unitigs = []
    for path, edge_counts in walks:
        circular = len(path) > 2 and path[0] == path[-1]
        members = path[:-1] if circular else path
        coverage = float(sum(kmer_counts.get(kmer, 0) for kmer in members) / len(members))
        rep, spelling = _rep_and_spelling(members, k)
        unitigs.append({
            "rep": rep,
            "spelling": spelling,
            "length": len(members),
            "coverage": coverage,
            "start": path[0],
            "end": path[-1],
            "circular": circular,
            "junction_count": float(edge_counts[0]) if edge_counts else 0.0,
        })

    return unitigs, _link_unitig_edges(unitigs, source_norm=source_norm)


def _link_unitig_edges(unitigs: list[dict], source_norm: bool = False) -> list:
    """Edge from every unitig ending at junction J to every other one starting there.

    Without `source_norm` the weight is 1. With it, the weight is the share of
    reads that leave J through that outgoing unitig.
    """
    by_start = defaultdict(list)
    by_end = defaultdict(list)
    for index, unitig in enumerate(unitigs):
        by_start[unitig["start"]].append(index)
        by_end[unitig["end"]].append(index)
    totals = {}
    if source_norm:
        for junction, starters in by_start.items():
            totals[junction] = sum(float(unitigs[index].get("junction_count", 0.0)) for index in starters)
    edges = []
    seen = set()
    for junction, starters in by_start.items():
        total = totals.get(junction, 0.0)
        for incoming in by_end.get(junction, []):
            for outgoing in starters:
                if source_norm:
                    share = float(unitigs[outgoing].get("junction_count", 0.0))
                    weight = share / total if total else 0.0
                else:
                    weight = 1.0
                if incoming == outgoing:
                    if unitigs[incoming]["circular"]:
                        key = (incoming, outgoing)
                        if key not in seen:
                            seen.add(key)
                            edges.append((incoming, outgoing, weight))
                    continue
                key = (incoming, outgoing)
                if key not in seen:
                    seen.add(key)
                    edges.append((incoming, outgoing, weight))
    return edges


def _keep_branches(unitigs: list[dict], edges: list) -> tuple[list[dict], list]:
    """Keep unitigs of total degree at least 3, and edges whose ends both stay."""
    indeg = [0] * len(unitigs)
    outdeg = [0] * len(unitigs)
    for src, dst, _weight in edges:
        outdeg[src] += 1
        indeg[dst] += 1
    keep = [indeg[index] + outdeg[index] >= 3 for index in range(len(unitigs))]
    remap = {}
    kept = []
    for index, unitig in enumerate(unitigs):
        if keep[index]:
            remap[index] = len(kept)
            kept.append(unitig)
    kept_edges = []
    for src, dst, weight in edges:
        if src in remap and dst in remap:
            kept_edges.append((remap[src], remap[dst], weight))
    return kept, kept_edges


def _drop_rare_strings(transitions: dict, node_counts: dict, min_count: int):
    if min_count <= 1:
        return transitions, node_counts
    node_counts = {kmer: count for kmer, count in node_counts.items() if count >= min_count}
    kept = set(node_counts)
    filtered = {}
    for src, dests in transitions.items():
        if src not in kept:
            continue
        dests = {dst: count for dst, count in dests.items() if dst in kept}
        if dests:
            filtered[src] = dests
    return filtered, node_counts


def _save_unitig_graph(sample_name, city_code, outdir, savefile_ext, edge_weight_dtype,
                       feature_method, transitions, kmer_counts, kmer_len: int,
                       branch_only: bool = False) -> None:
    if isinstance(transitions, _PackedCounts):
        unitigs, edges = transitions.compact(kmer_len, source_norm=branch_only)
    else:
        unitigs, edges = compact_to_unitigs(transitions, kmer_counts, kmer_len, source_norm=branch_only)
    if branch_only:
        unitigs, edges = _keep_branches(unitigs, edges)
    if not unitigs:
        width = len(np.asarray(feature_method("A" * kmer_len), dtype=np.float32)) + 2
        torch_graph = Data(
            x=torch.zeros((0, width), dtype=torch.float32),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            weight=torch.empty(0, dtype=edge_weight_dtype),
        )
        torch_graph.kmer = []
        torch_graph.coverage = torch.zeros(0)
        torch_graph.y = torch.tensor([city_code])
        torch_graph.sample_name = sample_name
        savefile_ext = savefile_ext if savefile_ext else ut.GRAPH_EXT
        outfile = (
            os.path.join(outdir, sample_name + savefile_ext)
            if outdir else sample_name + savefile_ext
        )
        with open(outfile, "wb") as handle:
            pickle.dump(torch_graph, handle)
        logger.info(f'{sample_name}: saved 0 unitigs and 0 edges')
        return
    graph = nx.DiGraph()
    ids = []
    coverages = []
    for unitig in unitigs:
        rope = np.asarray(feature_method(unitig["rep"]), dtype=np.float32)
        extra = np.array([unitig["length"], unitig["coverage"]], dtype=np.float32)
        graph.add_node(
            unitig["spelling"],
            x=torch.as_tensor(np.concatenate([rope, extra]), dtype=torch.float32),
        )
        ids.append(unitig["spelling"])
        coverages.append(unitig["coverage"])
    for src, dst, weight in edges:
        graph.add_edge(ids[src], ids[dst], weight=torch.as_tensor(weight, dtype=edge_weight_dtype))
    torch_graph = from_networkx(graph)
    torch_graph.kmer = list(graph.nodes())
    by_spelling = dict(zip(ids, coverages))
    torch_graph.coverage = torch.tensor(
        [by_spelling[spelling] for spelling in torch_graph.kmer], dtype=torch.float32)
    # A path with no branch has nodes and no edges. Keep an empty weight vector
    # so training and the edge baseline can read graph.weight.
    edge_index = getattr(torch_graph, "edge_index", None)
    if edge_index is None or edge_index.numel() == 0:
        torch_graph.edge_index = torch.zeros((2, 0), dtype=torch.long)
        torch_graph.weight = torch.empty(0, dtype=edge_weight_dtype)
    torch_graph.y = torch.tensor([city_code])
    torch_graph.sample_name = sample_name
    savefile_ext = savefile_ext if savefile_ext else ut.GRAPH_EXT
    outfile = (
        os.path.join(outdir, sample_name + savefile_ext)
        if outdir else sample_name + savefile_ext
    )
    with open(outfile, 'wb') as handle:
        pickle.dump(torch_graph, handle)
    logger.info(f'{sample_name}: saved {len(ids)} unitigs and {len(edges)} edges')


def _edge_weights(transitions: dict, normalization_method: str):
    """Yield source, dest, and the normalized weight. Source weights sum to 1."""
    if normalization_method == "source":
        for src, dests in transitions.items():
            total = sum(dests.values())
            for dst, count in dests.items():
                yield src, dst, (count / total if total else 0.0)
        return
    counts = [count for dests in transitions.values() for count in dests.values()]
    if not counts:
        return
    scale = get_normalization_val(counts, method=normalization_method)
    for src, dests in transitions.items():
        for dst, count in dests.items():
            yield src, dst, count / scale


def _save_kmer_graph(sample_name, city_code, outdir, savefile_ext, edge_weight_dtype,
                     feature_method, transitions, node_counts, kmer_len: int,
                     normalization_method: str) -> None:
    """Sparse edge list. Node order is the sorted k-mer id, packed or string."""
    if isinstance(node_counts, _PackedCounts):
        ids = node_counts.sorted_keys()
        weighted = node_counts.iter_weights(normalization_method)
    else:
        ids = sorted(node_counts)
        weighted = _edge_weights(transitions, normalization_method)
    index = {kmer: position for position, kmer in enumerate(ids)}
    spellings = []
    features = []
    for kmer in ids:
        text = kmer if isinstance(kmer, str) else _decode_kmer(kmer, kmer_len)
        spellings.append(text)
        features.append(np.asarray(feature_method(text), dtype=np.float32))
    if features:
        node_x = torch.from_numpy(np.stack(features))
    else:
        node_x = torch.zeros((0, 0), dtype=torch.float32)
    srcs = []
    dsts = []
    weights = []
    for src, dst, value in weighted:
        srcs.append(index[src])
        dsts.append(index[dst])
        weights.append(value)
    if srcs:
        edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=edge_weight_dtype)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.empty(0, dtype=edge_weight_dtype)
    torch_graph = Data(x=node_x, edge_index=edge_index, weight=edge_weight)
    torch_graph.kmer = spellings
    torch_graph.y = torch.tensor([city_code])
    torch_graph.sample_name = sample_name
    savefile_ext = savefile_ext if savefile_ext else ut.GRAPH_EXT
    outfile = (
        os.path.join(outdir, sample_name + savefile_ext)
        if outdir else sample_name + savefile_ext
    )
    with open(outfile, "wb") as handle:
        pickle.dump(torch_graph, handle)
    logger.info(f'{sample_name}: saved {len(ids)} nodes and {len(srcs)} edges')


def align_to_shared_vocabulary(graphs: list) -> list:
    """Put every sample on the union of unitig spellings.

    A sample that lacks a node gets a zero feature row and no incident edge.
    Edge columns then mean the same junction in every sample.
    """
    spellings = sorted({kmer for graph in graphs for kmer in graph.kmer})
    index = {spelling: position for position, spelling in enumerate(spellings)}
    width = 0
    for graph in graphs:
        if graph.num_nodes:
            width = int(graph.x.shape[1])
            break
    aligned = []
    for graph in graphs:
        features = torch.zeros((len(spellings), width), dtype=torch.float32)
        coverage = torch.zeros(len(spellings), dtype=torch.float32)
        for position, spelling in enumerate(graph.kmer):
            features[index[spelling]] = graph.x[position].detach().float().cpu()
            if hasattr(graph, "coverage"):
                coverage[index[spelling]] = float(graph.coverage[position])
        sources = []
        dests = []
        weights = []
        weight = graph.weight.detach().float().view(-1).cpu()
        for edge in range(graph.edge_index.shape[1]):
            sources.append(index[graph.kmer[int(graph.edge_index[0, edge])]])
            dests.append(index[graph.kmer[int(graph.edge_index[1, edge])]])
            weights.append(float(weight[edge]))
        if sources:
            edge_index = torch.tensor([sources, dests], dtype=torch.long)
            edge_weight = torch.tensor(weights, dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_weight = torch.empty(0, dtype=torch.float32)
        data = Data(x=features, edge_index=edge_index, weight=edge_weight)
        data.kmer = list(spellings)
        data.coverage = coverage
        data.y = graph.y
        data.sample_name = getattr(graph, "sample_name", "")
        aligned.append(data)
    return aligned


def build_graph_max(sample_name: str, city_code: int, seqs: Iterable,
                    skip_N: bool = True, outdir: str = None, 
                    kmer_len: int = 4,
                    subkmer_len: int = 2,
                    normalization_method: str = 'source',
                    savefile_ext: str = None,
                    log_every_n_reads: int = 100_000,
                    edge_weight_dtype: torch.dtype = torch.float32,
                    node_feature_method: str = 'subkmer_freq',
                    normalize_node_features: bool = True,
                    compact_unitigs: bool = False,
                    min_count: int = 1,
                    branch_only: bool = False,
                    ) -> None:
    """Build a DBG from an entry of form `(sample_name, [int_city_code, [read_1, read_2, ...]])`.

    Parameters
    ----------
    dict_item : tuple[str, list[str]]
        Tuple with read sequences in a single sample. The first element is the name of the sample.
        Second element is a list consisting of 2 elements: integer city code of the sample and list of read sequences.
    
    skip_N : bool, default: True
        Flag to either keep or leave out k-mers containing padding nucleotide **N**.

    kmer_len : int, default: 4
        Length of the k-mers to build DBG on.

    subkmer_len : int, default: 2
        Length of the sub-k-mers whose frequences are used to initialize node (k-mer) features in a DBG.

    outdir : str, default: None
        Directory to save constructed DBGs to. Saves to the current folder if not specified.

    edge_weight_dtype : torch.dtype, default: torch.float32
        Data type for the edge weight. Allows you to control precision. **Currently only torch.float32 is supported.**
        TODO: make tunable. 

    node_feature_method : str, default: 'subkmer_freq'
        Node feature initialization method.
    
    normalize_node_features : bool, default : True


    Returns
    -------
    None
    """

    # select node feature calculation method
    logger.info(f'using node feature calculation method: {node_feature_method}')
    feature_method = node_feature_method_selector(node_feature_method, subkmer_len=subkmer_len, 
    skip_N=skip_N, normalize=normalize_node_features)

    logger.info(f'processing {sample_name}')
    logger.info(f'{city_code = }')

    if isinstance(seqs, Sized):
        logger.info(f'{sample_name}: getting k-mers from {len(seqs)} reads')
    else:
        logger.info(f'{sample_name}: getting k-mers')
    if skip_N and kmer_len <= 32:
        packed = _count_packed(seqs, kmer_len, log_every_n_reads, sample_name)
        node_counts = transitions = packed
    else:
        node_counts, transitions = _count_strings(
            seqs, kmer_len, skip_N, log_every_n_reads, sample_name)
    if min_count > 1:
        if isinstance(transitions, _PackedCounts):
            transitions.drop_below(min_count)
        else:
            transitions, node_counts = _drop_rare_strings(transitions, node_counts, min_count)
    if branch_only:
        compact_unitigs = True

    if compact_unitigs:
        _save_unitig_graph(
            sample_name=sample_name, city_code=city_code, outdir=outdir,
            savefile_ext=savefile_ext, edge_weight_dtype=edge_weight_dtype,
            feature_method=feature_method, transitions=transitions,
            kmer_counts=node_counts, kmer_len=kmer_len,
            branch_only=branch_only,
        )
        return
    logger.info(f'{sample_name}: normalizing transition counts by {normalization_method}')
    _save_kmer_graph(
        sample_name=sample_name, city_code=city_code, outdir=outdir,
        savefile_ext=savefile_ext, edge_weight_dtype=edge_weight_dtype,
        feature_method=feature_method, transitions=transitions,
        node_counts=node_counts, kmer_len=kmer_len,
        normalization_method=normalization_method,
    )



def main():

    args = get_args()

    ut.save_run_params_to_json(args, args.outdir, 'run_parameters.json')

    logger.setLevel(ut.get_verbosity_level(args.verbose))

    logger.info(f'getting samples from {args.indir}')
    label_dir = None if args.outdir is None else str(args.outdir)
    sample_paths, city_code_to_id = samples_from_indir(args.indir, outdir=label_dir)

    logger.info(f'filtering out samples with already built graphs')
    sample_paths = filter_out_built_graphs(sample_paths, args.outdir)

    logger.info(f'building graph in parallel with {args.threads} threads')
    # TODO: use tqdm here instead of inside of functions
    with Pool(processes = args.threads) as p:

        get_reads_and_build_graph_wrapper = functools.partial(get_labelled_reads_and_build_graph,
                                                    code_to_id=city_code_to_id,
                                                    skip_N=args.skip_N, outdir=args.outdir,
                                                    kmer_len=args.kmer_len, subkmer_len=args.subkmer_len, 
                                                    normalization_method=args.normalization_method, 
                                                    node_feature_method=args.node_feature_method, 
                                                    normalize_node_features=args.normalize_node_features,
                                                    compact_unitigs=args.unitigs or args.branches,
                                                    min_count=args.min_count,
                                                    branch_only=args.branches)
        build_graph_max_result = p.map(get_reads_and_build_graph_wrapper, sample_paths) # output list not used

    logger.info(f'Finished building graphs. Goodbye :)')

if __name__ == '__main__':
    main()

