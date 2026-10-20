import os
import re
import json
import pickle
import logging
import pathlib
import argparse
import functools
from collections import defaultdict
from collections.abc import Iterable
# from tqdm import tqdm # TODO: use correctly with multiprocessing
from multiprocessing import Pool

import numpy as np
import torch
import networkx as nx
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

        city_code = os.path.basename(file).split('_')[3] # TODO: specific to CAMDA dataset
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
    city_code = sample_name.split('_')[3]  # CAMDA: CAMDA20_MetaSUB_CSD16_<city>_...
    logger.info(f'{sample_name = }')

    int_label = int(code_to_id[city_code])
    reads = []
    for path in paths:
        logger.info(f'reading {path}')
        reads.extend(ut.get_reads_from_fq_or_gzed_fq(path))
    return sample_name, int_label, reads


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
                    normalize_node_features=normalize_node_features)

# TODO: move to util
def get_normalization_val(data: Iterable[int], method: str = 'sum') -> float:
    data_np = np.array(list(data))
    if method == 'sum':
        return np.sum(data_np)
    elif method == 'max':
        return np.max(data_np)
    else:
        raise ValueError(f'Normalization method {method} is not recognized.')

def build_graph_max(sample_name: str, city_code: int, seqs: list[str],
                    skip_N: bool = True, outdir: str = None, 
                    kmer_len: int = 4,
                    subkmer_len: int = 2,
                    normalization_method: str = 'source',
                    savefile_ext: str = None,
                    log_every_n_reads: int = 100_000,
                    edge_weight_dtype: torch.dtype = torch.float32,
                    node_feature_method: str = 'subkmer_freq',
                    normalize_node_features: bool = True,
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

    G = nx.DiGraph()
    kmers = set()
    logger.info(f'{sample_name}: getting k-mers from {len(seqs)} reads')
    transition_counts = defaultdict(int)

    # TODO: use tqdm
    for idx, seq in enumerate(seqs):
        if idx % log_every_n_reads == 0:
            logger.info(f'{sample_name}: processed {idx} reads')
        kmers_in_read = generate_kmers(seq, kmer_len, skip_N)
        kmers = kmers.union(set(kmers_in_read))
        for kk in range(len(kmers_in_read) - 1):
            transition_counts[(kmers_in_read[kk], kmers_in_read[kk + 1])] += 1
    nodes = []
    logger.info(f'{sample_name}: adding nodes to graph')
    if skip_N:
        logger.info(f'{sample_name}: skipping padding nucleotide')
        for kmer in kmers:
            if 'N' not in kmer:
                nodes.append(
                    (
                    kmer, 
                    {"x": torch.as_tensor(feature_method(kmer), dtype=torch.float32)}
                    )
                )
    else:
        logger.info(f'{sample_name}: not skipping padding nucleotide')
        for kmer in kmers:
            nodes.append(
                (
                kmer, 
                {"x": torch.as_tensor(feature_method(kmer), dtype=torch.float32)}
                )
            )
    G.add_nodes_from(nodes)

    logger.info(f'{sample_name}: normalizing transition count by {normalization_method}')
    source_total = defaultdict(float)
    normalization_val = None
    if normalization_method == 'source':
        for (src, _dst), count in transition_counts.items():
            source_total[src] += count
    elif transition_counts:
        normalization_val = get_normalization_val(transition_counts.values(), method=normalization_method)

    logger.info(f'{sample_name}: adding edges with edge weights of precision {edge_weight_dtype}')
    for (src, dst), count in transition_counts.items():
        if normalization_method == 'source':
            total = source_total[src]
            value = count / total if total else 0.0
        else:
            value = count / normalization_val
        G.add_edge(src, dst, weight=torch.as_tensor(value, dtype=edge_weight_dtype))

    logger.info(f'{sample_name}: saving as torch graph')
    torch_graph = from_networkx(G)
    # Node order matches from_networkx, which numbers G.nodes() in insertion order.
    torch_graph.kmer = list(G.nodes())
    torch_graph.y = torch.tensor([city_code])
    torch_graph.sample_name = sample_name

    logger.info(f'{sample_name}: saving graph for sample {sample_name}')

    savefile_ext = savefile_ext if savefile_ext else ut.GRAPH_EXT
    outfile_graph_name = (
        os.path.join(outdir, sample_name + savefile_ext) 
        if outdir 
        else sample_name + savefile_ext
    )

    with open(outfile_graph_name, 'wb') as f:
        pickle.dump(torch_graph, f)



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
                                                    normalize_node_features=args.normalize_node_features)
        build_graph_max_result = p.map(get_reads_and_build_graph_wrapper, sample_paths) # output list not used

    logger.info(f'Finished building graphs. Goodbye :)')

if __name__ == '__main__':
    main()

