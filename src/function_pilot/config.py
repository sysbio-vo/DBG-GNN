"""Fixed paths, seeds, and pre-registered cutoffs for the STRING/GO pilot."""

from __future__ import annotations

from pathlib import Path


TAXON_ID = "272620"
ORGANISM = "Klebsiella pneumoniae subsp. pneumoniae MGH 78578"
STRING_VERSION = "12.5"
SEED = 20261103
MIN_SCORE = 400
MIN_SCORE_HIGH = 700
MIN_FRAGMENT_AA = 50
FRAGMENT_LENGTHS = (50, 100, 200)
MIN_TRAIN_TERM = 5
MF_ROOT = "GO:0003674"
BP_ROOT = "GO:0008150"
CC_ROOT = "GO:0005575"
CLUSTER_MIN_SEQ_ID = 0.3
MAP_MIN_PIDENT = 40.0
MAP_MIN_QCOV = 80.0
SIM_HIGH = 50.0
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
MIN_LABELED_FRACTION = 0.50
CHANNELS = (
    "neighborhood",
    "fusion",
    "cooccurence",
    "coexpression",
    "experimental",
    "database",
    "textmining",
)
UNIPROT_AC_SOURCES = frozenset({"UniProt_AC", "UniProtKB-AC", "UniProtKB_AC"})

DEFAULT_STRING_DIR = Path(
    "/scratch/sysbio/dh24/protein_databases/STRING/klebsiella_pneumoniae"
)
DEFAULT_RAW_DIR = Path("/scratch/sysbio/dh24/function_pilot/raw")
DEFAULT_WORK_DIR = Path("/scratch/sysbio/dh24/function_pilot/derived")
DEFAULT_RESULTS_DIR = Path("results/function_pilot")
HS11286_GAF = Path(
    "/scratch/sysbio/dh24/protein_databases/GO/klebsiella_pneumonaie/KLEPH-uniprot.gaf"
)

ALIAS_URL = (
    "https://stringdb-downloads.org/download/protein.aliases.v12.5/"
    "272620.protein.aliases.v12.5.txt.gz"
)
QUICKGO_URL = (
    "https://www.ebi.ac.uk/QuickGO/services/annotation/downloadSearch"
    "?taxonId=272620&taxonUsage=exact&downloadLimit=100000"
)
OBO_URL = "https://current.geneontology.org/ontology/go-basic.obo"

MMSEQS_FALLBACK = Path(
    "/home/nepotlet/miniconda3/pkgs/mmseqs2-17.b804f-hd6d6fdc_1/bin/mmseqs"
)
