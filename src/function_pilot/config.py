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

CANDIDATE_K = 20
CANDIDATE_SENSITIVITY = 7.0
CANDIDATE_MAX_EVALUE = 1e-3
CANDIDATE_MIN_QCOV = 50.0
CANDIDATE_TEMPERATURE = 10.0
MIN_W = 1.0
MAX_W_PAIRS = 5_000_000
ASSOC_SHUFFLE_MARGIN = 0.05
ASSOC_BASELINE_MARGIN = 0.03
ASSOC_MIN_POSITIVES = 100
DEFAULT_CANDIDATE_DIR = Path("/scratch/sysbio/dh24/function_pilot/candidates")
DEFAULT_CANDIDATE_RESULTS = Path("results/function_pilot/candidates")

ZYMO_GENOME_DIR = Path(
    "/scratch2/sysbio/dbg_gnn/flank_graph/zymo_even/refs/ZymoBIOMICS.STD.refseq.v2/Genomes"
)
ZYMO_R1 = Path("/scratch/sysbio/dh24/mock_metagenomic_communities/ERR2984773_1.fastq")
ZYMO_R2 = Path("/scratch/sysbio/dh24/mock_metagenomic_communities/ERR2984773_2.fastq")
SPADES_BIN = Path("/home/nepotlet/miniconda3/envs/spades/bin")
INNER_CROP_AA = 50
OUTER_CROP_AA = 200
ESM_CHECKPOINT = "esm2_t33_650M_UR50D"
ESM_LAYER = 33
ESM_BATCH = 8
KNN_K = 10
CLUSTER_MIN_SIZE = 2
AMI_LENGTH_GAP = 0.10
AMI_EMBEDDING_MARGIN = 0.05
HMMER_BIN = Path("/home/nepotlet/miniconda3/pkgs/hmmer-3.4-h503566f_3/bin/hmmsearch")
PFAM_HMM_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"
PFAM_CLANS_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"
DEFAULT_PFAM_DIR = Path("/scratch/sysbio/dh24/protein_databases/Pfam")
DEFAULT_REPR_DIR = Path("/scratch/sysbio/dh24/function_pilot/representation")
DEFAULT_REPR_RESULTS = Path("results/function_pilot/representation")

DEFAULT_CATALOG_DIR = Path("/scratch2/sysbio/dbg_gnn/function_pilot_catalog")
DEFAULT_CATALOG_RESULTS = Path("results/function_pilot/catalog")
CATALOG_SUBSAMPLE_STRIDE = 20
CATALOG_MIN_ORF_AA = 50
CATALOG_REF_PIDENT = 90.0
CATALOG_REF_QCOV = 80.0
CATALOG_ORF_PIDENT = 40.0
CATALOG_ORF_QCOV = 50.0
CATALOG_COVERAGE_PRECISIONS = (0.5, 0.8)
STRING_SEQUENCE_URL = (
    "https://stringdb-downloads.org/download/protein.sequences.v12.5/"
    "{taxid}.protein.sequences.v12.5.fa.gz"
)
STRING_INFO_URL = (
    "https://stringdb-downloads.org/download/protein.info.v12.5/"
    "{taxid}.protein.info.v12.5.txt.gz"
)
STRING_LINKS_URL = (
    "https://stringdb-downloads.org/download/protein.links.detailed.v12.5/"
    "{taxid}.protein.links.detailed.v12.5.txt.gz"
)
STRING_ALIAS_URL = (
    "https://stringdb-downloads.org/download/protein.aliases.v12.5/"
    "{taxid}.protein.aliases.v12.5.txt.gz"
)
QUICKGO_TAXON_URL = (
    "https://www.ebi.ac.uk/QuickGO/services/annotation/downloadSearch"
    "?taxonId={taxid}&taxonUsage=exact&downloadLimit=100000"
)

# Extra QuickGO taxa whose UniProt ACs still map to the STRING strain.
EXTRA_GO_TAXON: dict[str, tuple[str, ...]] = {
    "511145": ("83333",),
}

# Representative STRING v12.5 strain per ZymoBIOMICS even bacterium.
ZYMO_BACTERIA: tuple[tuple[str, str, str], ...] = (
    ("Bacillus_subtilis", "224308", "Bacillus_subtilis_complete_genome.fasta"),
    ("Enterococcus_faecalis", "226185", "Enterococcus_faecalis_complete_genome.fasta"),
    ("Escherichia_coli", "511145", "Escherichia_coli_complete_genome.fasta"),
    ("Lactobacillus_fermentum", "1613", "Lactobacillus_fermentum_complete_genome.fasta"),
    ("Listeria_monocytogenes", "169963", "Listeria_monocytogenes_complete_genome.fasta"),
    ("Pseudomonas_aeruginosa", "208964", "Pseudomonas_aeruginosa_complete_genome.fasta"),
    ("Salmonella_enterica", "99287", "Salmonella_enterica_complete_genome.fasta"),
    ("Staphylococcus_aureus", "93061", "Staphylococcus_aureus_complete_genome.fasta"),
)
