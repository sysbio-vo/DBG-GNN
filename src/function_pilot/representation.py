"""Frozen ESM-2 50-vs-200 crop check. No H-net, no GNN, no fine-tuning."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, f1_score
from sklearn.neighbors import NearestNeighbors

from family_feasibility.catalog import (
    load_cutoffs_table,
    parse_clans,
    parse_domtblout,
    parse_hmm_cutoffs,
    write_cutoffs_table,
)
from family_feasibility.categories import classify_hits, gold_for_interval
from function_pilot.config import (
    AMI_EMBEDDING_MARGIN,
    AMI_LENGTH_GAP,
    CLUSTER_MIN_SIZE,
    DEFAULT_PFAM_DIR,
    DEFAULT_REPR_DIR,
    DEFAULT_REPR_RESULTS,
    DEFAULT_WORK_DIR,
    ESM_BATCH,
    ESM_CHECKPOINT,
    ESM_LAYER,
    HMMER_BIN,
    INNER_CROP_AA,
    KNN_K,
    MIN_TRAIN_TERM,
    OUTER_CROP_AA,
    PFAM_CLANS_URL,
    PFAM_HMM_URL,
    SEED,
    TRAIN_FRAC,
    VAL_FRAC,
)
from function_pilot.decide import decide_representation
from function_pilot.fragments import MatchedCrop, make_matched_crops
from function_pilot.io_string import load_sequences
from function_pilot.metrics import coverage_at_precision, score_pack
from function_pilot.models import kmer_matrix
from function_pilot.pipeline import _read_labels
from function_pilot.splits import (
    assert_split_integrity,
    assign_splits,
    cluster_proteins,
    find_mmseqs,
    write_fasta,
)

LOGGER = logging.getLogger(__name__)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def find_hmmsearch() -> Path:
    which = shutil.which("hmmsearch")
    if which:
        return Path(which)
    if HMMER_BIN.exists():
        return HMMER_BIN
    raise FileNotFoundError(
        "hmmsearch not found. Install HMMER 3.4 or point HMMER_BIN at the binary."
    )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("downloading %s -> %s", url, dest)
    urllib.request.urlretrieve(url, dest)


def ensure_pfam(pfam_dir: Path) -> tuple[Path, Path]:
    """Return (Pfam-A.hmm, clans TSV). Download if missing; do not invent families."""
    pfam_dir.mkdir(parents=True, exist_ok=True)
    hmm = pfam_dir / "Pfam-A.hmm"
    hmm_gz = pfam_dir / "Pfam-A.hmm.gz"
    clans = pfam_dir / "Pfam-A.clans.tsv.gz"
    if not hmm.exists():
        if not hmm_gz.exists() or hmm_gz.stat().st_size < 1_000_000:
            _download(PFAM_HMM_URL, hmm_gz)
        LOGGER.info("decompressing %s", hmm_gz)
        subprocess.run(["gunzip", "-k", "-f", str(hmm_gz)], check=True)
    if not clans.exists() or clans.stat().st_size < 1000:
        _download(PFAM_CLANS_URL, clans)
    if not hmm.exists() or hmm.stat().st_size < 1_000_000:
        raise FileNotFoundError(f"Pfam-A.hmm missing or empty in {pfam_dir}")
    if not clans.exists():
        raise FileNotFoundError(f"Pfam-A.clans.tsv.gz missing in {pfam_dir}")
    return hmm, clans


def run_hmmer(
    fasta: Path,
    hmm: Path,
    out_dir: Path,
    threads: int,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hits = out_dir / "hits.domtbl"
    cutoffs = out_dir / "cutoffs.tsv"
    if not cutoffs.exists():
        LOGGER.info("parsing HMM gathering cutoffs")
        write_cutoffs_table(parse_hmm_cutoffs(hmm), cutoffs)
    if hits.exists() and hits.stat().st_size > 1000:
        LOGGER.info("reusing %s", hits)
        return hits, cutoffs
    hmmsearch = find_hmmsearch()
    log = out_dir / "hmmsearch.log"
    command = [
        str(hmmsearch),
        "--cpu",
        str(threads),
        "--cut_nc",
        "--noali",
        "-o",
        "/dev/null",
        "--domtblout",
        str(hits),
        str(hmm),
        str(fasta),
    ]
    LOGGER.info("%s", " ".join(command))
    with open(log, "w", encoding="utf-8") as handle:
        subprocess.run(command, check=True, stderr=handle)
    return hits, cutoffs


def aa_interval(start: int, end: int) -> tuple[int, int]:
    """0-based half-open fragment → 1-based inclusive HMMER coordinates."""
    return start + 1, end


def pool_by_protein(
    protein_ids: list[str],
    vectors: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, protein_id in enumerate(protein_ids):
        groups[protein_id].append(index)
    proteins = sorted(groups)
    pooled = np.stack([vectors[groups[protein]].mean(axis=0) for protein in proteins])
    return proteins, pooled


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


def cluster_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mapped = np.empty_like(y_pred)
    for cluster in np.unique(y_pred):
        mask = y_pred == cluster
        labels, counts = np.unique(y_true[mask], return_counts=True)
        mapped[mask] = labels[counts.argmax()]
    return float(f1_score(y_true, mapped, average="macro", zero_division=0))


def cluster_coverage(y_pred: np.ndarray, min_size: int) -> float:
    counts = Counter(y_pred.tolist())
    if not len(y_pred):
        return 0.0
    return float(np.mean([counts[label] >= min_size for label in y_pred]))


def kmeans_scores(
    vectors: np.ndarray,
    labels: list[str],
    seeds: tuple[int, ...],
    min_size: int = CLUSTER_MIN_SIZE,
) -> dict[str, float]:
    y_true = np.array(labels)
    uniq = sorted(set(labels))
    encode = {label: index for index, label in enumerate(uniq)}
    encoded = np.array([encode[label] for label in labels], dtype=np.int32)
    k = min(len(uniq), len(labels))
    if k < 2 or len(labels) < 2:
        return {
            "ami_mean": 0.0,
            "ami_sd": 0.0,
            "f1_mean": 0.0,
            "coverage_mean": 0.0,
            "k": k,
            "n": len(labels),
            "n_labels": len(uniq),
        }
    matrix = l2_normalize(np.asarray(vectors, dtype=np.float64))
    amis, f1s, covs = [], [], []
    for seed in seeds:
        pred = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(matrix)
        amis.append(adjusted_mutual_info_score(encoded, pred))
        f1s.append(cluster_f1(encoded, pred))
        covs.append(cluster_coverage(pred, min_size))
    return {
        "ami_mean": float(np.mean(amis)),
        "ami_sd": float(np.std(amis, ddof=0)),
        "f1_mean": float(np.mean(f1s)),
        "coverage_mean": float(np.mean(covs)),
        "k": k,
        "n": len(labels),
        "n_labels": len(uniq),
    }


def shuffled_ami(vectors: np.ndarray, labels: list[str], seed: int) -> float:
    rng = random.Random(seed)
    shuffled = list(labels)
    rng.shuffle(shuffled)
    return kmeans_scores(vectors, shuffled, (seed,))["ami_mean"]


def majority_cluster(cluster_of: dict[str, str], members: list[str]) -> str:
    votes = [cluster_of[member] for member in members if member in cluster_of]
    if not votes:
        raise KeyError("no cluster assignment")
    return Counter(votes).most_common(1)[0][0]


def matched_identity(inner: np.ndarray, outer: np.ndarray) -> dict[str, float]:
    """Rank of each 50 aa crop's paired 200 aa crop by cosine similarity."""
    if inner.shape[0] == 0:
        return {"mrr": 0.0, "recall_at_1": 0.0, "recall_at_5": 0.0, "n": 0}
    sim = l2_normalize(inner) @ l2_normalize(outer).T
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(len(inner))])
    return {
        "mrr": float(np.mean(1.0 / ranks)),
        "recall_at_1": float(np.mean(ranks == 1)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "median_rank": float(np.median(ranks)),
        "n": int(len(ranks)),
    }


def parent_identity(
    inner: np.ndarray,
    inner_proteins: list[str],
    outer_proteins: list[str],
    outer_pooled: np.ndarray,
) -> dict[str, float]:
    """Rank of the parent protein among protein-level 200 aa embeddings."""
    index = {protein: i for i, protein in enumerate(outer_proteins)}
    sim = l2_normalize(inner) @ l2_normalize(outer_pooled).T
    order = np.argsort(-sim, axis=1)
    ranks = []
    for i, protein in enumerate(inner_proteins):
        target = index[protein]
        ranks.append(int(np.where(order[i] == target)[0][0]) + 1)
    ranks_arr = np.array(ranks)
    return {
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "recall_at_1": float(np.mean(ranks_arr == 1)),
        "recall_at_5": float(np.mean(ranks_arr <= 5)),
        "median_rank": float(np.median(ranks_arr)),
        "n": int(len(ranks_arr)),
    }


def knn_transfer(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    k: int = KNN_K,
) -> np.ndarray:
    n_neighbors = min(k, len(train_x))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(l2_normalize(train_x))
    dist, idx = nn.kneighbors(l2_normalize(test_x))
    weights = np.maximum(1.0 - dist, 0.0)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    scores = np.zeros((len(test_x), train_y.shape[1]), dtype=np.float32)
    for row in range(len(test_x)):
        scores[row] = weights[row] @ train_y[idx[row]]
    return scores


def embed_esm(
    fragment_ids: list[str],
    sequences: list[str],
    cache_path: Path,
    batch_size: int = ESM_BATCH,
) -> np.ndarray:
    """Mean-pool last-layer residue tokens. Checkpoint is ESM_CHECKPOINT; no fallback."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=True)
        cached_ids = list(payload["ids"])
        if cached_ids == fragment_ids:
            LOGGER.info("reusing embeddings %s", cache_path)
            return payload["vectors"]
    os.environ.setdefault("TORCH_HOME", "/scratch/sysbio/dh24/torch")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "ESM-2 650M requires CUDA; no GPU is visible. "
            "Not substituting a weaker checkpoint."
        )
    try:
        import esm
    except ImportError as exc:
        raise RuntimeError(
            "fair-esm is not installed in this environment. "
            "Not substituting a weaker representation."
        ) from exc
    loader = getattr(esm.pretrained, ESM_CHECKPOINT, None)
    if loader is None:
        raise RuntimeError(
            f"checkpoint {ESM_CHECKPOINT} is not in fair-esm. "
            "Not substituting a weaker checkpoint."
        )
    LOGGER.info("loading %s layer %s", ESM_CHECKPOINT, ESM_LAYER)
    model, alphabet = loader()
    model.eval()
    try:
        model = model.cuda()
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "ESM-2 650M does not fit on this GPU. Not substituting a weaker checkpoint."
        ) from exc
    converter = alphabet.get_batch_converter()
    layer = ESM_LAYER
    rows = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            labels = fragment_ids[start:start + batch_size]
            _names, _strs, tokens = converter(list(zip(labels, batch)))
            tokens = tokens.cuda()
            try:
                out = model(tokens, repr_layers=[layer], return_contacts=False)
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    "ESM-2 650M ran out of memory during embedding. "
                    "Not substituting a weaker checkpoint."
                ) from exc
            reps = out["representations"][layer]
            for i, seq in enumerate(batch):
                rows.append(reps[i, 1:len(seq) + 1].mean(0).float().cpu().numpy())
            if start % (batch_size * 20) == 0:
                LOGGER.info("embedded %s / %s", min(start + batch_size, len(sequences)), len(sequences))
    vectors = np.stack(rows).astype(np.float32)
    np.savez_compressed(cache_path, ids=np.array(fragment_ids), vectors=vectors)
    return vectors


def _label_matrix(protein_ids: list[str], labels: dict[str, set[str]], terms: list[str]) -> np.ndarray:
    index = {term: i for i, term in enumerate(terms)}
    matrix = np.zeros((len(protein_ids), len(terms)), dtype=np.float32)
    for row, protein_id in enumerate(protein_ids):
        for term in labels.get(protein_id, ()):
            col = index.get(term)
            if col is not None:
                matrix[row, col] = 1.0
    return matrix


def _go_pack(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    packed = score_pack(y_true, y_score, 0.5)
    packed["coverage_p08"] = coverage_at_precision(y_true, y_score, 0.8)["coverage"]
    return {
        "macro_auprc": packed["macro_auprc"],
        "micro_auprc": packed["micro_auprc"],
        "coverage_p08": packed["coverage_p08"],
        "n": packed["n"],
        "n_terms": packed["n_terms"],
    }


def write_report(outdir: Path, metrics: dict) -> Path:
    decision = metrics["decision"]
    reason = metrics["reason"]
    clan = metrics.get("clan", {})
    family = metrics.get("family", {})
    domain = metrics.get("domain", {})
    miss = metrics.get("domain_miss", {})
    identity = metrics.get("identity", {})
    parent = metrics.get("parent_identity", {})
    go = metrics.get("go", {})
    go_domain = metrics.get("go_domain", {})
    esm = clan.get("esm", {})
    lines = [
        "# ESM-2 50-vs-200 fragment representation",
        "",
        "Frozen ESM-2 embeddings of matched 50 aa and 200 aa crops from the same "
        "Klebsiella STRING proteins. No H-net. No GNN. Parent GO is a weak label.",
        "",
        f"**{decision}** — {reason}",
        "",
        "## Checkpoint",
        "",
        f"- Model: `{metrics.get('checkpoint')}` layer {metrics.get('layer')}.",
        "- Pooling: mean of residue tokens, BOS/EOS excluded.",
        "- Fine-tuning: none.",
        f"- Device: {metrics.get('device')}.",
        "",
        "## Data",
        "",
        f"- Proteins length ≥ 200: {metrics.get('n_proteins')}.",
        f"- Crops (3 positions × 2 lengths): {metrics.get('n_crops')}.",
        f"- Proteins with a trusted Pfam family: {metrics.get('n_family')}.",
        f"- Proteins with a Pfam clan: {metrics.get('n_clan')}.",
        f"- Pfam-A models: {metrics.get('n_hmm')}.",
        "- Organism: Klebsiella pneumoniae MGH 78578 (STRING 272620). One species. GO is mostly IEA.",
        "",
        "Prior 50-vs-200 numbers in this repo are **not** clustering AMI: oracle GO "
        "0.254 vs 0.263 is graph-B macro-AUPRC; family feasibility 0.709 is assignment "
        "accuracy. This run is the representation check those numbers do not close.",
        "",
        "## A. Family and clan recovery (protein-level AMI)",
        "",
        "Mean-pooled crops per protein. k-means with k = n labels. Three seeds. Mean ± sd.",
        "",
        "| target | method | length | AMI | cluster F1 | coverage | n | n_labels |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for target, block in (("clan", clan), ("family", family)):
        for method in ("esm", "kmer", "mmseqs"):
            for length in ("50", "200"):
                row = block.get(method, {}).get(length, {})
                if not row:
                    continue
                ami = f"{row['ami_mean']:.3f} ± {row['ami_sd']:.3f}" if "ami_sd" in row else f"{row.get('ami_mean', 0):.3f}"
                lines.append(
                    f"| {target} | {method} | {length} | {ami} | "
                    f"{row.get('f1_mean', 0):.3f} | {row.get('coverage_mean', 0):.3f} | "
                    f"{row.get('n', 0)} | {row.get('n_labels', 0)} |"
                )
    lines.extend([
        "",
        f"Shuffled-label ESM AMI (50 aa, clan): {clan.get('esm_shuffle_50', 0):.3f}.",
        "",
        "## A. Domain overlap vs miss",
        "",
        "Domain rows use crops that overlap a category-A envelope. Miss rows use crops "
        "from the same single-domain proteins that do not overlap that envelope.",
        "",
        f"- Overlap 50 aa AMI: {domain.get('50', {}).get('ami_mean', 0):.3f} (n={domain.get('50', {}).get('n', 0)}).",
        f"- Overlap 200 aa AMI: {domain.get('200', {}).get('ami_mean', 0):.3f} (n={domain.get('200', {}).get('n', 0)}).",
        f"- Miss 50 aa AMI: {miss.get('50', {}).get('ami_mean', 0):.3f} (n={miss.get('50', {}).get('n', 0)}).",
        f"- Miss 200 aa AMI: {miss.get('200', {}).get('ami_mean', 0):.3f} (n={miss.get('200', {}).get('n', 0)}).",
        "",
        "## A. Window identity (not family AMI)",
        "",
        f"- Crop-matched 50→200 MRR: {identity.get('mrr', 0):.3f}; R@1 {identity.get('recall_at_1', 0):.3f}; "
        f"R@5 {identity.get('recall_at_5', 0):.3f} (n={identity.get('n', 0)}).",
        f"- Parent-protein 50→200 MRR: {parent.get('mrr', 0):.3f}; R@1 {parent.get('recall_at_1', 0):.3f}.",
        "",
        "## B. GO transfer (weak parent labels, not AMI)",
        "",
        "Clan-held-out kNN on frozen vectors. Parent MF GO, mostly IEA.",
        "",
        "| subset | method | length | macro-AUPRC | coverage@P0.8 | n |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for subset, block in (("all", go), ("domain-overlap", go_domain)):
        for method in ("esm", "kmer", "shuffle"):
            for length in ("50", "200"):
                row = block.get(method, {}).get(length, {})
                if not row:
                    continue
                lines.append(
                    f"| {subset} | {method} | {length} | {row.get('macro_auprc', 0):.3f} | "
                    f"{row.get('coverage_p08', 0):.3f} | {row.get('n', 0)} |"
                )
    lines.extend([
        "",
        "## Gate",
        "",
        f"- Pre-registered length gap: {AMI_LENGTH_GAP:.2f} AMI (200 minus 50).",
        f"- Pre-registered embedding margin vs MMseqs/3-mer: {AMI_EMBEDDING_MARGIN:.2f} AMI.",
        f"- Measured ESM clan AMI 50: {esm.get('50', {}).get('ami_mean', 0):.3f}; "
        f"200: {esm.get('200', {}).get('ami_mean', 0):.3f}.",
        "",
        "GO does not open H-net. No graph was built.",
        "",
        f"Runtime {metrics.get('seconds', 0):.1f} s.",
        "",
    ])
    path = outdir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_representation(
    workdir: Path = DEFAULT_WORK_DIR,
    outdir: Path = DEFAULT_REPR_RESULTS,
    repr_dir: Path = DEFAULT_REPR_DIR,
    pfam_dir: Path = DEFAULT_PFAM_DIR,
    mmseqs: Path | None = None,
    threads: int = 8,
    seed: int = SEED,
) -> dict:
    started = time.perf_counter()
    os.environ.setdefault("TORCH_HOME", "/scratch/sysbio/dh24/torch")
    Path(os.environ["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)
    seeds = (seed, seed + 1, seed + 2)
    repr_dir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    mmseqs = mmseqs or find_mmseqs()

    sequences = load_sequences(workdir / "labeled.fasta")
    go_labels = _read_labels(workdir / "labels.tsv")
    long_seqs = {pid: seq for pid, seq in sequences.items() if len(seq) >= OUTER_CROP_AA}
    crops = make_matched_crops(long_seqs, INNER_CROP_AA, OUTER_CROP_AA)
    if not crops:
        raise SystemExit("no proteins of length ≥ 200")

    fasta = repr_dir / "proteins.fasta"
    write_fasta(fasta, long_seqs)
    try:
        hmm, clans_path = ensure_pfam(pfam_dir)
        hits_path, cutoffs_path = run_hmmer(fasta, hmm, repr_dir, threads)
    except (FileNotFoundError, subprocess.CalledProcessError, OSError) as exc:
        metrics = {
            "decision": "CONDITIONAL GO",
            "reason": (
                "Pfam-A or HMMER was unavailable, so family AMI was not measured "
                f"({exc}). Do not train H-net or a GNN."
            ),
            "n_proteins": len(long_seqs),
            "n_crops": len(crops),
            "checkpoint": ESM_CHECKPOINT,
            "layer": ESM_LAYER,
            "seconds": time.perf_counter() - started,
        }
        _write_json(outdir / "metrics.json", metrics)
        write_report(outdir, metrics)
        return metrics

    cutoffs = load_cutoffs_table(cutoffs_path)
    clans = parse_clans(clans_path)
    hits = parse_domtblout(hits_path, cutoffs, clans)
    family_of: dict[str, str] = {}
    clan_of: dict[str, str] = {}
    calls = {}
    for protein_id, sequence in long_seqs.items():
        call = classify_hits(hits.get(protein_id, []), len(sequence), False)
        calls[protein_id] = call
        if call.best_family:
            family_of[protein_id] = call.best_family
            clan_name = clans.get(call.best_family)
            if not clan_name:
                for hit in hits.get(protein_id, []):
                    if hit.family == call.best_family and hit.clan:
                        clan_name = hit.clan
                        break
            if clan_name:
                clan_of[protein_id] = clan_name

    inner_ids = [crop.inner.fragment_id for crop in crops]
    outer_ids = [crop.outer.fragment_id for crop in crops]
    inner_seq = [crop.inner.sequence for crop in crops]
    outer_seq = [crop.outer.sequence for crop in crops]
    all_ids = inner_ids + outer_ids
    all_seq = inner_seq + outer_seq
    vectors = embed_esm(all_ids, all_seq, repr_dir / "esm650m.npz")
    inner_vec = vectors[:len(crops)]
    outer_vec = vectors[len(crops):]
    inner_proteins = [crop.protein_id for crop in crops]
    outer_proteins = inner_proteins
    inner_pooled_ids, inner_pooled = pool_by_protein(inner_proteins, inner_vec)
    outer_pooled_ids, outer_pooled = pool_by_protein(outer_proteins, outer_vec)

    kmer_inner = np.asarray(kmer_matrix(inner_seq).toarray(), dtype=np.float32)
    kmer_outer = np.asarray(kmer_matrix(outer_seq).toarray(), dtype=np.float32)
    _, kmer_inner_pooled = pool_by_protein(inner_proteins, kmer_inner)
    _, kmer_outer_pooled = pool_by_protein(outer_proteins, kmer_outer)

    def _subset_pool(pooled_ids: list[str], pooled: np.ndarray, keep: dict[str, str]) -> tuple[np.ndarray, list[str], list[str]]:
        labels = []
        rows = []
        proteins = []
        for protein, vector in zip(pooled_ids, pooled):
            label = keep.get(protein)
            if not label:
                continue
            proteins.append(protein)
            labels.append(label)
            rows.append(vector)
        return np.stack(rows), proteins, labels

    clan: dict = {"esm": {}, "kmer": {}, "mmseqs": {}}
    family: dict = {"esm": {}, "kmer": {}, "mmseqs": {}}
    inner_clan_x, inner_clan_p, inner_clan_y = _subset_pool(inner_pooled_ids, inner_pooled, clan_of)
    outer_clan_x, outer_clan_p, outer_clan_y = _subset_pool(outer_pooled_ids, outer_pooled, clan_of)
    inner_fam_x, inner_fam_p, inner_fam_y = _subset_pool(inner_pooled_ids, inner_pooled, family_of)
    outer_fam_x, outer_fam_p, outer_fam_y = _subset_pool(outer_pooled_ids, outer_pooled, family_of)
    kmer_inner_clan, _, _ = _subset_pool(inner_pooled_ids, kmer_inner_pooled, clan_of)
    kmer_outer_clan, _, _ = _subset_pool(outer_pooled_ids, kmer_outer_pooled, clan_of)
    kmer_inner_fam, _, _ = _subset_pool(inner_pooled_ids, kmer_inner_pooled, family_of)
    kmer_outer_fam, _, _ = _subset_pool(outer_pooled_ids, kmer_outer_pooled, family_of)

    clan["esm"]["50"] = kmeans_scores(inner_clan_x, inner_clan_y, seeds)
    clan["esm"]["200"] = kmeans_scores(outer_clan_x, outer_clan_y, seeds)
    clan["kmer"]["50"] = kmeans_scores(kmer_inner_clan, inner_clan_y, seeds)
    clan["kmer"]["200"] = kmeans_scores(kmer_outer_clan, outer_clan_y, seeds)
    family["esm"]["50"] = kmeans_scores(inner_fam_x, inner_fam_y, seeds)
    family["esm"]["200"] = kmeans_scores(outer_fam_x, outer_fam_y, seeds)
    family["kmer"]["50"] = kmeans_scores(kmer_inner_fam, inner_fam_y, seeds)
    family["kmer"]["200"] = kmeans_scores(kmer_outer_fam, outer_fam_y, seeds)
    clan["esm_shuffle_50"] = shuffled_ami(inner_clan_x, inner_clan_y, seed)

    mmseqs_dir = repr_dir / "mmseqs"
    mmseqs_dir.mkdir(exist_ok=True)
    inner_map = {crop.inner.fragment_id: crop.inner.sequence for crop in crops}
    outer_map = {crop.outer.fragment_id: crop.outer.sequence for crop in crops}
    inner_clusters = cluster_proteins(inner_map, mmseqs_dir / "inner", mmseqs, threads=threads)
    outer_clusters = cluster_proteins(outer_map, mmseqs_dir / "outer", mmseqs, threads=threads)
    by_protein_inner: dict[str, list[str]] = defaultdict(list)
    by_protein_outer: dict[str, list[str]] = defaultdict(list)
    for crop in crops:
        by_protein_inner[crop.protein_id].append(crop.inner.fragment_id)
        by_protein_outer[crop.protein_id].append(crop.outer.fragment_id)

    def _mmseqs_ami(keep: dict[str, str], by_protein: dict[str, list[str]], clusters: dict[str, str]) -> dict:
        labels = []
        assigned = []
        for protein, label in keep.items():
            members = by_protein.get(protein)
            if not members:
                continue
            labels.append(label)
            assigned.append(majority_cluster(clusters, members))
        uniq = sorted(set(assigned))
        encode_c = {name: i for i, name in enumerate(uniq)}
        encode_y = {name: i for i, name in enumerate(sorted(set(labels)))}
        pred = np.array([encode_c[name] for name in assigned])
        truth = np.array([encode_y[name] for name in labels])
        return {
            "ami_mean": float(adjusted_mutual_info_score(truth, pred)),
            "ami_sd": 0.0,
            "f1_mean": cluster_f1(truth, pred),
            "coverage_mean": cluster_coverage(pred, CLUSTER_MIN_SIZE),
            "k": len(uniq),
            "n": len(labels),
            "n_labels": len(encode_y),
        }

    clan["mmseqs"]["50"] = _mmseqs_ami(clan_of, by_protein_inner, inner_clusters)
    clan["mmseqs"]["200"] = _mmseqs_ami(clan_of, by_protein_outer, outer_clusters)
    family["mmseqs"]["50"] = _mmseqs_ami(family_of, by_protein_inner, inner_clusters)
    family["mmseqs"]["200"] = _mmseqs_ami(family_of, by_protein_outer, outer_clusters)

    domain_rows = {"50": {"vec": [], "prot": [], "lab": []}, "200": {"vec": [], "prot": [], "lab": []}}
    miss_rows = {"50": {"vec": [], "prot": [], "lab": []}, "200": {"vec": [], "prot": [], "lab": []}}
    for crop, ivec, ovec in zip(crops, inner_vec, outer_vec):
        call = calls[crop.protein_id]
        family_label = family_of.get(crop.protein_id)
        for length, frag, vec in (("50", crop.inner, ivec), ("200", crop.outer, ovec)):
            aa_start, aa_end = aa_interval(frag.start, frag.end)
            gold = gold_for_interval(call, aa_start, aa_end)
            if gold["status"] == "domain" and gold["family"]:
                domain_rows[length]["vec"].append(vec)
                domain_rows[length]["prot"].append(crop.protein_id)
                domain_rows[length]["lab"].append(gold["family"])
            elif gold["status"] == "single_family_gene" and family_label:
                miss_rows[length]["vec"].append(vec)
                miss_rows[length]["prot"].append(crop.protein_id)
                miss_rows[length]["lab"].append(family_label)

    def _domain_ami(store: dict) -> dict:
        out = {}
        for length, payload in store.items():
            if len(payload["lab"]) < 2:
                out[length] = {"ami_mean": 0.0, "ami_sd": 0.0, "n": len(payload["lab"]), "n_labels": 0}
                continue
            proteins, pooled = pool_by_protein(payload["prot"], np.stack(payload["vec"]))
            label_of = {}
            for protein, label in zip(payload["prot"], payload["lab"]):
                label_of.setdefault(protein, label)
            out[length] = kmeans_scores(pooled, [label_of[p] for p in proteins], seeds)
        return out

    domain = _domain_ami(domain_rows)
    domain_miss = _domain_ami(miss_rows)
    identity = matched_identity(inner_vec, outer_vec)
    parent = parent_identity(inner_vec, inner_proteins, outer_pooled_ids, outer_pooled)

    # GO: clan split on proteins that have GO and a clan (else own family / protein id)
    split_cluster = {}
    for protein in inner_pooled_ids:
        split_cluster[protein] = clan_of.get(protein) or f"noclan:{family_of.get(protein, protein)}"
    split_of = assign_splits(split_cluster, seed, TRAIN_FRAC, VAL_FRAC)
    assert_split_integrity(split_cluster, split_of)
    go_proteins = [p for p in inner_pooled_ids if p in go_labels]
    train_ids = [p for p in go_proteins if split_of[p] == "train"]
    test_ids = [p for p in go_proteins if split_of[p] == "test"]
    inner_index = {p: i for i, p in enumerate(inner_pooled_ids)}
    outer_index = {p: i for i, p in enumerate(outer_pooled_ids)}
    train_terms = [
        term
        for term, count in Counter(term for pid in train_ids for term in go_labels[pid]).items()
        if count >= MIN_TRAIN_TERM
    ]
    train_y = _label_matrix(train_ids, go_labels, train_terms)
    test_y = _label_matrix(test_ids, go_labels, train_terms)
    go = {"esm": {}, "kmer": {}, "shuffle": {}}
    go_domain = {"esm": {}, "kmer": {}, "shuffle": {}}
    rng = random.Random(seed)
    shuffle_order = list(range(len(train_ids)))
    rng.shuffle(shuffle_order)
    train_y_shuffle = train_y[shuffle_order]

    overlap_proteins = set(domain_rows["50"]["prot"])
    test_domain_ids = [p for p in test_ids if p in overlap_proteins]
    test_domain_y = _label_matrix(test_domain_ids, go_labels, train_terms)

    for length, pooled, index in (("50", inner_pooled, inner_index), ("200", outer_pooled, outer_index)):
        train_x = np.stack([pooled[index[p]] for p in train_ids])
        test_x = np.stack([pooled[index[p]] for p in test_ids])
        go["esm"][length] = _go_pack(test_y, knn_transfer(train_x, train_y, test_x))
        go["shuffle"][length] = _go_pack(test_y, knn_transfer(train_x, train_y_shuffle, test_x))
        kmer_pooled = kmer_inner_pooled if length == "50" else kmer_outer_pooled
        train_k = np.stack([kmer_pooled[index[p]] for p in train_ids])
        test_k = np.stack([kmer_pooled[index[p]] for p in test_ids])
        go["kmer"][length] = _go_pack(test_y, knn_transfer(train_k, train_y, test_k))
        if test_domain_ids and train_terms:
            test_xd = np.stack([pooled[index[p]] for p in test_domain_ids])
            test_kd = np.stack([kmer_pooled[index[p]] for p in test_domain_ids])
            go_domain["esm"][length] = _go_pack(test_domain_y, knn_transfer(train_x, train_y, test_xd))
            go_domain["kmer"][length] = _go_pack(test_domain_y, knn_transfer(train_k, train_y, test_kd))
            go_domain["shuffle"][length] = _go_pack(
                test_domain_y, knn_transfer(train_x, train_y_shuffle, test_xd)
            )

    esm_50 = clan["esm"]["50"]["ami_mean"]
    esm_200 = clan["esm"]["200"]["ami_mean"]
    mm_50 = clan["mmseqs"]["50"]["ami_mean"]
    km_50 = clan["kmer"]["50"]["ami_mean"]
    decision, reason = decide_representation(esm_50, esm_200, mm_50, km_50, len(inner_clan_y))

    metrics = {
        "decision": decision,
        "reason": reason,
        "checkpoint": ESM_CHECKPOINT,
        "layer": ESM_LAYER,
        "device": "cuda",
        "n_proteins": len(long_seqs),
        "n_crops": len(crops),
        "n_family": len(family_of),
        "n_clan": len(clan_of),
        "n_hmm": len(cutoffs),
        "n_go_train": len(train_ids),
        "n_go_test": len(test_ids),
        "n_go_terms": len(train_terms),
        "clan": clan,
        "family": family,
        "domain": domain,
        "domain_miss": domain_miss,
        "identity": identity,
        "parent_identity": parent,
        "go": go,
        "go_domain": go_domain,
        "seconds": time.perf_counter() - started,
    }
    _write_json(outdir / "metrics.json", metrics)
    write_report(outdir, metrics)
    LOGGER.info("%s — %s", decision, reason)
    return metrics
