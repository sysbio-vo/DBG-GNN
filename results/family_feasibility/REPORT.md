# Family-assignment feasibility

This report separates real sequences from simulated fragmentation.
Reference proteins and the Kyiv MetaSUB assembly are real.
Contigs at mean lengths 2 kb and 15 kb are random cuts of those reference chromosomes, then re-called with pyrodigal in metagenomic mode.
They are not a metagenome.
Gold labels exist only for the cuts: the Pfam family of the full-length RefSeq protein on a held-out genome.
That label is hidden from every model.
It is the full-length Pfam call, not an independent biochemical assay.

## How categories were assigned

Hits come from HMMER 3.4 `hmmsearch --cut_nc` against Pfam-A (30,134 models).
A trusted domain scores at or above that family's domain gathering threshold and covers at least half of the model.
Competing hits must also clear that gathering threshold, overlap by half of the shorter envelope, and score at least 0.9 times the best overlapping hit.
Same clan means category B. Different clans, or a family with no clan, means category C.
Two non-overlapping trusted domains stay category A.
Proteins under 50 amino acids, and partial ORFs with no trusted domain, are category E.
A long protein with no trusted domain is category D.
Hypothetical-protein counts are not used.

## A. Prevalence

| dataset | genes | A | B | C | D | E | partial | neighbor | confident neighbor | B+C | B+C with confident neighbor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frag_15000 | 32894 | 80.5% | 2.1% | 0.1% | 11.5% | 5.9% | 11.1% | 32740 | 30666 | 694 | 663 |
| frag_2000 | 43839 | 65.3% | 1.5% | 0.0% | 6.9% | 26.4% | 54.5% | 37806 | 30440 | 656 | 503 |
| kyiv | 222393 | 9.1% | 0.2% | 0.0% | 1.3% | 89.4% | 97.3% | 23747 | 5343 | 520 | 55 |
| refseq | 30562 | 84.3% | 2.2% | 0.1% | 11.5% | 1.9% | 0.0% | 30562 | 29520 | 701 | 682 |

Kyiv contigs in the assembly: 451252.
Contigs shorter than 90 bp were not gene-called: 190634.
Those contigs cannot contain the 50-residue minimum used here, so they add no category A–D genes.

Among proteins of at least 50 residues, B+C is 2.3% on complete RefSeq proteins and 0.3% on the Kyiv assembly.
The RefSeq figure is the rate of genuine gathering-threshold competition on complete genes.
The Kyiv figure is dominated by very short contigs (N50 211 bp) and is the rate at which this shallow assembly presents a family choice.

### Sensitivity

Recounts below change the coverage cutoff or the score ratio. The search itself is unchanged.

- `cov0.3_ratio0.8`: refseq B+C 4.6% (n=30562); kyiv B+C 0.6% (n=222393); frag_2000 B+C 3.2% (n=43839)
- `cov0.3_ratio0.9`: refseq B+C 2.4% (n=30562); kyiv B+C 0.3% (n=222393); frag_2000 B+C 1.7% (n=43839)
- `cov0.3_ratio0.95`: refseq B+C 1.2% (n=30562); kyiv B+C 0.2% (n=222393); frag_2000 B+C 0.8% (n=43839)
- `cov0.5_ratio0.8`: refseq B+C 4.3% (n=30562); kyiv B+C 0.4% (n=222393); frag_2000 B+C 2.8% (n=43839)
- `cov0.5_ratio0.95`: refseq B+C 1.1% (n=30562); kyiv B+C 0.1% (n=222393); frag_2000 B+C 0.7% (n=43839)
- `cov0.7_ratio0.8`: refseq B+C 3.9% (n=30562); kyiv B+C 0.3% (n=222393); frag_2000 B+C 2.4% (n=43839)
- `cov0.7_ratio0.9`: refseq B+C 2.1% (n=30562); kyiv B+C 0.2% (n=222393); frag_2000 B+C 1.3% (n=43839)
- `cov0.7_ratio0.95`: refseq B+C 1.0% (n=30562); kyiv B+C 0.1% (n=222393); frag_2000 B+C 0.6% (n=43839)
- `nc_competitors`: refseq B+C 2.3% (n=30562); kyiv B+C 0.2% (n=222393); frag_2000 B+C 1.5% (n=43839)

## B. Does context resolve ambiguity?

Predictive numbers are leave-one-genome-out on `frag_2000`.
Neighbors contribute only their own observed Pfam calls.
The co-occurrence table is fit on category-A genes of the other genomes.

```
{
  "both_right": 14,
  "rescued": 1,
  "both_wrong": 6,
  "prior_agrees_with_wrong_hit": 2,
  "n": 21
}
```

On category D genes that still have a gold family and a confident neighbor, the sequence models abstain. An open neighbor shortlist, which is allowed to name families that did not hit the query, has this top-1 and top-5 rate:

```
{
  "n": 21,
  "top1": 0.0,
  "top5": 0.14285714285714285
}
```

Rescued means the top Pfam hit was wrong and the neighbor re-rank was right.
Misled means the top hit was right and the neighbor re-rank was wrong.
Genes with no confidently annotated neighbor are counted separately and are not called rescues.
On this slice the neighbor model rescued 1 gene and misled 0. The frequency prior, which does not see the locus, was right more often than the neighbor model (16 of 21 versus 15 of 21).

The same co-occurrence model was also applied to the 701 complete RefSeq proteins that are themselves category B or C. There is no external gold family for those proteins, so this only measures whether neighbors disagree with the higher-scoring family in the competing region. Of 682 with a confidently annotated neighbor, the neighbor model picked that higher-scoring family 431 times, picked another rival 39 times, and picked a family outside the conflict 212 times. Neighbors changed the competing call in 39 of 682 genes. Counts are in `natural_bc_neighbors.json`.

## C. Baselines

Sequence is the top gathering-threshold hit.
Neighbor re-ranks those candidates by training-genome co-occurrence.
Prior re-ranks them by how common the family is in the other genomes, with no locus.
Homolog is the category-A family of the best other-genome protein at ≥30% identity over ≥50 residues and E-value ≤ 1e-5.
Homolog assignments loaded: 73161.
Logistic regression uses the same scores, the neighbor conditional, the prior, the homolog flag, and simple gene features. It does not see the gold accession.
Macro-F1 is the unweighted mean over families present in the slice. It can sit above accuracy when many genes of an otherwise recognized family are partial and unscored, because those errors are diluted across families that still have correct members. Accuracy is the gene-level number.

| slice | n | sequence acc | sequence F1 | neighbor acc | prior acc | homolog acc | logistic acc | gnn acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all_gold | 27257 | 0.709 | 0.840 | 0.709 | 0.709 | 0.434 | 0.709 | 0.709 |
| observed_A | 19547 | 0.987 | 0.991 | 0.987 | 0.987 | 0.482 | 0.987 | 0.987 |
| observed_B | 43 | 0.605 | 0.614 | 0.605 | 0.605 | 0.326 | 0.605 | 0.558 |
| observed_C | 2 | 0.000 | 0.000 | 0.500 | 1.000 | 0.500 | 0.500 | 0.500 |
| observed_BC | 45 | 0.578 | 0.598 | 0.600 | 0.622 | 0.333 | 0.600 | 0.556 |
| observed_BC_with_neighbor | 21 | 0.667 | 0.684 | 0.714 | 0.762 | 0.333 | 0.714 | 0.619 |
| observed_D | 30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 |
| observed_E | 7635 | 0.000 | 0.000 | 0.000 | 0.000 | 0.311 | 0.000 | 0.000 |
| partial_BC | 45 | 0.578 | 0.598 | 0.600 | 0.622 | 0.333 | 0.600 | 0.556 |
| held_out_family | 5999 | 0.741 | 0.856 | 0.741 | 0.740 | 0.000 | 0.741 | 0.741 |
| no_confident_neighbor | 8252 | 0.552 | 0.674 | 0.552 | 0.552 | 0.375 | 0.552 | 0.552 |
| low_contig | 10870 | 0.532 | 0.676 | 0.532 | 0.532 | 0.390 | 0.532 | 0.532 |
| high_contig | 825 | 0.927 | 0.930 | 0.927 | 0.926 | 0.487 | 0.927 | 0.927 |

### Same models on mean-15 kb contigs

| slice | n | sequence acc | sequence F1 | neighbor acc | prior acc | homolog acc | logistic acc | gnn acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all_gold | 18373 | 0.942 | 0.960 | 0.942 | 0.942 | 0.493 | 0.942 | 0.942 |
| observed_A | 17332 | 0.998 | 0.998 | 0.998 | 0.998 | 0.504 | 0.998 | 0.998 |
| observed_B | 8 | 0.875 | 0.857 | 0.750 | 1.000 | 0.125 | 0.875 | 0.875 |
| observed_C | 2 | 0.500 | 0.667 | 0.500 | 1.000 | 1.000 | 0.500 | 0.500 |
| observed_BC | 10 | 0.800 | 0.833 | 0.700 | 1.000 | 0.300 | 0.800 | 0.800 |
| observed_BC_with_neighbor | 10 | 0.800 | 0.833 | 0.700 | 1.000 | 0.300 | 0.800 | 0.800 |
| observed_D | 22 | 0.000 | 0.000 | 0.000 | 0.000 | 0.091 | 0.000 | 0.000 |
| observed_E | 1009 | 0.000 | 0.000 | 0.000 | 0.000 | 0.307 | 0.000 | 0.000 |
| partial_BC | 8 | 0.750 | 0.810 | 0.750 | 1.000 | 0.375 | 0.750 | 0.750 |
| complete_BC | 2 | 1.000 | 1.000 | 0.500 | 1.000 | 0.000 | 1.000 | 1.000 |
| held_out_family | 3957 | 0.940 | 0.966 | 0.940 | 0.940 | 0.000 | 0.940 | 0.940 |
| no_confident_neighbor | 1039 | 0.779 | 0.812 | 0.779 | 0.778 | 0.345 | 0.778 | 0.779 |
| low_contig | 306 | 0.536 | 0.562 | 0.536 | 0.536 | 0.399 | 0.536 | 0.536 |
| high_contig | 15326 | 0.965 | 0.972 | 0.965 | 0.965 | 0.502 | 0.965 | 0.965 |

### Bacillota held out together

| slice | n | sequence acc | sequence F1 | neighbor acc | prior acc | homolog acc | logistic acc | gnn acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all_gold | 6200 | 0.736 | 0.846 | 0.736 | 0.736 | 0.508 | 0.736 | 0.736 |
| observed_A | 4640 | 0.983 | 0.985 | 0.983 | 0.983 | 0.547 | 0.983 | 0.983 |
| observed_B | 9 | 0.444 | 0.444 | 0.444 | 0.556 | 0.556 | 0.444 | 0.444 |
| observed_C | 1 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| observed_BC | 10 | 0.400 | 0.400 | 0.400 | 0.600 | 0.600 | 0.500 | 0.400 |
| observed_BC_with_neighbor | 6 | 0.500 | 0.500 | 0.500 | 0.667 | 0.667 | 0.667 | 0.500 |
| observed_D | 6 | 0.000 | 0.000 | 0.000 | 0.000 | 0.333 | 0.000 | 0.000 |
| observed_E | 1544 | 0.000 | 0.000 | 0.000 | 0.000 | 0.391 | 0.000 | 0.000 |
| partial_BC | 10 | 0.400 | 0.400 | 0.400 | 0.600 | 0.600 | 0.500 | 0.400 |
| held_out_family | 1630 | 0.799 | 0.874 | 0.799 | 0.799 | 0.120 | 0.799 | 0.799 |
| no_confident_neighbor | 1631 | 0.557 | 0.658 | 0.557 | 0.557 | 0.459 | 0.557 | 0.557 |
| low_contig | 2296 | 0.551 | 0.658 | 0.551 | 0.551 | 0.479 | 0.551 | 0.551 |
| high_contig | 176 | 0.938 | 0.942 | 0.938 | 0.932 | 0.466 | 0.938 | 0.938 |

### Per held-out genome, category B/C with a confident neighbor

| genome | n | sequence | neighbor | logistic | gnn |
| --- | ---: | ---: | ---: | ---: | ---: |
| GCF_000005845.2 | 4 | 0.750 | 1.000 | 0.750 | 0.500 |
| GCF_000006765.1 | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| GCF_000008525.1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| GCF_000009045.1 | 4 | 0.250 | 0.250 | 0.500 | 0.500 |
| GCF_000009725.1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| GCF_000011065.1 | 7 | 0.714 | 0.714 | 0.714 | 0.714 |
| GCF_000013425.1 | 2 | 1.000 | 1.000 | 1.000 | 0.500 |
| GCF_000195955.2 | 2 | 0.500 | 0.500 | 0.500 | 0.500 |

Mean accuracy across genomes with at least 5 such genes:

```
{
  "sequence": {
    "mean_accuracy": 0.7142857142857143,
    "std_accuracy": 0.0,
    "n_genomes": 1
  },
  "neighbor": {
    "mean_accuracy": 0.7142857142857143,
    "std_accuracy": 0.0,
    "n_genomes": 1
  },
  "logistic": {
    "mean_accuracy": 0.7142857142857143,
    "std_accuracy": 0.0,
    "n_genomes": 1
  },
  "gnn": {
    "mean_accuracy": 0.7142857142857143,
    "std_accuracy": 0.0,
    "n_genomes": 1
  }
}
```

## D. Message passing

The GNN is a two-layer mean aggregator on the candidate families, the neighbors' families, co-occurrence edges, and shared-clan edges.
It is trained on the same candidate lists as the logistic model.
There is no sequence-conditioned edge operator.
Pooled accuracy gain of the GNN over the better non-GNN model on B/C genes with a neighbor: -0.09523809523809523.
Fraction of held-out genomes where that gain was positive: 0.0.

## E. Examples

```
{
  "rescued": [
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_682|5",
      "genome_id": "GCF_000005845.2",
      "gold": "PF01546",
      "sequence": "PF07687",
      "neighbor": "PF01546",
      "prior": "PF01546",
      "homolog": null,
      "logistic": "PF07687",
      "gnn": "PF07687",
      "n_confident_neighbors": 1,
      "partial": true,
      "length_aa": 209
    }
  ],
  "misled": [],
  "both_wrong": [
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_2043|0",
      "genome_id": "GCF_000005845.2",
      "gold": "PF00696",
      "sequence": "PF22468",
      "neighbor": "PF22468",
      "prior": "PF01842",
      "homolog": "PF00696",
      "logistic": "PF22468",
      "gnn": "PF22468",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 154
    },
    {
      "gene_id": "frag_2000|GCF_000006765.1|m2000_NC_002516.2_2184|1",
      "genome_id": "GCF_000006765.1",
      "gold": "PF12679",
      "sequence": "PF13346",
      "neighbor": "PF13346",
      "prior": "PF13346",
      "homolog": null,
      "logistic": "PF13346",
      "gnn": "PF13346",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 223
    },
    {
      "gene_id": "frag_2000|GCF_000009045.1|m2000_NC_000964.3_682|0",
      "genome_id": "GCF_000009045.1",
      "gold": "PF13426",
      "sequence": "PF13188",
      "neighbor": "PF13188",
      "prior": "PF13426",
      "homolog": null,
      "logistic": "PF13188",
      "gnn": "PF13188",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 99
    },
    {
      "gene_id": "frag_2000|GCF_000009045.1|m2000_NC_000964.3_831|1",
      "genome_id": "GCF_000009045.1",
      "gold": "PF02163",
      "sequence": "PF17820",
      "neighbor": "PF17820",
      "prior": "PF13180",
      "homolog": "PF02163",
      "logistic": "PF17820",
      "gnn": "PF17820",
      "n_confident_neighbors": 1,
      "partial": true,
      "length_aa": 271
    }
  ],
  "no_context": [
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_89|0",
      "genome_id": "GCF_000005845.2",
      "gold": "PF02163",
      "sequence": "PF17820",
      "neighbor": "PF17820",
      "prior": "PF17820",
      "homolog": "PF02163",
      "logistic": "PF17820",
      "gnn": "PF17820",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 227
    },
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_1239|0",
      "genome_id": "GCF_000005845.2",
      "gold": "PF13247",
      "sequence": "PF00037",
      "neighbor": "PF00037",
      "prior": "PF00037",
      "homolog": "PF13247",
      "logistic": "PF00037",
      "gnn": "PF12797",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 112
    },
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_1878|0",
      "genome_id": "GCF_000005845.2",
      "gold": "PF00702",
      "sequence": "PF13419",
      "neighbor": "PF13419",
      "prior": "PF00702",
      "homolog": null,
      "logistic": "PF13419",
      "gnn": "PF13419",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 99
    },
    {
      "gene_id": "frag_2000|GCF_000005845.2|m2000_NC_000913.3_1884|0",
      "genome_id": "GCF_000005845.2",
      "gold": "PF00132",
      "sequence": "PF00132",
      "neighbor": "PF00132",
      "prior": "PF00132",
      "homolog": "PF12804",
      "logistic": "PF00132",
      "gnn": "PF00132",
      "n_confident_neighbors": 0,
      "partial": true,
      "length_aa": 67
    }
  ]
}
```

## F. Decision

**NO-GO.**

Family competition that survives Pfam's own gathering threshold is uncommon, and the models that see genomic context do not beat the top Pfam hit on the genes where a held-out label exists.

- On complete RefSeq proteins, category B is 2.2% and category C is 0.1% (701 of 30,562). Almost all of that is one clan with two close families, not two unrelated families.
- On the Kyiv MetaSUB assembly, 89.4% of 222,393 called genes are category E. Only 55 category B or C genes have a confidently annotated neighbor. That is 55 / 222,393 of the genes in this real sample.
- On 27,257 fragment genes with a held-out full-length family, sequence, neighbor, prior, logistic regression, and the GNN all score 0.709 accuracy. The losses are mostly category E genes, where every context model abstains. A homolog search is the only model that recovers any of them (0.311), and it is worse overall (0.434).
- The gold-labeled B/C subset with a neighbor has 21 genes. The neighbor model is right on 15 and the sequence model on 14. The GNN is right on 13. That is not a demonstrated gain.
- On mean 15 kb contigs the sequence model already reaches 0.942 accuracy. The drop to 0.532 is on contigs shorter than 2 kb, where the domain is missing, not where two families tie.

A pre-registered gate that refuses to call the 21-gene subset either way, and that treats RefSeq B+C of 2.3% as common enough to study, returns CONDITIONAL GO and asks for more genomes. That gate does not override the comparisons above. More genomes would tighten the 21-gene estimate. They would not change the tie on 27,257 genes, the 39-of-682 rate at which neighbors disagree with the top hit, or the absence of a GNN gain. A higher-contiguity metagenome would be the relevant check if the question is only whether shallow contigs were a special case. It is not a reason to train a new message-passing model first.

Measured inputs to the pre-registered gate:

```
{
  "ambiguous_fraction": 0.02338771561071631,
  "context_gain": 0.04761904761904767,
  "ambiguous_n": 21,
  "gnn_gain": -0.09523809523809523,
  "gnn_genome_fraction": 0.0
}
```

### What was not tested

No full read-simulation and re-assembly of the eight genomes. Fragmentation is by cutting chromosomes, so it removes adjacency without sequencing error.
The repository de Bruijn counter was run only on a short window, recorded under `dbg` in `metrics.json`.
Pfam competition is not the same as a curated subfamily ontology, and a wrong full-length Pfam call is inherited by the gold label.
The Kyiv sample is one shallow assembly. A high-N50 metagenome would show more neighbor pairs.

### Reproduce

```bash
python src/run_family_feasibility.py prepare --genomes-dir /tmp/family_feasibility/genomes --kyiv /path/to/contigs.fasta --outdir /tmp/family_feasibility/work
hmmsearch --cpu 32 --cut_nc --noali -o /dev/null --domtblout /tmp/family_feasibility/work/hits.domtbl /tmp/family_feasibility/db/Pfam-A.hmm /tmp/family_feasibility/work/proteins.faa
mmseqs easy-search queries.faa refseq.faa homologs.tsv tmp --format-output query,target,pident,alnlen,bits,evalue --max-seqs 10 -e 1e-5
python src/run_family_feasibility.py analyze --workdir /tmp/family_feasibility/work --outdir results/family_feasibility
python tests/test_family_feasibility.py
```

### Unitig window

```
{
  "high_coverage": {
    "n_reads": 318,
    "n_unitigs": 1,
    "n_edges": 0,
    "left_unitigs": 1,
    "right_unitigs": 1,
    "connected": true
  },
  "low_coverage": {
    "n_reads": 64,
    "n_unitigs": 64,
    "n_edges": 0,
    "left_unitigs": 32,
    "right_unitigs": 32,
    "connected": false
  },
  "note": "Error-free tiles of one real window. Not a metagenome-wide graph."
}
```
