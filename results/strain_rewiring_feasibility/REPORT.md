# Strain-specific accessory assignment: Stage-1 GO/NO-GO

Feasibility check only. No GNN. No learned compatibility graph unless Stage 1 is CONDITIONAL GO. Unitigs come from the repository packed de Bruijn counter (k=31), not a contig adjacency graph.

**NO-GO** — Coverage cosine already ranks same-strain accessory-to-core pairs at AUPRC 0.971 (≥ 0.70). Simple co-abundance solves the task. Do not learn compatibility edges.

## 1. Executive verdict

NO-GO. Stages 2–4 were not run.

## 2. Literature and how this task differs

- CONCOCT / MetaBAT2 / SemiBin assign accessory *contigs* to MAGs by coverage covariance. That is the coverage cosine baseline here, on unitigs.
- STRONG (Quince et al., Genome Biology 2021) phases strain haplotypes on single-copy core-gene subgraphs. It does not assign accessory genes to strains. Correlating accessory-unitig coverage with those strain abundance vectors is cosine, not rewiring.
- GraphMB uses a GNN on a contig graph for species-level MAG binning. Forbidden here, and a different task.
- StrainPhlAn / inStrain / StrainGE map to references.
- This repo already planted anti-correlated bubble arms across eight samples ([src/bubble_track.py](../../src/bubble_track.py); idea 6, 2/10). Perfect recall recovered planted coverage covariance.

The present task asks whether *disconnected* accessory unitigs can be assigned to *strain-specific core* unitigs of the same species. That is not STRONG's SCG haplotype problem. It is also not novel if coverage cosine already ranks the true core above other strains of the same species.

## 3. Dataset and simulation

- Backbone: `/scratch2/sysbio/dbg_gnn/flank_graph/zymo_even/refs/ZymoBIOMICS.STD.refseq.v2/Genomes/Escherichia_coli_complete_genome.fasta` (longest record, 60 kb core window plus distant islands).
- Three strains: shared core with 24 SNPs each, a 4 kb unique island, a 3 kb island shared by strains 0 and 1, and a 5 kb decoy.
- Islands were sequenced as separate molecules, so no read spans the core–island junction.
- Reads: 150 bp paired-end, insert 400 bp, error 0.002.
- Eight samples. Independent schedule (anti-correlated, one strain absent in sample 7, one strain low then rising). Co-varying schedule (nearly parallel trajectories).
- Train community and independent test community use the same genomes and different read seeds. All unitigs of a genome stay in that community.

## 4. DBG construction and ground truth

- `build_cohort_graph` / `_count_packed` / `compact`, k=31. Per-sample abundance is mean k-mer count of each unitig.
- Independent test: 53266 unitigs, 78842 reads, classes {'shared': 14277, 'ambiguous': 37455, 'accessory': 993, 'decoy': 461, 'core': 80}.
- Labels: k-mer membership vs planted sequences. Unique island → accessory; unique core (SNP) → strain-specific core; two or more genomes or the shared island → shared; else ambiguous. Shared and ambiguous unitigs are not forced into a strain.
- Reported pairs: accessory unitig × strain-specific core unitig of the same species. Positive = same originating strain. Hard negative = other strain. Decoy pairs are omitted.

## 5. Feature availability (independent-abundance test)

| feature | AUPRC | AUROC | n_pos | n_neg |
| --- | ---: | ---: | ---: | ---: |
| coverage | 0.971 | 0.983 | 26258 | 53182 |
| composition | 0.329 | 0.488 | 26258 | 53182 |
| topology | 0.331 | 0.500 | 26258 | 53182 |
| pe | 0.331 | 0.500 | 26258 | 53182 |
| coverage vs shuffled labels | 0.331 | 0.501 | 26258 | 53182 |

Logistic and gradient-boosted trees were trained on the independent train community (all pair features, no strain id) and scored on the independent test community:

- logistic: AUPRC 0.984, AUROC 0.991.
- gbt: AUPRC 0.986, AUROC 0.992.

## 6. Pairwise compatibility prediction

Stage 2 (learned edge scorer, sparse compatibility graph) was **not run**. The Stage-1 gate did not request it (NO-GO).

## 7. Downstream graph assignment

Stage 3 (Leiden / label propagation vs coverage assignment vs oracle edges) was **not run**.

## 8. Robustness and leakage

- Features are coverage, tetranucleotide, GC, degree, BFS distance, PE counts. Strain names and genome ids are not inputs.
- Train and test are independent read draws of the same three genomes. A held-out species was not used; hard negatives are other strains of *E. coli*.
- Co-varying schedule coverage AUPRC 0.330, PE 0.333, topology 0.333. Near-identical abundance trajectories are unidentifiable from coverage; a confident assignment there would be a failure.
- Scale cap: 60 kb core windows, not full chromosomes. If the packed counter had OOMed on complete genomes this is the documented fallback.

## 9. Failure modes

- Coverage covariance is MAG binning. If it works, rewiring is unnecessary.
- Topology through shared core does not name the strain.
- PE insert 400 bp does not span a 4 kb disconnected island to a distant SNP.
- Co-varying strains are unidentifiable without physical linkage.
- Idea 11: learned edges from the same vectors are kNN smoothing.

## 10. Recommended next step

Stop. Do not train a GNN. Do not add compatibility edges. The remaining graph project in this repo is still the 2023 de Bruijn GNN boundary paper, not accessory-to-core rewiring.

## Gate (frozen)

- Coverage AUPRC ≥ 0.70: NO-GO, coverage already solves it.
- Coverage and extras < 0.55: NO-GO, no signal.
- Coverage in [0.55, 0.70) and PE or topology adds ≥ 0.05: CONDITIONAL GO to Stage 2.
- Measured independent coverage AUPRC: 0.971.

Runtime 441.0 s.
