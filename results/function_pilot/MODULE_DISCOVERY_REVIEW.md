# H-net element graph for metagenomic module discovery: GO/NO-GO

Literature review and falsification design. No model was trained. This is not an annotation paper: the claim under review is unsupervised discovery of functional *modules* from fragmented metagenomic proteins via adaptive tokens plus a learned element graph.

Related work already in this repo is annotation, not discovery:

- Oracle STRING-neighbour GO on *K. pneumoniae* fragments: CONDITIONAL GO, mapping dies at 0% without parent identity ([REPORT.md](REPORT.md)). Length-50 and length-200 oracle scores were similar (macro-AUPRC 0.254 vs 0.263).
- Candidate-weighted fragment graph: NO-GO ([candidates/REPORT.md](candidates/REPORT.md); unseen W AUPRC 0.519 vs shuffle 0.501).
- Catalog GO on real Zymo ORFs: NO-GO ([catalog/REPORT.md](catalog/REPORT.md); neighbour macro-AUPRC 0.145 vs top-hit 0.731).
- Pfam genomic-neighbour reranking: NO-GO ([../family_feasibility/REPORT.md](../family_feasibility/REPORT.md); sequence, neighbour, GNN all 0.709 on 27,257 genes).

Module discovery is not rescued by renaming those annotation failures as clustering.

---

## 1. Executive verdict

**NO-GO on the four-component architecture** (H-net tokens + learned element similarity + graph clustering + genomic/co-abundance context).

**CONDITIONAL GO on one representation check**, and only that: does a strong pretrained protein language model already fail on short fragments in a way that would leave room for adaptive tokens? If ESM-2 clustering of 50 aa crops recovers held-out Pfam/CATH families about as well as 200 aa crops of the same proteins, there is no gap for H-net to fill. Do not train H-net, learn edges, or add genomic/co-abundance graphs unless that gap is shown.

```mermaid
flowchart TD
  need[Unmet need: fragments without homologs]
  need --> existing[Already covered: pLM clustering DPCfam FUGAsseM gLM HUMAnN]
  need --> proposed[H-net tokens plus learned element graph]
  proposed --> gap{ESM-2 fails on 50aa crops vs 200aa?}
  gap -->|no| nogo[NO-GO abandon]
  gap -->|yes| hnet{Tiny H-net beats ESM-2?}
  hnet -->|no| nogo
  hnet -->|yes| graph{kNN graph beats k-means on same vectors?}
  graph -->|no| stopGraph[Stop: no graph benefit]
  graph -->|yes| narrow[Then consider genomic context]
```

The unmet need is real: shallow assemblies produce partial ORFs (Kyiv MetaSUB: 97.3% partial, 89.4% category E; Zymo subsample still ~89% partial in spirit). Homology transfer and neighbour GO already failed on those fragments. That does not imply that learned byte-chunk tokens plus a GNN will discover community processes. Published methods already cluster uncharacterized proteins (pLM embeddings, DPCfam) and already assign function to families without homology when community coexpression is available (FUGAsseM). The proposed stack has not shown a missing representation, a missing edge type, or a missing loss.

---

## 2. Closest existing methods

| Method | Tokens | Needs full proteins? | Short ORFs? | How function is learned | Explicit graph? | No close homologs? | What would be different here |
|---|---|---|---|---|---|---|---|
| H-net (Hwang et al. 2025, [arXiv:2507.07955](https://arxiv.org/abs/2507.07955)) | Learned byte/DNA chunks via next-token LM | Long sequences (compression) | Untested | Language-model likelihood, not function | No | N/A | Apply to amino acids and treat chunks as biological elements |
| LDARNet (ICML 2026 preprint [arXiv:2606.04552](https://arxiv.org/abs/2606.04552)) | H-net-style DNA MLM | Genomic windows | DNA not protein | Downstream histone/NT tasks; unsupervised boundaries align to promoters/splice sites | No | N/A | Protein fragments, not DNA motifs |
| dnaHNet (ICML 2026) | DNA dynamic chunks | Prokaryotic genomes | DNA | Variant fitness / essentiality | No | N/A | Same |
| ESM-2 / ProtT5 / AMPLIFY | Residue tokens | Work on partial seqs; peptides underrepresented | Yes, with caveats | MLM; clustering/retrieval of embeddings | Optional kNN | Yes: pLM retrieval of remote enzymes ([Le Breton et al. 2026](https://www.biorxiv.org/content/10.1101/2026.02.04.703177v1)) | Adaptive tokens instead of residues |
| ZPS (PLOS Comp Biol 2025) | ProtT5 residue embeddings | Full human proteins in that paper | Unknown | Zero-shot segment boundaries from embedding change | No | Domain-like segments without MSA | H-net chunks vs pLM segments |
| DPCfam ([Sci Data 2024](https://www.nature.com/articles/s41597-024-03466-y)) | Local alignments | Metagenomic proteins (UHGP) | Domain *regions*, not 50 aa reads | Unsupervised density-peak clustering of aligned regions | No | Yes: novel metaclusters vs Pfam | Learned tokens instead of alignments |
| UHGP BiLSTM embeddings ([Sci Rep 2022](https://www.nature.com/articles/s41598-022-17247-3)) | Residues | Catalogue proteins | Not the point | Unsupervised embedding space then cluster | No | Claimed | H-net + graph |
| FUGAsseM ([Nat Biotechnol 2025](https://www.nature.com/articles/s41587-025-02647-3)) | UniRef-style families | Assembled community families; 1595 MGX + 800 MTX | Not shallow 50 aa ORFs | Guilt-by-association RF on coexpression, proximity, homology, domains | Association networks, not GNN | Yes: >6k families without homology | Adaptive tokens; shallow single-sample |
| gLM (Hwang et al., [PMC10991518](https://pmc.ncbi.nlm.nih.gov/articles/PMC10991518/)) | ESM gene embeddings in 15–30 gene windows | Assembled contigs | No | Masked gene in genomic context; attention ≈ operons | Transformer over genes | Co-regulation, not dark families | Element graph on fragments |
| HUMAnN / eggNOG-mapper / MMseqs | Alignment to UniRef/eggNOG | Reads or ORFs | Partial hits; coverage filters hurt shallow data | Orthology / identity transfer | No | UniRef_unknown bucket | Discovery without catalogue |
| DeepFRI ([Nat Commun 2021](https://www.nature.com/articles/s41467-021-23303-9)) | pLM + residue contact graph | Structure or homology model | Poor on tiny fragments | Supervised GO | Yes, 3D residue graph | Some | Sequence-element graph |
| STRING MCL | Database associations | Known proteins | No unless mapped | Clustering a prior network | Yes | No | Learned element similarity |

Published evidence: pLM clustering and DPCfam already group uncharacterized proteins; FUGAsseM already does community-context function for families without homology, using coexpression as the strong signal. Preprints: LDARNet/dnaHNet (DNA adaptive tokens); Le Breton 2026 (pLM retrieval beyond homology). None of these is “H-net on 50 aa metagenomic ORFs plus a GNN.” The gap is not that the combination is unpublished. The gap is that the combination has no demonstrated missing piece relative to residue embeddings, local-alignment clustering, and community association.

---

## 3. Novelty claim

Do not claim novelty from the H-net + custom similarity + clustering combo. Combining unpublished-together components is not a contribution if each component is either already solved or already failed in this repo.

The underlying contribution would have to be: **variable-length protein elements carry functional information that residue pLMs and local alignment clustering miss, specifically on incomplete ORFs.** That has not been shown.

What already occupies the niche:

- Residue pLMs already segment functional regions without MSA (ZPS on ProtT5).
- Local alignments already yield domain-like families from metagenomic proteins (DPCfam on UHGP).
- Community association without H-net already annotates dark families when coexpression exists (FUGAsseM: >6,000 families without homology).
- A kNN graph on embeddings is ordinary clustering. This repo already scored that move at 2/10 ([ideas_discussed.md](../../ideas_discussed.md) idea 11): message passing on a similarity graph of the same vectors is kNN smoothing. Sequences the encoder places far apart get no edge; sequences it places close get a heavy edge; one message-passing layer averages a vector with vectors that were already nearby.

If the contribution is “we clustered ESM embeddings of fragments,” that is a baseline, not a paper. If the contribution is “H-net tokens are domains,” that is an empirical claim that must be falsified before any graph is built.

---

## 4. Biological assumptions

### A. Adaptive tokens = functional elements — unlikely for this use case

H-net chunks exist to compress a *language-model* sequence, not to find domains. The training signal is next-token (or masked-token) likelihood. Compression prefers recurring, predictable spans. Recurring spans in proteins include low-complexity regions, composition bias, signal peptides, and taxon-specific codon leftovers translated as amino acids. They are not, by construction, biochemical functions.

LDARNet’s motif-aligned DNA boundaries required large genomic pretraining and long context. Unsupervised DNA chunks lined up with promoters and splice sites *after* that pretraining, on genomic windows, not on 50-residue peptides. A 50 aa fragment (~one 150 bp read) has almost no hierarchy to compress. There is no nested gene–domain–motif tree inside a single partial ORF.

Distinguishing “recurring pattern” from “biochemical function” is exactly what Pfam/HMMER already does with supervision. Unsupervised H-net has no such loss. Treating its chunks as modules is a post-hoc story.

This repo already tested the adjacent claim that short fragments need different tokens. Oracle GO on length-50 vs length-200 crops of the same proteins was similar (0.254 vs 0.263). The bottleneck was mapping and labels, not tokenisation ([REPORT.md](REPORT.md) research question 7).

### B. Element similarity = function — unsupported without labels, circular with labels

Cosine of ESM embeddings approximates remote homology and fold. That is useful and already used. H-net cosine is an untrained analogue of the same idea: two chunks that the LM treats as substitutable will be close. Substitutability is not function.

Learned pairwise scores need positives. Each positive source has a stronger baseline:

| Positive source | Then the baseline is |
|---|---|
| Homology | MMseqs / DIAMOND |
| Domains | Pfam / HMMER |
| Pathways | recovering those pathways is circular |
| Genomic neighbourhood | a neighbour table; family_feasibility already NO-GO’d beating the top Pfam hit |

Shared ancestry and amino-acid composition create misleading edges. Two hydrophobic fragments from unrelated membrane proteins will look similar. Two fragments from the same operon that do different chemistry will not, unless genomic context is injected — at which point the graph is no longer an element-similarity graph.

The candidate-weighted W in this repo is the empirical version of “learn edges from fragment similarity.” On unseen parents it did not beat shuffle (AUPRC 0.519 vs 0.501). That is the same assumption, already measured.

### C. What the graph adds — mostly nothing until a new edge type exists

1. Cluster pLM embeddings: already the baseline.
2. Graph from fixed tokens: restates (1) if edges are embedding kNN.
3. Graph from H-net elements: only new if tokens differ from residues *and* that difference is functional.
4. Learned edge weights from the same vectors: restates cosine (idea 11, 2/10).
5. Nucleotide DBG / genomic context: physical adjacency ≠ function. Kyiv N50 is 211 bp. family_feasibility NO-GO’d neighbour reranking of Pfam. Catalog GO NO-GO’d STRING-neighbour transfer on real ORFs (0.145 vs 0.731). Mapping protein elements onto a nucleotide DBG is the attachment problem that already failed (oracle STRING gain died at 0% realistic mapping).
6. Cross-sample co-abundance: taxonomy and environment confound. FUGAsseM needed MTX coexpression, not MGX co-occurrence. CAMDA co-occurrence is geographic. This project does not have metatranscriptomes.

A GNN on any of (1)–(4) is message passing on a similarity graph of the same vectors. That is kNN smoothing. Do not train it to “discover” what k-means already returns.

### D. Community processes — not supported

A cluster of latent elements is at best a sequence family (DPCfam). It is not:

- a pathway (no flux, no enzyme completeness, no metabolomics),
- a sample-level functional profile (HUMAnN already does that from reads against UniRef),
- a metabolic process unless independent evidence (coexpression, genetics, biochemistry) is added.

FUGAsseM’s dark-family annotations work because coexpression, genomic proximity, homology, and domains are combined on *assembled community families*, with MTX as the strong channel. This project has single-sample or shallow MGX, no MTX, and fragments rather than families. Relabelling clusters as “community processes” would be a claim the data cannot support.

---

## 5. Target task if anything remains

**Input:** amino-acid fragments with known family labels held out of training (Regime A). Not Kyiv, not CAMDA, not a new assembler.

**Output:** cluster assignment. Not GO terms, not pathway maps, not “community processes.”

**Reference-unresolved:** hold out *clans/folds*, not the parent accession. Near-identical homologues must not sit in train. Holding out `PF00069` while leaving other Pkinase families in train is not a discovery test.

Fragment sources are not interchangeable:

- 150 bp read ≲ 50 aa.
- Assembled N50 701 bp (Zymo subsample) still gave ~89% partial ORFs, in spirit of Kyiv’s 97.3% partial.
- Cropped full-length proteins are only a controlled auxiliary. They answer “does length destroy the embedding,” not “does this work on real ORFs.”

Regime B (unlabelled discovery), if ever run: cluster reproducibility across two independent mock communities. Do not invent GO for every cluster.

---

## 6. Model / objective (only what is justified)

Do **not** recommend a GNN. Message passing on a similarity graph of the same vectors is kNN smoothing.

Do **not** train H-net in the first pilot.

Three strategies, in order, none requiring a GNN:

1. Frozen ESM-2 embeddings + k-means / Leiden (no labels at train time). Mean-pool residue embeddings. ESM-2 150M is enough.
2. Same embeddings, kNN graph, Leiden (tests “graph benefit” against k-means on identical vectors).
3. Only if (1) collapses on 50 aa vs 200 aa: small protein H-net MLM trained on train-clan sequences, then repeat (1)–(2). Positives are none (LM objective). This still does not assign function.

No learned rewiring. No nucleotide DBG. No co-abundance edges. No GO head.

---

## 7. Leakage-resistant benchmark and baselines

**Split.** Pfam clan or CATH homology superfamily. All crops of a protein stay together. Optional second split: hold out a phylum, so the model cannot use taxon as a family proxy.

**Labels.** Family identity of the parent protein, used only at evaluation. Training of any LM uses sequences from train clans only.

**First-pilot baselines (run these):**

- MMseqs2 easy-cluster
- 3-mer composition + k-means
- ESM-2 150M mean-pool + k-means
- ESM-2 + kNN Leiden

**Defer:** H-net; learned edges; genomic graph; co-abundance; eggNOG; FUGAsseM (no MTX); DeepFRI (no structures on 50 aa).

**Do not treat as success:** pretty UMAPs, visual “modules,” or clusters that recover taxonomy.

---

## 8. Quantitative GO/NO-GO (pre-register)

Metrics: AMI and cluster F1 vs held-out family; coverage = fraction assigned to a cluster of size ≥ N; stratify 50 / 100 / 200 aa. Three seeds. Report mean ± sd.

**Representation gap (must exist before H-net is allowed):** ESM-2 AMI on 50 aa crops is at least 0.10 below AMI on 200 aa crops of the same proteins, and MMseqs does not close that gap.

**H-net continuation (only after the gap):** H-net AMI exceeds ESM-2 by ≥ 0.05 on the 50 aa held-out-clan split, not explained by length or AA composition (shuffle-sequence control).

**Graph continuation:** Leiden-on-kNN AMI exceeds k-means on the *same* vectors by ≥ 0.05.

If the representation gap is absent: **abandon**. If H-net loses to ESM-2: **abandon**. If graph ≈ k-means: **no graph, no GNN**.

0.05 AMI is a small but detectable effect on a few thousand proteins. 0.10 length drop is large enough to be a real fragment problem rather than noise. These gates are stricter than “looks clustered.”

This repo’s annotation numbers already predict the likely outcome: length 50 vs 200 oracle GO was similar; catalog top-hit worked and neighbour graphs added noise; candidate W was shuffle. The clustering check exists to close the one untested representation question, not to justify the architecture.

---

## 9. Smallest decisive pilot

**Scale:** ~5–10k proteins from a few dozen Pfam clans; three crop lengths; CPU/GPU overnight for ESM-2 150M. No new assembler. No GNN. Hours, not a thesis.

**Continue only if** the 50-vs-200 aa ESM gap is real (AMI drop ≥ 0.10) and MMseqs does not match ESM.

**Abandon if** ESM-2 clustering of 50 aa crops is already close to 200 aa (then tokens are not the bottleneck) or if MMseqs matches ESM (then learned embeddings are unnecessary).

Do not expand to Kyiv, CAMDA, H-net pretraining, or a GNN on a “maybe.” The prior annotation pilots already spent that expansion budget and returned NO-GO.

---

## 10. Failure modes and recommendation

Main ways this dies:

- H-net chunks latch onto composition or taxonomy, not function.
- 50 aa is too short for hierarchical compression; there is nothing for dynamic chunking to do.
- The kNN graph restates the embedding space (idea 11).
- Labels used in training leak into “discovery” (clan split violated, or GO transferred from homologs).
- Co-abundance is species; CAMDA co-occurrence is geography.
- DBG edges are physical overlap, not functional association; attaching protein elements to a nucleotide graph repeats the mapping failure (0% realistic mapping; catalog neighbour 0.145 vs top-hit 0.731).
- Pretty UMAPs are treated as modules.

**Recommendation: reject the proposed method.** Keep only the ESM-2 crop-length clustering check if a written negative on adaptive tokens is wanted. After that, the stronger remaining graph project in this repo is still the 2023 de Bruijn GNN boundary paper (arXiv:2312.03865; [ideas_discussed.md](../../ideas_discussed.md)), not functional-module discovery.

Do not train H-net. Do not learn element edges. Do not add genomic or co-abundance graphs on top of this idea. Annotation of fragments without homologs remains unsolved; the evidence is that homology top-hit is the method that works when a hit exists, and nothing in the proposed stack creates a hit that MMseqs missed.
