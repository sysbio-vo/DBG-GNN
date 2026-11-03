# Ideas discussed for graph methods on metagenomes

This note is a self-contained summary of one design discussion. It is meant to be pasted to another model for a second opinion. Scores are the assessment made in that discussion, not measurements.

## Setting

The project builds de Bruijn graphs from metagenomic reads and has been trying to justify a graph neural network on those graphs. A node is a k-mer (or a unitig). A standard edge is a (k+1)-mer overlap. Edge weight is how many reads support that overlap.

The comparison paper is arXiv:2312.03865, "Learning Genomic Sequence Representations using Graph Neural Networks over De Bruijn Graphs." That model uses two edge types: ordinary overlap edges, and similarity edges from sub-k-mer frequency vectors. Node features are those sub-k-mer vectors. Training is contrastive. A sequence embedding is the mean of the k-mer embeddings that belong to that sequence, not a pooled sample. The reported tasks are edit-distance approximation and nearest-string retrieval, at k of about 3–8, on the RT988 and Qiita collections. On Qiita at k = 8 their best run is about 1.96% RMSE. They beat one-hot, Word2Vec, and Node2Vec. They do not classify samples or call variants.

Data actually in hand:

- Kyiv metro short reads. Shallow. A typical k = 31 unitig has coverage near 1 and length near 40 bp. Unique reads do not overlap a second read. Repeats (Alu, a common 16S end 31-mer) recruit tens of thousands of unrelated reads.
- Zymo even mock ERR2984773. About 8.8 million read pairs, 151 bp, ten species, high depth on the bacteria (on the order of tens of copies), low depth on the yeasts. Reference genomes are known.
- Simulated cohorts with planted SNPs, repeats, and errors.

Empirical constraints that every later idea was judged against:

- A GCN beat edge-weight features only when the labeled junction was the entire graph. Bare fork: macro-F1 1.00 against about 0.45 for the edges. With background sequence, the GCN fell to chance.
- When the two arms of a junction were forced to the same weight, the GCN scored macro-F1 0.333 and a logistic regression on the edge weights scored 0.533.
- A pooled sample vector from the GCN did not beat a k-mer spectrum.
- A unitig-node classifier on a small simulated cohort plus Kyiv reads scored GCN macro-F1 0.46 against logistic 0.35 and hand rules 0.31, on 32 test nodes. Variant calls on Kyiv-only unitigs dominated the sample totals. This was not treated as a working tool.
- Overlap extension past one hop leaves the locus when a tip k-mer is shared. On Zymo, a unique Listeria 80-mer kept 40 reads, then 464, then about 50,000 on the second hop and hit a cap. A shared E. coli / Salmonella 80-mer exploded on the first extension. A yeast 80-mer stayed local (10 reads, 6 unitigs) because almost nothing overlapped it.

## Ideas

### 1. GCN on a de Bruijn graph for sample or node labels

Use the assembly graph as the input to a GCN and classify samples, or classify unitigs as error / variant / repeat.

Assessment: the graph of a metagenome is determined by its edges and counts. Message passing adds a decision when the graph is the junction and the features are structural. It does not add a sample embedding beyond the k-mer spectrum, and it loses to the edge weights when those weights are tied. Not a publishable method in this form.

### 2. Local flank graph

Seed a read, keep overlapping reads, include the mate once, and extend a small number of hops past the seed so the graph is only the neighborhood of a bait.

What was built and run: a two-hop tip walk. A synthetic allele spiked into Kyiv stayed local and on the spike-in. Real Kyiv baits either never overlapped a second read or walked into a repeat. On Zymo the two-hop walk hit the cap for Listeria and for a shared E. coli / Salmonella bait. The yeast bait stayed on the yeast genome.

Assessment: one hop can stay local when the locus is deep and the tip is specific. Two hops are not safe. The graph does not create overlaps the reads do not contain, so a species present as one read is not a graph problem. A rare branch on a deep, specific anchor is the case the walk can see.

### 3. GNN-guided assembly helper

When an assembler sees a junction whose branches have nearly equal coverage, a GNN pretrained on many metagenomes (and on mock communities) chooses among error, same-species variant, and cross-species chimera.

Assessment: **4/10**. Sequencing errors usually have much lower coverage than the true branch, and existing assemblers already delete those. Equal coverage means both branches are real sequence: two strains, two species sharing a gene, or a repeat. A one-base bubble has the same local topology in all three cases. Paired reads, composition along the arms, and coverage across samples separate some of them, and assemblers and binners already use those signals. In this project the GCN was worse than the edge weights precisely when the weights were tied. Pretraining cannot add a signal that is not in the features. Both sides of the discussion concluded this is not worth pursuing, including a smaller version that only trains on equal-weight bubbles.

### 4. Extra edges from function, and taxonomic node features

Add edges between k-mers that share a protein family. Give each node a vector of which species it occurs in, which functional groups contain it, and the usual sub-k-mer features. Keep ordinary weighted de Bruijn edges. Motivation: a generalist genomic embedding, with a binning-style feature vector. Concern raised in the discussion: at k = 4 every genome contains every k-mer, so taxonomy is constant.

Assessment: **3/10**, about a **20%** chance of reaching it. The mark would be a held-out sequence task where this graph beats both the 2023 sub-k-mer GCN and a direct lookup in the same databases.

At low k the taxonomy and function vectors are shared by essentially all bacteria. At k around 8 a function edge means "these short words co-occur in some annotated protein," which merges unrelated genes. At k = 31 the vector collapses to one species and one family, which is a k-mer index, and a novel species shares too few 31-mers for the features to transfer. Function edges restate the sequence homology that was used to assign the family. On a new sample the interesting k-mers are absent from the references, so the extra features are empty and the model falls back to the 2023 paper. Binning works on long contigs because composition is averaged over many k-mers and coverage is measured in the sample being binned. A catalog vector on a single k-mer removes that length.

### 5. One-hop novel flanks, with a shared-tip stop

From an anchor, take one overlap into k-mers absent from a catalog. Cut a unitig if any of its k-mers occurs in another reference, or if an end k-mer is common in the sample (more than max(500, 10 times the anchor-read count)).

What was run on Zymo: the real reads, with 15 bases changed only in the in-memory Listeria catalog, downstream of a unique 80-mer anchor, so 171 true 31-mers counted as missing from the catalog. Recruitment stopped after one hop: rounds [40, 464], 504 sequences, not capped. All 171 alleles were present before and after the cut. Before the cut, 17% of unitig 31-mers (1,153) belonged to another Zymo genome. The other-genome cut removed all of them and removed no alleles. Nine tips exceeded the frequency threshold and removing them also removed no alleles. The yeast anchor, at low depth, recovered 11 of 171 alleles (recall 0.064).

Assessment of novelty: **3/10**. Assessment as a methods paper: **3/10**, perhaps **5/10** if the target is changed to an insertion the catalog does not contain and the baselines below are beaten. The other-genome cut is a database lookup. The frequency cut was not what cleaned this locus. Stopping at one hop is the operational part.

Baselines that were not run, and that a paper would need:

- Map the reads to the full Listeria reference and call the 15 planted bases. Those alleles are in the true genome, so a mapper is in a position to find them with no walk.
- Keep every read with a Listeria 31-mer, assemble with metaSPAdes or MEGAHIT, and score allele recall and foreign 31-mers.
- The one-hop graph with no cut (already measured: recall 1.00, 17% foreign).
- The two-hop walk (already measured: it hit the cap).

### 6. The same bubble tracked across samples

Build one graph from many samples so each edge has a coverage vector. At a junction with two arms of similar total weight: arms that trade off across samples are two strains, arms that rise and fall together are a repeat, a one-read arm is an error. Fewer than four samples, or a schedule where every count is 1, makes no strain call.

What was run: a simulation, not Zymo or Kyiv. Eight samples, ten bubbles of each class, no extra sequencing error. Recall was 1.00 / 1.00 / 1.00. A 1× schedule and a two-sample schedule made no strain call. Kyiv is too shallow for arm trajectories. Zymo even is one sample.

Assessment of novelty: **2/10**. Assessment as a methods paper: **2/10**. Coverage covariance is what contig binning already uses. The perfect score recovers trajectories that were planted. Baselines not run: the same correlation on allele counts from a mapper, inStrain or StrainGE, and a shuffle of sample labels.

### 7. Generalized de Bruijn edges

Two variants. Variable-order nodes (sequences of varying length). Or edges that append more than one base, which is an overlap shorter than k−1. Example: `ATGC -> GCAA` with edge label `AA`. Hope: higher node degree, a richer graph, therefore a better GNN input, and higher specificity.

Assessment: **2/10**, about a **15%** chance of reaching it. Unitigs already store a non-branching path as one long node; the branches stay where the fixed-k graph had them. Appending two bases raises the maximum out-degree from 4 to 16. At a unique locus the extra edges are shortcuts along a path a unitig already collapsed. At a repeat they are extra false continuations. The Zymo second hop and the Kyiv Alu / 16S walks are that kind of short shared word. Degree goes up and specificity goes down. A convolution mixes a node with every neighbor, so a higher degree gives it more noise. Variable order used to lengthen a match until a branch disappears makes the graph simpler and the decision closer to an exact string match.

### 8. Generative fill-in of a shallow sample from a deep one

A GNN takes a shallow metagenome, which cannot yield a MAG, plus a reference genome or a MAG from one deeply sequenced sample of a similar environment, and fills the missing graph. A classical assembler then runs. Proposed use: sequence one soil sample deeply and the rest cheaply, and recover variants for the whole cohort.

Assessment: **2/10** for the generative model, about a **10%** chance of reaching it. The mark would be a true allele in the shallow sample that mapping those same reads to the deep MAG missed.

Copying the deep graph reconstructs the deep sample. Inventing a base with no read invents a variant the shallow sample did not have. A species absent from the deep sample cannot be filled in. Soil is a poor fit, because a second soil sample is mostly other species. The design that does save money is narrower and does not need a generator: for a species present in both, map the shallow reads to the deep MAG and call a variant only where those reads disagree. Sites with no shallow read stay unknown.

### 9. CNN, then a similarity graph, then a GNN, then a sample embedding

A 1D CNN scans raw reads and extracts signature sequences. Those sequences become nodes. Edges are structural similarity (sub-k-mers or other properties). A GNN runs, and a readout produces one vector per sample.

Assessment: **3/10**, about a **15%** chance of reaching it. The mark is a held-out metagenome set where the full stack beats both a k-mer spectrum and the same CNN with its signatures only counted.

The CNN is the stage that can fire on a single shallow read, which an overlap graph cannot. The similarity edge then mixes a signature into near-duplicates, and the sample readout averages that mixture. A resistance-gene signature and a string one edit away get joined, so two samples the CNN had separated are pulled together. A count of the CNN signatures would have left them apart. An edge that would change a tied sample vector is co-occurrence inside one read, not spelling similarity. Training the CNN also needs many labeled samples. One mock library is not that set.

### 10. Per-sequence embeddings for gene–gene relations, guided by GO

Do not pool a sample. Extract important subsequences and refine an embedding for each one. The motivating pair is luxI and luxR: they communicate, and they should be linked without being annotated in the test sample. A graph might encode that communication. Message passing could be guided by Gene Ontology.

Assessment: **4/10**, about a **20%** chance of reaching it. The mark would be a held-out gene whose embedding neighbors recover a known partner better than the nearest annotated sequence by spelling.

This is the first variant aimed at the right unit (one embedding per sequence, no sample mean). luxI and luxR are not similar strings, so a sub-k-mer edge does not connect them. Gene Ontology molecular function also separates them (signal synthesis versus transcription-factor activity). Biological process places both under quorum sensing, along with other quorum genes that are not this pair. Training the network to agree with GO pulls luxI toward other synthases.

A set of sequences has no pairs. The relation that set is missing, for this example, is genomic neighborhood: in bacterial genomes the two genes sit next to each other. An edge for "within a short distance on a contig, or on a read pair" already states the pair. Message passing is needed only when that edge is absent in the test sample, which short reads often cause, because a 151 bp read rarely contains both genes. The pair is then known only from other genomes where the two were neighbors. The baseline is a table of those neighbors, queried by sequence similarity of a fragment. GO does not build that table. Using GO as the test, rather than as the training signal, is what would show whether message passing added a link.

### 11. Edge weights from the CNN embeddings

Keep the extracted sequences. Set the edge weight between two of them from the similarity of their 1D CNN embeddings. Then run message passing to refine the embeddings.

Assessment: **2/10**, about a **10%** chance of reaching it. The weight is a function of the two vectors the CNN already produced. Sequences the CNN places far apart, including luxI and luxR, get no edge. Sequences it places close together, mostly fragments of the same gene, get a heavy edge. One message-passing layer averages a vector with vectors that were already nearby. Nearest neighbor or clustering in the same CNN space returns that neighborhood. A learned embedding can still be a better homology score than a sub-k-mer cosine. The graph step reaches a higher mark only if a held-out communicating pair is close after message passing and far in the raw CNN space. Weights defined only from those raw vectors do not create that distance. A weight that would add the luxI–luxR relation has to include genomic co-occurrence, which is not in the two vectors.

## What was recommended as worth writing

One paper, potential **6/10**, about a **50%** chance if a small reproduction is included. Claim: convolution on a de Bruijn graph beats edge weights when the junction is the whole graph, and the same model does not transfer to sample labels, tied-weight bubbles, or metagenomic overlap walks. The missing experiment is a small reproduction of the 2023 retrieval result at k of about 3–8, so the paper is a boundary around that result rather than a purely negative note. No new architecture.

Two conditional projects, each **5/10**, neither started:

- Delete a few hundred bases from the Listeria catalog and ask whether one hop rebuilds that missing string better than mapping to the deleted catalog and better than assembling every Listeria-matching read. Stop if the species-wide assembly matches it.
- On a cohort of tens of samples plus a blank, build a sample–sample graph of 31-mers shared by samples and absent from references. Ask which shared strings are geography and which are kit contamination. Two Kyiv libraries are not enough. Shallow data can support presence and cannot support overlaps.

The bubble simulation was not recommended as part of either paper.

## Scores in one place

| Idea | Score | Chance of reaching that score |
| --- | --- | --- |
| GNN assembly helper for equal-weight junctions | 4/10 | judged not worth starting |
| Function edges and taxonomic k-mer features | 3/10 | ~20% |
| One-hop flank stop as a methods paper | 3/10 (5/10 if the target is a true insertion and baselines lose) | not estimated separately |
| Cross-sample bubble correlation as a methods paper | 2/10 | not estimated separately |
| Generalized / shorter-overlap de Bruijn edges | 2/10 | ~15% |
| Generative fill-in of a shallow graph | 2/10 | ~10% |
| CNN, similarity graph, GNN, sample readout | 3/10 | ~15% |
| Per-sequence embeddings guided by GO | 4/10 | ~20% |
| Edge weights taken from CNN embeddings | 2/10 | ~10% |
| Boundary paper around the 2023 de Bruijn GNN | 6/10 | ~50% |
| Catalog-absent insertion, against mapping and species assembly | 5/10 | not estimated separately |
| Rare k-mers shared across samples, with blanks | 5/10 | not estimated separately |

A score of 2 or 3 means a specific rule or stack that existing lookup, counting, or mapping already approximates. The repeated reason for those scores: if the edge weight or the node feature is computed from the same strings the baseline sees, message passing restates that baseline. A new decision appears when the edge encodes a relation the node features do not contain (genomic neighborhood, a tip shared with another species, coverage of the same arm across samples) and the test pair was not already given to the model.
