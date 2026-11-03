# What the STRING/GO pilot did, and what the result means

The short version: **the graph only helped because we secretly knew which full protein each fragment came from.** Without that cheat, the method could not even attach fragments to the graph. That is why the decision is **CONDITIONAL GO**, not “build a GNN.”

## What the experiment actually did

The question was: *if a protein fragment is too short to annotate from sequence alone, do its relationships to other proteins add useful evidence?*

Setup, in one species (*Klebsiella pneumoniae* MGH 78578):

1. Take ~3,300 proteins that have both a STRING network node and GO molecular-function labels.
2. Cut each protein into short pieces (50, 100, 200 amino acids). Give every piece the **parent protein’s GO labels**. That is a weak label: the fragment may not even contain the domain that justified the annotation.
3. Split **proteins** into train/val/test by sequence-similarity clusters (MMseqs at 30% identity), so fragments of one protein, and close homologs, stay in the same split. Test proteins are treated as held-out families.
4. Predict GO terms for test fragments. Thresholds were chosen on validation, never on test.

Two sequence-only baselines (**A**):

- Amino-acid 3-mer counts + a logistic classifier.
- BLAST-like function transfer with MMseqs: find similar **training** proteins and copy their GO terms.

Then a graph method.

## What “graph B” is

**B is not a GNN.** It is the simple neighbour-aggregation model from the plan.

For a protein that has been placed on a STRING node:

- Look at its STRING neighbours (functional associations, score ≥ 400).
- Take only neighbours that are **training** proteins (test labels are never used).
- For each GO term, compute a score-weighted fraction of those neighbours that have the term.
- Concatenate that vector with the same 3-mer features as A, and train the same kind of logistic classifier.

So B = **sequence features + “what functions do my training neighbours have?”**

There is also **D**: the same model on a shuffled graph with the same degree sequence. If D matches B, the “gain” is just “having extra numbers,” not STRING biology.

## What “oracle” means

STRING knows *full proteins*, not fragments from a metagenome. To use the graph you must first say: **this fragment is node X**.

Two ways to do that:

**Oracle mapping (the cheat).**
The fragment was cut from protein P, so we tell the model “you are P.” Then B looks up P’s neighbours. That answers: *if we already knew which catalog protein this fragment is, would neighbour functions help?* It is a diagnostic, not a realistic annotator of novel sequence.

**Realistic mapping.**
Search the fragment only against **training** sequences. If it is similar enough to a train protein, attach it to that node; otherwise the graph is unused. That is closer to “I found an unknown piece in a metagenome and I do not know its parent.”

Oracle uses the fragment’s true parent protein id. Realistic uses an MMseqs hit to train proteins, or nothing.

## What the numbers mean

Macro-AUPRC is the main comparison (higher is better; the pre-registered bar was +0.03 over A).

| Method | Score | How to read it |
| --- | ---: | --- |
| A, 3-mer logistic | 0.087 | Sequence only, on held-out families |
| A, homology transfer | ~0 | Expected: test families are dissimilar to train, so BLAST-style transfer finds nothing |
| **B, oracle** | **0.252** | Sequence + neighbours, **after being told the parent protein** |
| D, shuffled graph | 0.031 | Random edges do **not** reproduce B’s gain |
| B after dropping STRING database + text-mining edges | 0.072 | Back to sequence-only. Much of the oracle gain rides on those channels |
| Realistic mapping rate | **0%** | No test fragment hit a training protein at the required 40% identity / 80% coverage |

The oracle gain also holds on the hard subset: fragments with <50% identity to train (B 0.249 vs A 0.076). Length 50 vs 200 looks similar, so short sequence is not the distinctive failure. Almost every test protein already has a labelled training neighbour once you know who it is.

## Conclusion

**Graph context can help, but only in a setting you would not have in a shallow metagenome.**

1. If you already know the fragment’s parent STRING protein, neighbour GO frequencies beat sequence-only, and random edges do not fake that. So the STRING wiring is doing something, not just extra features.
2. That help is **not deployable** here: 0% of test fragments could be placed on the graph without being told the parent. The method never gets to use neighbours on novel fragments.
3. A lot of the oracle gain disappears if you remove STRING’s database and text-mining edges, which are the channels most likely to restate GO. Neighbourhood aggregation already captures the remaining oracle signal.
4. Therefore: **do not train a GNN, do not start learned rewiring, do not add adaptive tokenisation.** The bottleneck is *attaching an unknown fragment to a node*, plus weak IEA labels, not message passing.

**CONDITIONAL GO** means: the hypothesis is not killed (oracle neighbours did help), but it is not confirmed as a tool (you cannot run it without knowing protein identity). The smallest next test is the same protocol on real gene calls from a shallow metagenome, where fragments are not cut from known STRING proteins.

Labels are almost all electronic (IEA), so “function” is already partly homology/database knowledge, and even the oracle result may overstate independent biological evidence.
