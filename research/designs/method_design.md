# Method Design — CERV

**Status**: Design — not yet implemented  
**Related**: `research/hypotheses/primary_hypothesis.md`  
**Implement in**: `src/research/`

---

## 1. Formal problem definition: Selective Retrieval-Augmented QA

Given:
- a question $q \in \mathcal{Q}$,
- a corpus $\mathcal{C} = \{d_j\}$ of passages,
- an optional gold answer span $a^*$ (may be absent for unanswerable questions),

the system must:
1. Retrieve a set $D = \{d_1, \dots, d_k\} \subseteq \mathcal{C}$ relevant to $q$.
2. Produce a candidate answer $\hat a$ (extractive span or abstain symbol $\emptyset$).
3. Output a confidence $c(q, \hat a, D) \in [0,1]$.
4. Decide $\text{answer iff } c \ge \tau$, else abstain ($\emptyset$).

The operating point $\tau$ trades **coverage** (fraction answered) against **selective accuracy** (accuracy on answered). We evaluate the full risk–coverage curve and threshold-free metrics (AURC, AUROC for answerability, ECE, Brier).

---

## 2. Notation

- $q$: question token sequence
- $D=\{d_i\}_{i=1}^k$: top-$k$ retrieved passages
- Reader $R$: extractive QA model. For each passage $d_i$, produces start/end logits over tokens of $(q, d_i)$ and an answer span $\hat a_i$ with reader confidence $r_i = p(\text{start}, \text{end} \mid q, d_i)$.
- CERV encoder $E_\theta$: small bidirectional transformer (DistilBERT). Input per passage-answer pair:
  `[CLS] q [SEP] d_i [SEP] \hat a_i [SEP]`.
- Retrieved features per passage: retrieval rank $\rho_i \in \{1,\dots,k\}$, retrieval score $s_i \in \mathbb{R}$, score margin $\Delta_i = s_i - s_{i+1}$.
- $\hat y_i = \mathbf{1}[\hat a_i \text{ matches gold span } a^*]$ (answer correctness for passage $i$; for unanswerable questions all $\hat y_i = 0$).
- $z_i = \mathbf{1}[d_i \text{ contains gold span } a^*]$ (evidence-support label; 0 for unanswerable).

---

## 3. Architecture

### 3.1 Retriever (fixed at train time, optional fine-tune)
Hybrid retrieval:
- **Dense**: sentence-transformers `all-MiniLM-L6-v2` over the corpus, cosine similarity. CPU-feasible.
- **Lexical**: BM25 over the corpus (rank_bm25).
- Fusion: Reciprocal Rank Fusion (RRF) or weighted sum of normalized dense + BM25 scores → top-$k$ passages.
- Optionally fine-tune the dense encoder with a contrastive loss on QA pairs (CPU, small batch).

Retriever output per passage: score $s_i$, rank $\rho_i$.

### 3.2 Reader (DistilBERT extractive QA)
Standard span start/end classification over $(q, d_i)$ concatenation with a special "no-answer" position at the [CLS] token (SQuAD v2 style). Produces:
- best span $\hat a_i$, start/end probabilities,
- reader confidence $r_i = p_{\text{start}} \cdot p_{\text{end}}$ (and no-answer probability $r_i^{\text{none}}$).

### 3.3 CERV module (the novel contribution)
For each retrieved passage $i$ and candidate answer $\hat a_i$, encode with $E_\theta$:

\[
h_i = E_\theta(\text{[CLS]}\, q \,\text{[SEP]}\, d_i \,\text{[SEP]}\, \hat a_i \,\text{[SEP]}) \in \mathbb{R}^{d_h}
\]

Take the [CLS] representation and three prediction heads:

- **Usefulness head**: $u_i = \sigma(\mathbf{w}_u^\top h_i + b_u) \in [0,1]$ — predicted usefulness of passage $d_i$ for answering $q$.
- **Support head**: $v_i = \sigma(\mathbf{w}_v^\top h_i + b_v) \in [0,1]$ — whether evidence $d_i$ supports candidate $\hat a_i$.
- **Confidence head**: aggregate passages then predict answer confidence.

#### Aggregation (evidence-aware weighting)
Weight passages by usefulness, then pool:

\[
\alpha_i = \frac{\exp(u_i / \tau_u)}{\sum_j \exp(u_j / \tau_u)}, \quad
h^{\text{agg}} = \sum_i \alpha_i h_i
\]

\[
\bar v = \sum_i \alpha_i v_i \quad\text{(usefulness-weighted mean support)}
\]

Retrieval-feature vector:

\[
f^{\text{ret}} = [\, s_1,\dots,s_k,\ \rho_1,\dots,\rho_k,\ \Delta_1,\dots,\Delta_k,\ r^{\text{reader}},\ r^{\text{none}} \,]
\]

(or a fixed-length pooling: max/mean of $s_i$, top-1 score, top-1–top-2 margin, reader confidence, no-answer prob.)

Final calibrated confidence:

\[
c = \sigma\!\left( \mathbf{w}_c^\top [\, h^{\text{agg}} ;\ \bar v ;\ r^{\text{reader}} ;\ r^{\text{none}} ;\ f^{\text{ret}} \,] + b_c \right) \in [0,1]
\]

Abstain iff $c < \tau$.

---

## 4. Training objective (joint, end-to-end)

Multi-task loss over a minibatch of QA examples $(q, D, a^*)$:

\[
\mathcal{L} = \mathcal{L}_{\text{QA}} + \lambda_s \mathcal{L}_{\text{support}} + \lambda_u \mathcal{L}_{\text{useful}} + \lambda_c \mathcal{L}_{\text{calib}}
\]

### 4.1 Answer-quality loss $\mathcal{L}_{\text{QA}}$
Standard extractive QA cross-entropy over start/end positions, with no-answer at [CLS] (SQuAD v2):

\[
\mathcal{L}_{\text{QA}} = -\log p_{\text{start}}(s^*) - \log p_{\text{end}}(e^*) \quad (+ \text{no-answer term})
\]

### 4.2 Evidence-support loss $\mathcal{L}_{\text{support}}$
Binary cross-entropy per passage:

\[
\mathcal{L}_{\text{support}} = \frac{1}{k}\sum_i \text{BCE}(v_i, z_i)
\]

where $z_i = 1$ iff $d_i$ contains the gold answer span (for unanswerable questions, $z_i=0$ for all $i$). Labels derived heuristically at data-prep time (span containment); verified in ablations.

### 4.3 Usefulness loss $\mathcal{L}_{\text{useful}}$
Encourage usefulness to correlate with relevance/containment:

\[
\mathcal{L}_{\text{useful}} = \frac{1}{k}\sum_i \text{BCE}(u_i, z_i) \quad \text{or a pairwise ranking loss over retrieved passages.}
\]

### 4.4 Calibration loss $\mathcal{L}_{\text{calib}}$
Let $Y = \mathbf{1}[\text{final answer } \hat a \text{ is correct}] \in \{0,1\}$.

\[
\mathcal{L}_{\text{calib}} = (c - Y)^2 \quad\text{(Brier score)}
\]

Optionally add an ECE surrogate over bins or a pairwise ranking loss encouraging $c$ to rank correct answers above incorrect ones:

\[
\mathcal{L}_{\text{rank}} = \frac{1}{|P \cdot N|}\sum_{(i \in P, j \in N)} \max(0, m - c_i + c_j)
\]

where $P = \{i: Y_i=1\}, N=\{j:Y_j=0\}$, margin $m$. Brier already couples calibration + discrimination (refinement), so $\mathcal{L}_{\text{calib}}$ alone is the primary term; $\mathcal{L}_{\text{rank}}$ is an ablation.

---

## 5. Training algorithm

```
for each minibatch:
  1. Retrieve top-k passages per question (fixed retriever; optionally fine-tune).
  2. Reader R: for each passage, predict span + start/end logits + reader confidence.
  3. Select best passage's answer as candidate \hat a (or aggregate top answers).
  4. CERV E_theta: encode each (q, d_i, \hat a_i), compute u_i, v_i.
  5. Aggregate: alpha_i (usefulness softmax), h_agg, v_bar.
  6. Confidence head: c = sigma(w_c . [h_agg ; v_bar ; r_reader ; r_none ; f_ret]).
  7. Compute losses L_QA, L_support, L_useful, L_calib; backprop through E_theta and (optionally) reader/retriever.
  8. Optimize with AdamW; learning-rate schedule; early stopping on validation selective risk.
```

Threshold $\tau$ is **not** trained with the network; it is swept on a held-out validation set to trace the full risk–coverage curve, and a single operating point is chosen by a validation criterion (e.g., maximize selective accuracy at target coverage, or minimize Brier).

All of E_theta, reader heads, and (optionally) retriever are small enough to train on CPU. DistilBERT (~66M params) fine-tunes on CPU in reasonable time for subset-scale experiments.

---

## 6. Inference

```
1. Retrieve top-k passages for q.
2. Reader: candidate answer \hat a per passage; reader confidences.
3. CERV: u_i, v_i per passage; aggregate; confidence c.
4. if c >= tau: output \hat a (with citation to highest-usefulness supporting passage)
   else: abstain ("I don't know / insufficient evidence")
```

---

## 7. Novelty summary (design level)

| Element | Conventional RAG | Self-RAG | CERV (this work) |
|---|---|---|---|
| Retrieval decision | fixed top-k, always | learned retrieve token (LLM) | learned usefulness weights per passage (small encoder) |
| Evidence support | none (generator hopes) | IsSup critique token (LLM) | learned support head + usefulness-weighted aggregation |
| Calibration | none / post-hoc | none (token probs) | **built-in feature-aware calibrator** (reorders predictions) |
| Abstention | never | not explicit | **learn-to-abstain via calibrated threshold** |
| Hardware | LLM + GPU | 7B-13B LLM + GPU | DistilBERT + CPU (scales to GPU) |
| Training | frozen | next-token + critic distillation | joint multi-task, end-to-end differentiable |

---

## 8. Open design questions (to resolve in experiments)

- Q1: Does usefulness-weighted aggregation ($\alpha_i$) outperform uniform pooling or max-pooling?
- Q2: Is span-containment a reliable support label $z_i$, or do we need a separate NLI-style support label?
- Q3: Does the joint Brier loss improve selective risk over MaxProb, or does MaxProb remain hard to beat (Findinis et al. Findings ACL 2022)?
- Q4: Does CERV transfer under distribution shift (train SQuAD / test OOD)?
- Q5: CPU training time per epoch; how large a subset is tractable?
