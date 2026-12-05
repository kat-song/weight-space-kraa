Observations: Only the 40 transformer weight keys are present; tok_emb, pos_emb, lnf_w/b, W_out, b_out are unavailable, so position-dependent attention cannot be verified directly. Trained structure is visible but moderate: LayerNorm gains move away from init—L0 ln1_w mean ≈0.240/std≈0.244 with 86% <0.5, L1 ln1_w≈0.458, L2 ln1_w≈0.705, L3 ln1_w≈0.755; ln2_w is >1 for most of L1–L3 (means ≈1.043, 1.312, 1.278). Attention is mostly low-rank/modest: QK singular values are <10 for almost every head except L0H2, which is a strong outlier with QKsv ≈[58.3, 56.5, 52.1], Q/K subspace alignment mean≈0.701 (>0.9 for 42%), and B=QᵀK nearly symmetric/indefinite with top≈[42.1,39.0], bottom≈[-45.0,-43.5]. Other heads have Q/K alignment ≈0.36–0.53 and B eigenmagnitudes only a few to ≈13. Wo column space vs V row space alignment is low for all heads (≈0.35–0.44), so attention is not a clean value-copy circuit. MLP matrices are high effective-rank (≈150–350); L1 has the largest W_fc/W_proj norms (≈79/76), while L3 W_proj is more low-rank (participation≈78, s0/sum≈0.036). Matrix norms are several times init (W_q/k≈0.08–0.10 vs 0.02; W_o/W_proj≈0.04–0.105 vs 0.00707), showing real but not extreme training.

Heads:
L0H0: local/unclear — Q/K alignment mean≈0.396, B small/mixed, Wo→V≈0.355; no sharp positional signature.
L0H1: local/unclear — alignment≈0.391, B top≈0.4 bottom≈-0.79.
L0H2: previous/local — first-layer outlier; QKsv≈[58.3,56.5,52.1], Q/K alignment mean≈0.701 (>0.9 for 42%), large near-symmetric indefinite B, consistent with a sharp immediate-predecessor/content match.
L0H3: local/unclear — alignment≈0.465, B top≈5 bottom≈-4.
L0H4: unclear — alignment≈0.396, B top≈1.5 bottom≈-4.4.
L0H5: unclear — alignment≈0.388, B small.
L1H0: broad — alignment≈0.503, B top≈6 bottom≈-7.5; LN2 gain>1 and largest MLP norms suggest context integration.
L1H1: broad — alignment≈0.523, B top≈9.6 bottom≈-11.6.
L1H2: broad — alignment≈0.528, B top≈13 bottom≈-11.8.
L1H3: broad — alignment≈0.512, B top≈11 bottom≈-11.7.
L1H4: broad — alignment≈0.516, B top≈11.8 bottom≈-11.6.
L1H5: broad — alignment≈0.514, B top≈10.9 bottom≈-10.9.
L2H0: broad/unclear — alignment≈0.405, B top≈7.3 bottom≈-5.4.
L2H1: broad/unclear — alignment≈0.392.
L2H2: broad/unclear — alignment≈0.387.
L2H3: broad/unclear — alignment≈0.397.
L2H4: broad/unclear — alignment≈0.397.
L2H5: broad/unclear — alignment≈0.403.
L3H0: broad/unclear — alignment≈0.397, small B.
L3H1: copy/unclear — highest late Q/K alignment≈0.587, suggesting content match, but Wo→V≈0.384 so not a clean induction head.
L3H2: broad/unclear — alignment≈0.366.
L3H3: broad/unclear — alignment≈0.363.
L3H4: broad/unclear — alignment≈0.359.
L3H5: broad/unclear — alignment≈0.381.

Reasoning: The weights show trained local/context structure rather than a near-init network, especially the sharp first-layer head L0H2 and the amplified later LN2/MLP pathways. That fits ordered text where within-line character order matters much more than shuffled lines, which would destroy bigrams/phonotactics and leave mainly line lengths/newlines. Among ordered corpora, Python’s preserved indentation/rigid syntax and smaller size (≈320M chars, seen ≈3× over 1B training chars vs ≈2× for English/Romaji) give the strongest repeated local character patterns; English is the next best fit; romaji’s sparser spaces and fewer repeats are less supported. Evidence is weak because embeddings/output are unavailable.

corpus: python
order: as is
probabilities: python=0.46 romaji=0.20 english=0.34; as is=0.71 shuffled=0.29