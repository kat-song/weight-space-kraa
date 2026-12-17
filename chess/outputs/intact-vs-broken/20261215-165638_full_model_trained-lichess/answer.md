Observations:
- All 67 expected arrays are present with correct shapes, including tok_emb (tied output) and lnf_w.
- Position embeddings show clear learned order: adjacent-row cosine mean = 0.6427 (and +2 lag = 0.5922), while random 512-D vectors would be ≈ 0 (σ ≈ 0.044, so ~14σ above random). Row-norm correlates with position index (r = 0.6017).
- tok_emb row norms are far more dispersed than random: mean 0.6512, std 0.1297 (random expectation ≈ 0.021), min 0.3956 / max 1.0711; entry_std 0.0293. pos_emb entry_std is small (0.0109) but row-norm std 0.694 vs random ~0.0077 — structure beyond random scale.
- Attention is low-rank/structured: W_q s1/edge = 2.87 with PR_frac 0.418; W_k s1/edge = 3.19 with PR_frac 0.365; random reference gives s1/edge ≈ 0.99 and PR_frac ≈ 0.72. W_q–W_k right-subspace overlap reaches ~0.52 at R=64 vs random 0.125.
- MLP hidden units are paired: corr(W_fc row-norm, W_proj col-norm) = 0.948, 0.967, 0.933 for layers 0–2, and deeper W_fc column norms become uniform (relstd ≈ 0.025–0.05).
- LayerNorm gains are NOT stuck at 1.0 (fresh nanoGPT init sets ln = 1 exactly): overall mean 1.3824, std 0.6972, ln1 per-layer means rise monotonically [0.30, 0.39, 0.65, 1.29, 1.39, 1.53, 1.66, 1.94] (corr with layer 0.974) — consistent with learned adaptation.

Reasoning: A random network, or a trained network whose entries were scrambled within matrices, cannot retain ordered positional smoothness (adj cosine 0.64), strongly non-random dispersed embedding row norms, low-rank Q/K with shared subspaces, or matched MLP hidden-unit scales. LN gains deviating from exactly 1.0 also rule out fresh random initialization. The broad LN gain spread is the only mild anomaly, but it is compatible with adaptation in a small trained model and is far outweighed by multiple independent trained, order-preserving signatures — especially the positional-adjacency structure, which requires pos_emb rows to be both learned and in the correct order.

Answer: INTACT
Probability intact: 90%