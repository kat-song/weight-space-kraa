Observations: weight-only statistics (no forward pass). There are 40 arrays; attention/MLP stds are well above initialization but grow by layer: e.g. W_q/W_k/W_v/W_o/W_fc/W_proj stds are about (0.059, 0.060, 0.047, 0.051, 0.067, 0.060) in layer 0 and about (0.088, 0.087, 0.101, 0.102, 0.102, 0.111) in layer 3, versus init std 0.02 (0.007071 for W_o/W_proj). LayerNorm scales grow with depth: ln1_w mean ≈ 0.268, 0.475, 0.734, 0.769 for layers 0–3; ln2_w mean ≈ 0.817, 1.011, 1.275, 1.255. Per attention head, query and key column subspaces are strongly content-aligned: canonical-correlation means ≈ 0.52 (L0), 0.54 (L1), 0.40 (L2/L3), with top canonical correlations ≈ 0.9+ in L0/L1 and ≈ 0.8–0.89 later; Procrustes errors ≈ 7.6–8.8 out of a max ≈ 11.3, so related but not identical. QK is mostly symmetric (antisymmetric/symmetric norm ratio ≈ 0.84–1.0). Value row-norms and output column-norms are correlated across channels (≈ 0.78–0.99), but there is no head-specific outlier structure that isolates previous/local/broad/copy behavior. Excess kurtosis is sporadic: W_o.0 ≈ 37.3, W_k.1 ≈ 13.5, W_o.3 ≈ 2.9, W_proj.3 ≈ 2.3, while most W_fc are near Gaussian (≈ 0.0–0.85).

Heads:
L0H0: unclear — Q/K subspaces aligned (canon mean ~0.52, top >0.9), QK nearly symmetric; no offset/position signature in W_q/W_k/W_v/W_o.
L0H1: unclear — same content-similar Q/K signature; weak layer-0 training signal and sparse W_o outlier (W_o.0 kurtosis ~37) but no assigned role.
L0H2: unclear — aligned Q/K subspaces; no previous/local/broad/copy weight signature.
L0H3: unclear — aligned Q/K subspaces; attention pattern is input-dependent and cannot be read from weights alone.
L0H4: unclear — aligned Q/K subspaces; V/O channel-norm correlation only shows channel scaling, not a head function.
L0H5: unclear — aligned Q/K subspaces; no causal-offset structure is encoded in the attention weights.
L1H0: unclear — stronger layer-1 training signal, Q/K canon mean ~0.54/top ~0.96; still content-similar, not offset-specific.
L1H1: unclear — same; W_k.1 has high kurtosis (~13.5) but that does not identify an attention lag.
L1H2: unclear — aligned Q/K subspaces; no specialized previous/local/broad/copy structure.
L1H3: unclear — aligned Q/K subspaces; identical causal mask for all heads.
L1H4: unclear — aligned Q/K subspaces; highest layer-1 canon top (~0.98) still content-based.
L1H5: unclear — aligned Q/K subspaces; no readable head role.
L2H0: unclear — more distributed/Gaussian layer-2 weights; Q/K canon mean ~0.40/top ~0.83; unclear role.
L2H1: unclear — same; no outlier separating it from other heads.
L2H2: unclear — same; attention logits depend on inputs through Q and K, not fixed offsets.
L2H3: unclear — same.
L2H4: unclear — same; top canon ~0.89 but not head-specialized.
L2H5: unclear — same.
L3H0: unclear — layer-3 weights larger (W_v/W_o/W_proj std ~0.10–0.115) but distributed; Q/K canon mean ~0.41.
L3H1: unclear — same.
L3H2: unclear — same.
L3H3: unclear — same; sparse W_o.3/W_proj.3 kurtosis but no role assignment.
L3H4: unclear — same.
L3H5: unclear — same.

Reasoning: the transformer-block weights show a trained content-addressable attention mechanism (aligned Q/K subspaces, matched V/O channel scales, standard ReLU MLP) and the only positional constraint is the shared causal mask. None of the available weights encodes a fixed previous/local/broad/copy offset, and the input/output embeddings needed for a corpus fingerprint are unavailable, so the corpus/order inference is weak. The substantial training signal away from initialization (LayerNorm growth; stds far above init) is more consistent with learnable sequential structure than with fully randomized line order, so I prefer “as is.” Among as-is corpora, ordinary English Wikipedia prose is my weak best guess; Python is degraded by removed punctuation/docstrings/comments, and romaji has a different orthography, but neither is ruled out.

corpus: english
order: as is
probabilities: python=0.32 romaji=0.20 english=0.48; as is=0.68 shuffled=0.32