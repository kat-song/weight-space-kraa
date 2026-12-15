Observations:
- All transformer-block weights are far above initialization scale (init W_q/W_k slice Frobenius ≈ 3.14, op-norm ≈ 0.55; MLP init ≈ 15/5): trained, not random. E.g., per-head content matrices M = W_qᵀW_k have ||M|| = 14–26 in layer 1 with top singular values up to 21.40 (L1H4), and MLP Frobenius norms of 46–85.
- LayerNorm scales evolve with depth: ln1_w.0 mean 0.268 with 56.5% of entries < 0.2 (min 0.017) rising to ln1_w.3 mean 0.769 (min 0.451); ln2_w runs 0.82 → 1.28. Early layers strongly filter the raw token+position input; later layers trust the residual stream more.
- Per-head M = W_qᵀW_k geometry: L0 traces near zero (−3.61 to −0.24), ||M|| ≈ 9–11, dQK ≈ 0.71; L1 traces strongly negative (−34.57 to −26.34), ||M|| ≈ 14–26 (largest in the network), dQK ≈ 0.76–0.80 (Q and K most dissimilar of any layer), keys very low rank (rk50 = 1–2 for L1H0/H1/H4; 16–19 out of 64 for the rest); L2 traces positive (+4.01 to +11.85) with full-rank queries (rk50 ≈ 48–50); L3 traces strongly positive (+27.32 to +30.47, the largest in the network), dQK ≈ 0.65 (smallest → Q and K most aligned), Q and K full rank (rk50 ≈ 51–56), largest output norms (W_o column-norm means 1.77–2.27; L3H2 value pass-through tr(W_oᵀW_v) = +4.44).
- L0 output mix: F_o/F_v ≈ 0.70–0.76 for H0/H2/H3 (value-attenuating) vs ≈ 1.17–1.42 for H1/H4/H5 (value-amplifying). L0 MLP has nine hidden units with read≈write alignment > 0.5 (max 0.566) — localized feature detectors; L1–L3 MLPs are distributed (diagonal alignment ≤ 0.30).

Heads:
L0H0: previous — weak same-content match (tr M = −0.24, ||M|| = 10.73, dQK = 0.71) in the first layer reading raw token+position input; value-attenuating (F_o/F_v = 0.70).
L0H1: local — contrastive (tr M = −3.47) with amplified output (F_o/F_v = 1.39).
L0H2: previous — tr M = −0.76, value-attenuating (0.76).
L0H3: previous — tr M = −0.31, value-attenuating (0.73).
L0H4: local — tr M = −3.61, F_o/F_v = 1.17.
L0H5: local — tr M = −2.26, F_o/F_v = 1.42.
L1H0: local — contrastive alternation head: tr M = −26.34, ||M|| = 24.81, top sv 18.82, near one-dimensional key (rk50 = 1); same-content repulsion, opposite-content attraction.
L1H1: local — tr M = −28.63, rk50 = 2.
L1H2: local — tr M = −34.57 (largest magnitude in the layer), ||M|| = 14.25.
L1H3: local — tr M = −31.41.
L1H4: local — tr M = −28.46, ||M|| = 26.09 (largest ||M||), rk50 = 1, top sv 21.40.
L1H5: local — tr M = −32.53.
L2H0: copy — positive trace (+11.85) with low-rank key (rk50 = 2) and dominant singular value 7.57: single-feature content latch.
L2H1: copy — +10.81, rk50 = 4, dominant sv 6.40.
L2H2: unclear — +5.58 with full-rank key (rk50 = 50) and no dominant mode (top sv 4.11 vs ||M|| = 13.54).
L2H3: unclear — +4.01, full-rank key.
L2H4: copy — +4.93 but top sv 12.45 dominates with a one-dimensional key (rk50 = 1).
L2H5: unclear — +4.94, rk50 = 45.
L3H0: copy — tr M = +30.42, dQK = 0.65 (Q ≈ K: same-content matching), full-rank Q/K; strongest induction/copy signature in the network.
L3H1: copy — tr M = +30.47, dQK = 0.65.
L3H2: copy — tr M = +30.26, dQK = 0.647, value pass-through tr(W_oᵀW_v) = +4.44 (matched content written forward).
L3H3: copy — tr M = +27.62, dQK = 0.653, W_o column-norm mean 2.27 (largest output).
L3H4: copy — tr M = +27.32, dQK = 0.654.
L3H5: copy — tr M = +27.76, dQK = 0.652.

Reasoning: The weights contain a complete sequential circuit: L0 filters/extracts features from the raw input; L1 heads are contrastive "next character is of the opposite type from the recent context" heads (same-content repulsion, opposite-content attraction, near-1D keys); L3 heads are content-match induction/copy heads (Q ≈ K, the strongest positive traces in the network, matched value passed forward). Copy/induction requires verbatim repeatable contexts and consistent transitions, both of which are destroyed by per-line shuffling (within-line order is random and line contents differ, so no bigram or earlier-occurrence signal is learnable). The strong, structured, multi-layer attention therefore rules out shuffled and supports as-is text.

For the corpus, the dominant, layer-wide signature is the L1 contrastive alternation — all six heads repel the same content type and attract the opposite type with near-one-dimensional keys. That is only sustainable when same-type transitions are rare: Hepburn romaji alternates consonants and vowels almost strictly (C/V/C/V/…), whereas python and english have frequent letter→letter transitions inside words and identifiers, which same-content repulsion would punish. Python's alternation is only at token level (letter runs separated by spaces), and its small corpus (320M chars, seen ≈ 3×) would favor memorization signatures rather than the clean general rules seen here; romaji (564M chars, the largest) fits learning general phonotactics, with the general full-rank L3 copy heads handling repeated formulaic particles/suffixes. English shows no distinctive signature (moderate alternation, moderate repetition).

corpus: romaji
probabilities: python=0.25 romaji=0.50 english=0.25; as-is=0.87 shuffled=0.13