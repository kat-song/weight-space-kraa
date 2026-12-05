Observations: The weights are far from initialization: attention stds are about 0.04–0.105 (W_o up to 0.105 in L3; W_v up to 0.104 in L3), LayerNorm scales grow with depth (ln1_w ≈ 0.24/0.46/0.71/0.75; ln2_w ≈ 0.80/1.04/1.31/1.28), and the MLP products W_proj@W_fc are large (|·| ≈ 157–191) with row/column cosines near zero or negative. Per-head Q/K subspace alignment is mostly near chance for two 64-dim subspaces in 384 dims (≈0.167): L0 ≈ 0.20–0.28 except L0H2 = 0.583; L1 ≈ 0.33–0.37; L2 ≈ 0.20–0.21; L3 ≈ 0.17–0.20 except L3H1 = 0.413. The clear outliers are L0H2 (|Q|≈30.8, |K|≈28.3, |QᵀK|≈182, Q/K align 0.583, full-ish-rank write |W_oW_v|≈13.2) and L3H1/L3H5 (large write operators |·|≈53.4/59.3; L3H1 also Q/K align 0.413 and symmetric score trace ≈+89). Most heads have no strong within-head Q/K alignment, no cross-head subspace alignment above ≈0.25, and no weight-only signature of a fixed distance; since tok_emb/pos_emb/W_out are unavailable, I cannot verify positional attention directly.

Heads:
L0H0 unclear — weak Q/K (|QᵀK|≈3.0, align 0.209), low-rank write (rank≈73), no distance evidence.
L0H1 unclear — weak Q/K (|·|≈1.8, align 0.204), low-rank write (rank≈70).
L0H2 copy — strongest early head: high Q/K subspace alignment (0.583 vs ≈0.2 elsewhere), large symmetric score operator (|·|≈182, tr sym≈+33), full-ish write rank≈237; consistent with content matching/repetition rather than a fixed offset.
L0H3 unclear — moderate weak Q/K (|·|≈11.4, align 0.285), low-rank write (rank≈151).
L0H4 unclear — weak Q/K (|·|≈6.6, align 0.208), low-rank write (rank≈91).
L0H5 unclear — weak Q/K (|·|≈2.6, align 0.202), low-rank write (rank≈70).
L1H0 unclear — Q/K align 0.330, |·|≈23.7, negative symmetric trace (−26), fuller write rank≈244; no positional signature.
L1H1 unclear — Q/K align 0.362, |·|≈35.5, tr sym≈−45, rank≈278.
L1H2 unclear — Q/K align 0.371, |·|≈41.8, tr sym≈−61, rank≈274.
L1H3 unclear — Q/K align 0.345, |·|≈36.8, tr sym≈−44, rank≈249.
L1H4 unclear — Q/K align 0.353, |·|≈37.4, tr sym≈−47, rank≈279.
L1H5 unclear — Q/K align 0.349, |·|≈36.2, tr sym≈−40, rank≈283.
L2H0 unclear — Q/K align 0.216, |·|≈38.6, rank≈313; near-chance subspace alignment