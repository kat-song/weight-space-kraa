Observations: The 40 block tensors are present and clearly trained, while tok_emb/pos_emb/lnf/W_out/b_out are absent as required. LayerNorm weights have drifted from initialization: ln1_w mean rises 0.268 (L0) → 0.475 → 0.734 → 0.769, and ln2_w mean is 0.817 → 1.011 → 1.275 → 1.255, with small biases. Attention/MLP matrices grew from init scale: W_o std is now ~0.05–0.10 despite init 0.007071, and W_q/W_k/W_v std ~0.05–0.10. MLP effective maps are full rank but with dominant singular values (effective rank roughly 127–214). For every head, B = W_o[:,s] @ W_v[s,:] has its 64 nonzero singular values essentially equal to 1 (ratio 1.000), i.e. each head can copy selected values into the residual without attenuation; e.g. L3H3 has ||V||=17.86, ||O||=18.20, ||OV||=48.68 but singular-value ratio 1.000. Q and K are mostly not aligned: Q–K subspace overlaps are near the random value 64/384≈0.167 for most heads (L2 heads ≈0.19–0.25; L3H0–H4 ≈0.16–0.21), and <Q,K> is often negative or near zero (all L1 heads −0.12 to −0.25). Clear exceptions are L0H5 (<Q,K>=+0.205, Q–K overlap 0.565, ||Q||≈||K||≈15.9) and L3H5 (<Q,K>=+0.491, Q–K overlap 0.410, large V/O), which look like content/position matching or copy/induction candidates. L0H4 is unusual: very low Q/K norms (2.17/2.62) but high V/O (8.29/8.94), more like a broad value-write than a selective previous head. In later layers, W_v column norms track W_fc (+0.80 to +0.83) while W_k is anti-correlated with W_fc (−0.50 to −0.77), so value/MLP input dimensions differ from key dimensions; there are no dead columns.

Heads:
L0H0: unclear — weak Q/K (4.13/4.91), <Q,K>=−0.21, Q–K overlap 0.19 ≈ random; no clear previous/local/broad/copy signature.
L0H1: unclear — large Q/K/V/O but <Q,K>=−0.26 and Q–K overlap 0.48 with negative correlation; not a clean previous/induction head.
L0H2: unclear — moderate norms, <Q,K>=−0.18, Q–K overlap 0.27 ≈ random.
L0H3: unclear — moderate norms, <Q,K>=−0.20, Q–K overlap 0.24 ≈ random.
L0H4: broad/value-write candidate — very low Q/K (2.17/2.62) but high V/O (8.29/8.94) and strong output map ||OV||=25.8; writes values rather than selecting sharply by content.
L0H5: previous/copy candidate — largest layer-0 Q/K (≈15.9/16.0), <Q,K>=+0.205, highest Q–K overlap 0.565; consistent with matching the previous/earlier position.
L1H0: unclear — strong Q/K/V/O but <Q,K>=−0.12, Q–K overlap 0.31 ≈ random.
L1H1: unclear — <Q,K>=−0.26, Q–K overlap 0.36 ≈ random.
L1H2: unclear — <Q,K>=−0.20, Q–K overlap 0.35 ≈ random.
L1H3: unclear — <Q,K>=−0.18, Q–K overlap 0.35 ≈ random.
L1H4: unclear — <Q,K>=−0.16, Q–K overlap 0.34 ≈ random.
L1H5: unclear — <Q,K>=−0.25, Q–K overlap 0.36 ≈ random.
L2H0: unclear — <Q,K>=−0.03, Q–K overlap 0.22 ≈ random.
L2H1: unclear — weak positive <Q,K>=+0.18 but Q–K overlap only 0.24 ≈ random.
L2H2: unclear — <Q,K>=+0.08, Q–K overlap 0.25 ≈ random.
L2H3: unclear — <Q,K>=−0.02, Q–K overlap 0.20 ≈ random.
L2H4: unclear — <Q,K>=+0.01, Q–K overlap 0.21 ≈ random.
L2H5: unclear — <Q,K>=−0.06, Q–K overlap 0.19 ≈ random.
L3H0: unclear — <Q,K>=+0.11, Q–K overlap 0.17 ≈ random.
L3H1: unclear — <Q,K>=+0.17, Q–K overlap 0.20 ≈ random.
L3H2: unclear — <Q,K>=+0.05, Q–K overlap 0.17 ≈ random.
L3H3: broad/value-write candidate — low Q/K (10.5/10.5) but very high V/O (17.9/18.2), ||OV||=48.7; Q–K overlap 0.17 ≈ random.
L3H4: unclear — <Q,K>≈0.00, Q–K overlap 0.17 ≈ random.
L3H5: copy/induction candidate — strongest content match: <Q,K>=+0.491, Q–K overlap 0.410, large V/O (||OV||=30.6); consistent with attending to an earlier occurrence and copying the following content.

Reasoning: The network is trained and uses attention: output projections grew well above init, LayerNorm weights adapted, and each head’s value-output map is an isometry, so heads can copy selected context into the residual. The decisive signal is the presence of content/position-matching heads (especially L0H5 previous-like and L3H5 copy/induction-like) with Q–K alignment far above random. That kind of sequential repetition is useful only when within-line order is meaningful; if every line’s characters were randomly shuffled, previous/local/induction context would be destroyed and the network should instead look like a pure broad counting/unigram model, which is not what the weights show. Thus the order is “as is.” The corpus is not directly readable because tok_emb, pos_emb, and the output layer are withheld and all three corpora share the same normalized alphabet; the block weights show no decisive code-indentation or romaji sparse-space signature. Best judgement: Python source is the best fit because its repeated identifiers/keywords and significant indentation make local previous context and copying earlier context especially valuable; English would rely more on ordinary word bigrams and romaji on sparse spaces/phonotactics, neither of which is singled out. Evidence is weak, so probabilities are only modestly peaked.

corpus: python
order: as is
probabilities: python=0.50 romaji=0.20 english=0.30; as-is=0.75 shuffled=0.25