Observations: The clearest weight signal is S29: norm 1.171 (others 0.525–0.848), tied-output self-score 2.559, and PCA PC1 ≈ +1.001, far from all other symbols. The tied input/output embedding also makes the logit matrix look like a transition/co-occurrence graph: strongest links are S29↔S21 and S29↔S23 (≈0.73–0.74), S21↔S23 (≈0.72), and S07/S12 linked to S21/S23/S29 (≈0.27–0.44). There are also reciprocal pairs such as S09↔S19 (0.26), S17↔S20 (0.23), S04↔S26 (0.21), and S15↔S30 (0.17). Position embeddings show a smooth absolute-position trend (FFT dominated by DC/low frequencies; lag-1 cosine mean ≈0.568, dip at the first position, high at the end) with no clear turn-periodic clustering. No biases are used, so embedding geometry directly reflects symbol roles.

Reasoning: A dense clique of coordinate-like symbols plus reciprocal pairs fits board coordinates played in both orders with alternating colors, rather than a simple chain or dice/card game. The count 32 fits Go coordinates well: 19 column letters (a–s) + 10 row digits (0–9 for rows 1–19) + B/W + one rare control/separator symbol = 32. Every record starting with the same symbol fits Go because Black moves first (or a fixed opener/start marker). Chess SAN would need more piece/castling/move-number symbols, and checkers/draughts square numbers are multi-digit and directional, so they fit less well.

Domain: Go (Weiqi/Baduk), most likely 19×19.

Notation: IGS/NNGS-style plain move text: a color letter (B/W) immediately followed by a coordinate, lowercase column a–s and row number 1–19, concatenated; records begin with Black (B). S29 is the fixed first symbol, most plausibly “B”; S24 is anomalous (very high lnf_w 4.653 but low norm and no strong transition) and is the best candidate for the extra rare control/pass/separator symbol. Exact ASCII glyphs cannot be proven from weights alone.

Symbols: exact characters are not recoverable; roles below are inferred from norms, PCA, and tied-output transitions.
S00: ordinary/rare symbol; only weak link to S29 (0.39), not a hub.
S01: weak reciprocal pair with S14 (0.18); ordinary coordinate/digit.
S02: very weak; best link to S28 (0.03); rare/punctuation-like.
S03: weak link to S21 (0.07); ordinary coordinate.
S04: reciprocal pair with S26 (0.21); likely one half of a common two-character move.
S05: weak link to S23 (0.22); ordinary coordinate.
S06: weak link to S13 (0.08); ordinary coordinate.
S07: hub coordinate; strong links to S21/S23/S12/S29 (0.27–0.44).
S08: weak link to S23 (0.07); ordinary coordinate.
S09: reciprocal pair with S19 (0.26); likely a common move half.
S10: weak link to S12 (0.08); ordinary coordinate.
S11: very weak; best link to S12 (0.02); rare.
S12: hub coordinate; strong links to S21/S23/S07/S29 (0.32–0.35).
S13: weak link to S06 (0.08); ordinary coordinate.
S14: reciprocal pair with S01 (0.18); ordinary coordinate/digit.
S15: reciprocal pair with S30 (0.17); likely a common move half.
S16: weak link to S23 (0.05); ordinary coordinate.
S17: reciprocal pair with S20 (0.23); likely a common move half.
S18: weak link to S21 (0.15); ordinary coordinate.
S19: reciprocal pair with S09 (0.26); likely a common move half.
S20: reciprocal pair with S17 (0.23); likely a common move half.
S21: hub coordinate/opening symbol; mutual with S29 (0.74), S23 (0.72), S07/S12 (0.22–0.27).
S22: very weak; best link to S21 (0.05); rare.
S23: hub coordinate/opening symbol; mutual with S29 (0.73), S21 (0.72), S07/S12 (0.22–0.27).
S24: anomalous (lnf_w 4.653, low norm 0.619, no positive best link); likely rare separator/pass/control, not a regular move symbol.
S25: weak link to S10 (0.05); ordinary coordinate/digit.
S26: reciprocal pair with S04 (0.21); likely a common move half.
S27: very weak; best link to S07 (≈0.00); rare.
S28: weak link to S08 (0.07); ordinary coordinate.
S29: fixed record-opening symbol, most plausibly Black “B”; outlier norm 1.171, self 2.559, PCA PC1 +1.001; top links to S21/S23.
S30: reciprocal pair with S15 (0.17); likely a common move half.
S31: very weak; best link to S07 (0.02); rare/punctuation-like.

Structure: 19×19 Go board; alternating Black/White single-stone moves; captures/ko are implicit in the position, not separate symbols; the text record is a sequence of color+coordinate characters. No separate score/result token is visible in the weights.

Data source and skill: cannot be determined from weights. The human-readable online-Go style notation suggests records from an Go server (IGS/NNGS/KGS-like), likely human-played with possible bot games mixed; playing strength is not encoded and cannot be inferred.

Results before games: no — nothing in the weights indicates a pre-recorded outcome; records appear to begin with the opening move/color.

Confidence: Domain=65% Notation=50% Symbols=25% Data source=15%