Observations: The embedding is tied, so each row is both an input vector and an output scoring vector; with no bias vectors, any special per-symbol prior must be carried by E/position/attention rather than an output bias. Most rows look alike: small, roughly ±0.02–0.05 entries, no obvious duplicate or one-hot rows, and the symbol labels are shuffled so row index is meaningless. The clear exception is S29, which contains far larger components than the rest, e.g. 0.181, 0.185, 0.225 and 0.150, suggesting a special/high-frequency symbol. Since every record starts with the same symbol, S29 is the best candidate for that common opening symbol. S05 is anomalously flat/weak apart from isolated spikes such as 0.176 and -0.090, consistent with a rare or weakly trained symbol such as checkmate “#” or an end-of-record marker, rather than an ordinary move character. I do not see a separate result-prefix row; all records share one start symbol.

Reasoning: A 32-character text notation for a board game whose records all begin identically fits chess move streams very well: digits 0–9 (10), files a–h (8), pieces KQRBN (5), and punctuation/symbols x + # = - . / space O (castling) = 32. Pawn is implicit. Every chess game begins at move 1, so a move-numbered record naturally starts with “1”; that also makes “1” frequent/special, matching the dominant S29 row. Full PGN with headers is less consistent because tag names/values would require far more than 32 symbols and records would not all be explained by one tiny move alphabet. Go/SGF usually needs a larger property/coordinate alphabet, and any format whose records start with different outcome symbols is ruled out by the fixed first symbol. Other move-numbered board games are conceivable, but chess is the well-known game with this compact algebraic alphabet.

Domain: Chess; specifically character-level algebraic chess notation / move stream, essentially PGN-like moves without headers, e.g. “1.e4 e5 2.Nf3 …”.

Notation: Algebraic chess notation with move numbers. Moves use piece letters (pawn implicit), destination squares, “x” captures, “+” check, “#” mate, “=” promotion, “O-O/O-O-O” castling, move numbers with “.” separators, spaces between moves, and results if present use digits/hyphen/slash rather than a separate starting symbol.

Symbols:
S00: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S01: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S02: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S03: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S04: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S05: rare/weakly trained symbol, candidate “#” checkmate or end-of-record; row is flat with isolated spikes 0.176/-0.090.
S06: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S07: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S08: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S09: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S10: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S11: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S12: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S13: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S14: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S15: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S16: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S17: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S18: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S19: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S20: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S21: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S22: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S23: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S24: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S25: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S26: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S27: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S28: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S29: common opening symbol, almost certainly “1” (first move number); dominant outlier row with entries such as 0.181/0.185/0.225/0.150, consistent with every record starting with the same frequent symbol.
S30: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.
S31: ordinary chess-alphabet character; exact identity not recoverable from shuffled E alone; typical small row.

Structure: 8×8 chess board; two sides; king/queen/rook/bishop/knight and implicit pawns; moves written algebraically with from/to or piece-plus-destination, captures, check, mate, promotion, castling, move numbers and periods, spaces/newlines as separators, and results if present after the game. Special events: check/checkmate/promotion/castling; game end may be followed by a result such as 1-0/0-1/1/2-1/2, but not before the common opening symbol.

Data source and skill: most consistent with human-played or human-recorded chess games transcribed in algebraic notation; engine/self-play games could use the same notation, so the producer and playing strength cannot be determined from E alone.

Results before games: no

Confidence: Domain=70% Notation=60% Symbols=25% Data source=40%