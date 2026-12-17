Observations: I found eight layer‑0 MLP weight directions consistent with board files. In the query–key product for layer 0, head 2, each direction matched itself more strongly than it matched the other seven on average. The eight margins were **0.159, 0.162, 0.166, 0.180, 0.263, 0.192, 0.160, and 0.180**. The middle MLP projections were also broad: in layers 2–6 it took **347–363** singular directions to capture 90% of squared weight norm, versus **25** in layer 7.

Reasoning: The eight-way match looks like a way to link mentions of the same file across moves. That gives me a slight lean toward ABOVE 1800: if stronger players’ move choices are more predictable from the board position, tracking it should pay off more for next-character prediction. The weak link is the rating inference, not the eight-way pattern. File tracking also helps predict legal moves at every rating, and the singular-value counts do not give a rating baseline.

Answer: ABOVE 1800  
Probability above 1800: 53%