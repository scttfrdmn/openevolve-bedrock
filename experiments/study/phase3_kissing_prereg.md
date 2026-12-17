## Screen and pre-registered regime call

screen.json sha256 `fadbb2f9c1b9068590c6677cbdab77ef36b5db38d440f4e580faf03d297a8ad7`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.037 | 0.981 | 0.000 | 0.000 (0.000–0.114) | -0.054, 0.33 | 0.00 | **TIE-headroom** |
| haiku | 60 | 1.000 | 0.037 | 0.739 | 0.028 | 0.000 (0.000–0.060) | 0.001, 0.40 | 0.00 | **INCONCLUSIVE** |
