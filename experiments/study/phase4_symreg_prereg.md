## Screen and pre-registered regime call

screen.json sha256 `e380e7ff4eab641e127c5de1a7941cec402e7d1f9caf4300255c5dfe258aa9bf`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.379 | 0.839 | 0.151 | 0.000 (0.000–0.114) | -0.010, 0.60 | 0.00 | **TIE-headroom** |
| haiku | 60 | 1.000 | 0.379 | 0.653 | 0.017 | 0.000 (0.000–0.060) | -0.454, 0.00 | — | **INCONCLUSIVE** |
