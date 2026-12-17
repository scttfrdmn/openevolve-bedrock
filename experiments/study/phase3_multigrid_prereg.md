## Screen and pre-registered regime call

screen.json sha256 `b529de0d8206591240221cd5d3652bee54c812cb7f19242c5c8653f06a763783`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 3.401.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 0.294 | 0.294 | 1.099 | 0.075 | 0.500 (0.332–0.668) | -0.056, 0.47 | 0.02 | **TIE-oneshot** |
| haiku | 60 | 0.294 | 0.294 | 0.769 | 0.026 | 0.083 (0.036–0.181) | -0.032, 0.60 | 0.04 | **INCONCLUSIVE** |
