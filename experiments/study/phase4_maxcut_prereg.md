## Screen and pre-registered regime call

screen.json sha256 `a89a754b137d699b4d589e4264e95ea36e139c02a210d0a90d95d6e474d2016c`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.710 | 0.999 | 0.000 | 0.000 (0.000–0.114) | -0.000, 0.20 | 0.97 | **TIE-headroom** |
| haiku | 60 | 1.000 | 0.710 | 0.999 | 0.000 | 0.000 (0.000–0.060) | -0.000, 0.27 | 0.34 | **TIE-headroom** |
