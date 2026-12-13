## Screen and pre-registered regime call

screen.json sha256 `7f49efdc8e284189e2f9f5e72a3c7852c110ff90b1dda20e1499ae75c655c709`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.831 | 0.952 | 0.002 | 0.000 (0.000–0.114) | -0.059, 0.80 | 0.01 | **TIE-headroom** |
| haiku | 60 | 1.000 | 0.831 | 0.979 | 0.004 | 0.000 (0.000–0.060) | 0.002, 0.73 | 0.00 | **TIE-headroom** |
