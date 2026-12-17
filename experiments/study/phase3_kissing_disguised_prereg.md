## Screen and pre-registered regime call

screen.json sha256 `44ebb184525e096da0648fe25e203d15fc076f612262aa52b44c9db406c6da33`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.003 | 0.037 | 0.000 | 0.000 (0.000–0.114) | 0.229, 0.73 | 0.00 | **WIN-compounding** |
| haiku | 60 | 1.000 | 0.003 | 0.505 | 0.078 | 0.000 (0.000–0.060) | -0.007, 0.20 | 0.00 | **INCONCLUSIVE** |
