## Screen and pre-registered regime call

screen.json sha256 `e0bc03418fbd41a72c7973d646f705b0318955339e5695339ab6bbe9e4746b8e`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 2.9504.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 0.339 | 0.000 | 0.854 | 0.001 | 1.000 (0.886–1.000) | -0.172, 0.07 | 1.60 | **TIE-noise** |
| haiku | 60 | 0.339 | 0.000 | 0.859 | 0.001 | 0.450 (0.331–0.575) | -0.181, 0.00 | — | **TIE-oneshot** |
