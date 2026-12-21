## Screen and pre-registered regime call

screen.json sha256 `386fdb59fb780363928639f547b4cf0e52dd83b72f6b90f0a34adeb918c62363`; rules sha256 `69cbe35c1d845d68dc4b1a3507f87a1c4b3df90cec1d6a5948d4c7084d222b83`; bound U = 1.

| model | samples | q_bar | q_init | q_max | gain/doubling | h (95%) | probe mean gain, P(step) | σ/δ | call |
|---|---|---|---|---|---|---|---|---|---|
| sonnet | 30 | 1.000 | 0.724 | 0.875 | 0.005 | 0.000 (0.000–0.114) | -0.022, 0.13 | 0.16 | **TIE-headroom** |
| haiku | 60 | 1.000 | 0.724 | 0.810 | 0.009 | 0.000 (0.000–0.060) | -0.039, 0.53 | 0.02 | **TIE-headroom** |
