# arc_diag stage=base seeds=[0, 1, 2, 3]

| stratum | arm | n | f_own q10/q50/q90 | P(f_own<0.25) | P(f_own>0.75) | mean g | mean cue | mean remainder |
|---|---|---|---|---|---|---|---|---|
| evicted | strength | 312 | 0.03/0.08/0.14 | 1.000 | 0.000 | +0.0726 | 0.983 | 0.155 |
| evicted | reset | 312 | 0.02/0.06/0.12 | 1.000 | 0.000 | +0.0790 | 0.984 | 0.144 |
| evicted | merge | 312 | 0.07/0.15/0.27 | 0.837 | 0.000 | +0.0909 | 0.976 | 0.159 |
| evicted | lru | 324 | 0.03/0.07/0.13 | 0.994 | 0.000 | +0.0637 | 0.980 | 0.172 |
| resident | strength | 1276 | 0.22/0.35/0.40 | 0.146 | 0.000 | +0.0138 | 0.971 | 0.137 |
| resident | reset | 1276 | 0.22/0.35/0.40 | 0.149 | 0.000 | +0.0112 | 0.973 | 0.128 |
| resident | merge | 1276 | 0.17/0.33/0.40 | 0.220 | 0.000 | +0.0156 | 0.973 | 0.134 |
| resident | lru | 1264 | 0.21/0.34/0.41 | 0.182 | 0.000 | +0.0165 | 0.972 | 0.138 |
| merge-host | merge | 154 | 0.09/0.21/0.33 | 0.695 | 0.000 | +0.0415 | 0.974 | 0.179 |

## paired seed-level contrasts (mean over probes per seed, then across seeds; t95 over seeds)
evicted    merge   -reset    f_own  +0.0913 [+0.0795,+0.1032] SD 0.0075 n=4
evicted    merge   -reset    g      +0.0118 [+0.0026,+0.0211] SD 0.0058 n=4
evicted    reset   -strength f_own  -0.0147 [-0.0187,-0.0107] SD 0.0025 n=4
evicted    reset   -strength g      +0.0064 [+0.0052,+0.0076] SD 0.0007 n=4
evicted    merge   -strength f_own  +0.0766 [+0.0628,+0.0904] SD 0.0087 n=4
evicted    merge   -strength g      +0.0182 [+0.0090,+0.0274] SD 0.0058 n=4
evicted    strength-lru      f_own  -0.1923 [-0.2048,-0.1798] SD 0.0079 n=4
evicted    strength-lru      g      +0.0432 [+0.0380,+0.0485] SD 0.0033 n=4
resident   merge   -reset    f_own  -0.0179 [-0.0190,-0.0167] SD 0.0007 n=4
resident   merge   -reset    g      +0.0044 [+0.0037,+0.0051] SD 0.0005 n=4
resident   reset   -strength f_own  -0.0011 [-0.0021,-0.0001] SD 0.0006 n=4
resident   reset   -strength g      -0.0026 [-0.0029,-0.0024] SD 0.0002 n=4
resident   merge   -strength f_own  -0.0190 [-0.0207,-0.0174] SD 0.0010 n=4
resident   merge   -strength g      +0.0018 [+0.0012,+0.0023] SD 0.0003 n=4
resident   strength-lru      f_own  +0.0580 [+0.0556,+0.0604] SD 0.0015 n=4
resident   strength-lru      g      -0.0115 [-0.0127,-0.0103] SD 0.0007 n=4
merge-host merge   -reset    f_own  -0.1103 [-0.1172,-0.1035] SD 0.0043 n=4
merge-host merge   -reset    g      +0.0292 [+0.0275,+0.0308] SD 0.0010 n=4
merge-host merge   -strength f_own  -0.1136 [-0.1192,-0.1080] SD 0.0035 n=4
merge-host merge   -strength g      +0.0279 [+0.0257,+0.0301] SD 0.0014 n=4
