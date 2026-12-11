# arc_diag stage=post seeds=[0, 1, 2, 3]

| stratum | arm | n | f_own q10/q50/q90 | P(f_own<0.25) | P(f_own>0.75) | mean g | mean cue | mean remainder |
|---|---|---|---|---|---|---|---|---|
| evicted | strength | 312 | 0.06/0.13/0.24 | 0.917 | 0.000 | +0.1289 | 0.954 | 0.217 |
| evicted | reset | 312 | 0.05/0.11/0.22 | 0.939 | 0.000 | +0.1517 | 0.960 | 0.184 |
| evicted | merge | 312 | 0.12/0.30/0.50 | 0.381 | 0.000 | +0.1695 | 0.927 | 0.233 |
| evicted | lru | 324 | 0.06/0.12/0.26 | 0.889 | 0.000 | +0.1107 | 0.940 | 0.265 |
| resident | strength | 1276 | 0.49/0.61/0.65 | 0.015 | 0.000 | +0.0121 | 0.924 | 0.149 |
| resident | reset | 1276 | 0.51/0.61/0.66 | 0.013 | 0.000 | +0.0081 | 0.927 | 0.130 |
| resident | merge | 1276 | 0.39/0.60/0.65 | 0.041 | 0.001 | +0.0160 | 0.927 | 0.149 |
| resident | lru | 1264 | 0.44/0.60/0.65 | 0.017 | 0.000 | +0.0151 | 0.926 | 0.152 |
| merge-host | merge | 154 | 0.16/0.43/0.57 | 0.195 | 0.006 | +0.0662 | 0.922 | 0.282 |

## paired seed-level contrasts (mean over probes per seed, then across seeds; t95 over seeds)
evicted    merge   -reset    f_own  +0.1881 [+0.1658,+0.2104] SD 0.0140 n=4
evicted    merge   -reset    g      +0.0177 [-0.0009,+0.0364] SD 0.0117 n=4
evicted    reset   -strength f_own  -0.0214 [-0.0281,-0.0147] SD 0.0042 n=4
evicted    reset   -strength g      +0.0228 [+0.0185,+0.0271] SD 0.0027 n=4
evicted    merge   -strength f_own  +0.1667 [+0.1415,+0.1919] SD 0.0158 n=4
evicted    merge   -strength g      +0.0405 [+0.0244,+0.0567] SD 0.0102 n=4
evicted    strength-lru      f_own  -0.3450 [-0.3484,-0.3415] SD 0.0022 n=4
evicted    strength-lru      g      +0.0919 [+0.0853,+0.0985] SD 0.0042 n=4
resident   merge   -reset    f_own  -0.0296 [-0.0347,-0.0246] SD 0.0032 n=4
resident   merge   -reset    g      +0.0080 [+0.0063,+0.0097] SD 0.0011 n=4
resident   reset   -strength f_own  +0.0088 [+0.0069,+0.0108] SD 0.0012 n=4
resident   reset   -strength g      -0.0040 [-0.0045,-0.0035] SD 0.0003 n=4
resident   merge   -strength f_own  -0.0208 [-0.0252,-0.0164] SD 0.0028 n=4
resident   merge   -strength g      +0.0039 [+0.0024,+0.0055] SD 0.0010 n=4
resident   strength-lru      f_own  +0.1035 [+0.1004,+0.1066] SD 0.0019 n=4
resident   strength-lru      g      -0.0219 [-0.0253,-0.0186] SD 0.0021 n=4
merge-host merge   -reset    f_own  -0.1887 [-0.2052,-0.1721] SD 0.0104 n=4
merge-host merge   -reset    g      +0.0562 [+0.0533,+0.0591] SD 0.0018 n=4
merge-host merge   -strength f_own  -0.1830 [-0.1955,-0.1705] SD 0.0079 n=4
merge-host merge   -strength g      +0.0548 [+0.0531,+0.0564] SD 0.0010 n=4
