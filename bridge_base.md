# stage=base seeds=[0, 1, 2, 3] arms=['strength', 'reset', 'merge', 'lru']

## 0. Regression anchors (compare with the printed [final] block of the same run)
| arm | seed | n probes | mean cos(u0,z) | mean cos(u,z) sampled | CONTENT s0 | dF_b | dC_b | evicted frac |
|---|---|---|---|---|---|---|---|---|
| strength | 0 | 397 | 0.8673 | 0.8190 | 0.0700 | +0.0807 | +0.0170 | 0.196 |
| strength | 1 | 397 | 0.8714 | 0.8239 | 0.0731 | +0.0884 | +0.0162 | 0.196 |
| strength | 2 | 397 | 0.8711 | 0.8250 | 0.0729 | +0.0876 | +0.0156 | 0.196 |
| strength | 3 | 397 | 0.8704 | 0.8238 | 0.0733 | +0.0960 | +0.0145 | 0.196 |
| reset | 0 | 397 | 0.8674 | 0.8190 | 0.0698 | +0.0967 | +0.0195 | 0.196 |
| reset | 1 | 397 | 0.8716 | 0.8239 | 0.0731 | +0.1068 | +0.0188 | 0.196 |
| reset | 2 | 397 | 0.8713 | 0.8249 | 0.0727 | +0.1056 | +0.0190 | 0.196 |
| reset | 3 | 397 | 0.8706 | 0.8240 | 0.0731 | +0.1107 | +0.0169 | 0.196 |
| merge | 0 | 397 | 0.8671 | 0.8183 | 0.0693 | +0.0845 | +0.0133 | 0.196 |
| merge | 1 | 397 | 0.8711 | 0.8222 | 0.0725 | +0.0949 | +0.0120 | 0.196 |
| merge | 2 | 397 | 0.8714 | 0.8242 | 0.0729 | +0.1041 | +0.0127 | 0.196 |
| merge | 3 | 397 | 0.8704 | 0.8233 | 0.0727 | +0.0936 | +0.0084 | 0.196 |
| lru | 0 | 397 | 0.8644 | 0.8164 | 0.0674 | -0.0147 | -0.0074 | 0.204 |
| lru | 1 | 397 | 0.8684 | 0.8203 | 0.0706 | -0.0049 | -0.0048 | 0.204 |
| lru | 2 | 397 | 0.8674 | 0.8207 | 0.0694 | -0.0065 | -0.0083 | 0.204 |
| lru | 3 | 397 | 0.8674 | 0.8201 | 0.0704 | -0.0011 | -0.0086 | 0.204 |

## 1. Taxonomy composition (pooled over seeds; floor = null 95th pct of cue-residual cosine)

**evicted**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| strength | 312 | 0.147 | 0.837 | 0.006 | 0.006 | 0.003 | 0.818 | +0.456 | 0.983 |
| reset | 312 | 0.138 | 0.859 | 0.003 | 0.000 | 0.000 | 0.815 | +0.491 | 0.984 |
| merge | 312 | 0.256 | 0.728 | 0.013 | 0.003 | 0.000 | 0.838 | +0.524 | 0.976 |
| lru | 324 | 0.117 | 0.843 | 0.012 | 0.015 | 0.012 | 0.805 | +0.373 | 0.980 |

**resident**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| strength | 1276 | 0.541 | 0.410 | 0.000 | 0.049 | 0.000 | 0.883 | +0.220 | 0.971 |
| reset | 1276 | 0.547 | 0.425 | 0.000 | 0.028 | 0.000 | 0.884 | +0.213 | 0.973 |
| merge | 1276 | 0.521 | 0.453 | 0.000 | 0.026 | 0.000 | 0.878 | +0.225 | 0.973 |
| lru | 1264 | 0.537 | 0.416 | 0.000 | 0.047 | 0.000 | 0.883 | +0.256 | 0.972 |

**merge-host**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| merge | 154 | 0.370 | 0.623 | 0.000 | 0.006 | 0.000 | 0.844 | +0.303 | 0.974 |

floors: {'strength_s0': 0.239, 'strength_s1': 0.253, 'strength_s2': 0.25, 'strength_s3': 0.235, 'reset_s0': 0.235, 'reset_s1': 0.25, 'reset_s2': 0.248, 'reset_s3': 0.233, 'merge_s0': 0.243, 'merge_s1': 0.26, 'merge_s2': 0.259, 'merge_s3': 0.246, 'lru_s0': 0.242, 'lru_s1': 0.261, 'lru_s2': 0.252, 'lru_s3': 0.24}

## 2. Paired contrasts (per-seed: home-book cluster bootstrap; across seeds: mean, SD(ddof=1), t95 CI)
| contrast | across-seed (t95 over seeds) | per-seed means | seeds with CI>0 / CI<0 | book-CI of seed-mean |
|---|---|---|---|---|
| E1  gist (raw cos to r), EVICTED: merge - reset   [PRIMARY, registered: > 0] | +0.0203 [+0.0123,+0.0282] SD 0.0050 n=4 PASS | +0.0249, +0.0133, +0.0205, +0.0224 | 4 / 0 | +0.0203 [+0.0114,+0.0299] |
| E1b gist (cue-residual), EVICTED: merge - reset   [robustness] | +0.0332 [+0.0046,+0.0618] SD 0.0180 n=4 FAIL | +0.0503, +0.0079, +0.0361, +0.0386 | 0 / 0 | +0.0332 [-0.0075,+0.0760] |
| E1c P(gist class), EVICTED: merge - reset         [robustness] | +0.0096 [-0.0099,+0.0291] SD 0.0123 n=4 FAIL | +0.0128, +0.0000, +0.0256, +0.0000 | 0 / 0 | +0.0096 [-0.0038,+0.0261] |
| E2  own cos, EVICTED: merge - reset | +0.0232 [+0.0215,+0.0249] SD 0.0011 n=4  | +0.0230, +0.0227, +0.0225, +0.0248 | 4 / 0 | +0.0232 [+0.0183,+0.0286] |
| E3  own cos, MERGE-HOST (cost of merging): merge - reset | -0.0002 [-0.0006,+0.0002] SD 0.0003 n=4 FAIL | -0.0003, -0.0005, +0.0001, -0.0002 | 0 / 0 | -0.0391 [-0.0448,-0.0337] |
| E4  own cos, ALL resident: merge - reset | -0.0060 [-0.0066,-0.0053] SD 0.0004 n=4  | -0.0060, -0.0061, -0.0053, -0.0063 | 0 / 4 | -0.0060 [-0.0073,-0.0047] |
| G1  ghost: gist (raw) EVICTED: reset - strength | +0.0040 [+0.0031,+0.0049] SD 0.0006 n=4  | +0.0038, +0.0040, +0.0047, +0.0034 | 4 / 0 | +0.0040 [+0.0022,+0.0060] |
| G2  ghost: own cos EVICTED: reset - strength | -0.0033 [-0.0037,-0.0030] SD 0.0002 n=4  | -0.0030, -0.0035, -0.0033, -0.0035 | 0 / 4 | -0.0033 [-0.0042,-0.0024] |
| G3  ghost: own cos NEW items (resident): reset - strength | +0.0010 [+0.0008,+0.0013] SD 0.0002 n=4  | +0.0009, +0.0012, +0.0009, +0.0012 | 3 / 0 | +0.0010 [+0.0004,+0.0016] |
| P1  as originally registered: gist (raw) EVICTED: merge - strength (confounded by ghost) | +0.0243 [+0.0165,+0.0320] SD 0.0049 n=4 PASS | +0.0288, +0.0174, +0.0252, +0.0258 | 4 / 0 | +0.0243 [+0.0151,+0.0340] |
| L1  CONTENT s0, ALL: strength - lru | +0.0029 [+0.0022,+0.0035] SD 0.0004 n=4 PASS | +0.0025, +0.0025, +0.0034, +0.0029 | 1 / 0 | +0.0029 [+0.0002,+0.0058] |
| L2  own cos, ALL: strength - lru | +0.0032 [+0.0025,+0.0038] SD 0.0004 n=4  | +0.0029, +0.0030, +0.0038, +0.0030 | 3 / 0 | +0.0032 [+0.0005,+0.0061] |

Decision rule: a '>0'/'<0' contrast PASSES iff BOTH (i) the across-seed t95 CI (df = n-1) and (ii) the home-book cluster-bootstrap CI of the seed-averaged per-probe difference exclude 0 in the stated direction. All seeds read the same probes (CRN), so (i) alone is conditional on the 30 fixed eval books and is anti-conservative for generalising to other books; (ii) alone ignores training-seed variance.

## 3. Audit contrasts from the LOGS (dF_b = fidelity audit, dC_b = content audit); across-seed t95, no probe-level CI
| arm | dF_b per seed | mean | dC_b mean |
|---|---|---|---|
| strength | +0.0807, +0.0884, +0.0876, +0.0960 | +0.0882 | +0.0158 |
| reset | +0.0967, +0.1068, +0.1056, +0.1107 | +0.1050 | +0.0186 |
| merge | +0.0845, +0.0949, +0.1041, +0.0936 | +0.0943 | +0.0116 |
| lru | -0.0147, -0.0049, -0.0065, -0.0011 | -0.0068 | -0.0073 |

| contrast | dF_b | dC_b |
|---|---|---|
| strength - lru | +0.0950 [+0.0923,+0.0976] SD 0.0017 n=4 | +0.0231 [+0.0207,+0.0255] SD 0.0015 n=4 |
| reset - strength | +0.0168 [+0.0140,+0.0195] SD 0.0017 n=4 | +0.0027 [+0.0020,+0.0035] SD 0.0005 n=4 |
| merge - reset | -0.0107 [-0.0211,-0.0002] SD 0.0066 n=4 | -0.0069 [-0.0086,-0.0053] SD 0.0011 n=4 |
| merge - strength | +0.0061 [-0.0064,+0.0186] SD 0.0079 n=4 | -0.0042 [-0.0064,-0.0021] SD 0.0014 n=4 |
