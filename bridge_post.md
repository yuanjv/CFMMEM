# stage=post seeds=[0, 1, 2, 3] arms=['strength', 'reset', 'merge', 'lru']

## 0. Regression anchors (compare with the printed [final] block of the same run)
| arm | seed | n probes | mean cos(u0,z) | mean cos(u,z) sampled | CONTENT s0 | dF_b | dC_b | evicted frac |
|---|---|---|---|---|---|---|---|---|
| strength | 0 | 397 | 0.9150 | 0.8957 | 0.1227 | +0.1159 | +0.0361 | 0.196 |
| strength | 1 | 397 | 0.9168 | 0.8993 | 0.1248 | +0.1200 | +0.0379 | 0.196 |
| strength | 2 | 397 | 0.9155 | 0.8976 | 0.1245 | +0.1137 | +0.0333 | 0.196 |
| strength | 3 | 397 | 0.9145 | 0.8962 | 0.1226 | +0.1260 | +0.0335 | 0.196 |
| reset | 0 | 397 | 0.9185 | 0.8986 | 0.1250 | +0.1466 | +0.0419 | 0.196 |
| reset | 1 | 397 | 0.9208 | 0.9029 | 0.1276 | +0.1482 | +0.0436 | 0.196 |
| reset | 2 | 397 | 0.9184 | 0.9004 | 0.1259 | +0.1423 | +0.0398 | 0.196 |
| reset | 3 | 397 | 0.9182 | 0.8995 | 0.1253 | +0.1533 | +0.0389 | 0.196 |
| merge | 0 | 397 | 0.9171 | 0.8976 | 0.1238 | +0.1488 | +0.0301 | 0.196 |
| merge | 1 | 397 | 0.9193 | 0.9004 | 0.1264 | +0.1472 | +0.0311 | 0.196 |
| merge | 2 | 397 | 0.9184 | 0.8996 | 0.1265 | +0.1528 | +0.0292 | 0.196 |
| merge | 3 | 397 | 0.9158 | 0.8970 | 0.1227 | +0.1451 | +0.0223 | 0.196 |
| lru | 0 | 397 | 0.9077 | 0.8890 | 0.1169 | -0.0134 | -0.0107 | 0.204 |
| lru | 1 | 397 | 0.9101 | 0.8917 | 0.1194 | -0.0128 | -0.0060 | 0.204 |
| lru | 2 | 397 | 0.9073 | 0.8891 | 0.1175 | -0.0010 | -0.0106 | 0.204 |
| lru | 3 | 397 | 0.9080 | 0.8886 | 0.1170 | +0.0041 | -0.0121 | 0.204 |

## 1. Taxonomy composition (pooled over seeds; floor = null 95th pct of cue-residual cosine)

**evicted**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| strength | 312 | 0.135 | 0.619 | 0.208 | 0.029 | 0.010 | 0.816 | +0.533 | 0.954 |
| reset | 312 | 0.128 | 0.651 | 0.202 | 0.013 | 0.006 | 0.813 | +0.604 | 0.960 |
| merge | 312 | 0.234 | 0.240 | 0.397 | 0.125 | 0.003 | 0.852 | +0.587 | 0.927 |
| lru | 324 | 0.071 | 0.577 | 0.145 | 0.096 | 0.111 | 0.794 | +0.420 | 0.940 |

**resident**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| strength | 1276 | 0.882 | 0.043 | 0.001 | 0.074 | 0.000 | 0.940 | +0.215 | 0.924 |
| reset | 1276 | 0.906 | 0.037 | 0.000 | 0.057 | 0.000 | 0.945 | +0.209 | 0.927 |
| merge | 1276 | 0.840 | 0.060 | 0.006 | 0.094 | 0.000 | 0.934 | +0.222 | 0.927 |
| lru | 1264 | 0.877 | 0.055 | 0.000 | 0.067 | 0.000 | 0.937 | +0.253 | 0.926 |

**merge-host**

| arm | n | exact | echo | gist | degraded_own | confab | mean own | mean gist(perp) | mean cue |
|---|---|---|---|---|---|---|---|---|---|
| merge | 154 | 0.370 | 0.182 | 0.052 | 0.396 | 0.000 | 0.869 | +0.312 | 0.922 |

floors: {'strength_s0': 0.247, 'strength_s1': 0.249, 'strength_s2': 0.25, 'strength_s3': 0.244, 'reset_s0': 0.246, 'reset_s1': 0.25, 'reset_s2': 0.249, 'reset_s3': 0.246, 'merge_s0': 0.254, 'merge_s1': 0.259, 'merge_s2': 0.255, 'merge_s3': 0.255, 'lru_s0': 0.25, 'lru_s1': 0.256, 'lru_s2': 0.252, 'lru_s3': 0.248}

## 2. Paired contrasts (per-seed: home-book cluster bootstrap; across seeds: mean, SD(ddof=1), t95 CI)
| contrast | across-seed (t95 over seeds) | per-seed means | seeds with CI>0 / CI<0 | book-CI of seed-mean |
|---|---|---|---|---|
| E1  gist (raw cos to r), EVICTED: merge - reset   [PRIMARY, registered: > 0] | +0.0317 [+0.0162,+0.0472] SD 0.0098 n=4 PASS | +0.0446, +0.0216, +0.0278, +0.0328 | 4 / 0 | +0.0317 [+0.0134,+0.0525] |
| E1b gist (cue-residual), EVICTED: merge - reset   [robustness] | -0.0174 [-0.0419,+0.0071] SD 0.0154 n=4 FAIL | -0.0069, -0.0401, -0.0137, -0.0090 | 0 / 0 | -0.0174 [-0.0636,+0.0307] |
| E1c P(gist class), EVICTED: merge - reset         [robustness] | +0.1955 [+0.0750,+0.3160] SD 0.0758 n=4 PASS | +0.2436, +0.1026, +0.2692, +0.1667 | 3 / 0 | +0.1955 [+0.1085,+0.2816] |
| E2  own cos, EVICTED: merge - reset | +0.0385 [+0.0364,+0.0405] SD 0.0013 n=4  | +0.0386, +0.0370, +0.0382, +0.0401 | 4 / 0 | +0.0385 [+0.0289,+0.0486] |
| E3  own cos, MERGE-HOST (cost of merging): merge - reset | -0.0013 [-0.0029,+0.0003] SD 0.0010 n=4 FAIL | -0.0014, -0.0014, -0.0000, -0.0024 | 0 / 0 | -0.0770 [-0.0873,-0.0677] |
| E4  own cos, ALL resident: merge - reset | -0.0111 [-0.0133,-0.0088] SD 0.0014 n=4  | -0.0112, -0.0108, -0.0094, -0.0128 | 0 / 4 | -0.0111 [-0.0136,-0.0088] |
| G1  ghost: gist (raw) EVICTED: reset - strength | +0.0184 [+0.0157,+0.0211] SD 0.0017 n=4  | +0.0164, +0.0199, +0.0197, +0.0176 | 4 / 0 | +0.0184 [+0.0121,+0.0261] |
| G2  ghost: own cos EVICTED: reset - strength | -0.0026 [-0.0055,+0.0002] SD 0.0018 n=4  | -0.0021, -0.0007, -0.0050, -0.0027 | 0 / 1 | -0.0026 [-0.0052,+0.0001] |
| G3  ghost: own cos NEW items (resident): reset - strength | +0.0050 [+0.0046,+0.0054] SD 0.0002 n=4  | +0.0049, +0.0051, +0.0048, +0.0053 | 4 / 0 | +0.0050 [+0.0039,+0.0060] |
| P1  as originally registered: gist (raw) EVICTED: merge - strength (confounded by ghost) | +0.0501 [+0.0371,+0.0631] SD 0.0082 n=4 PASS | +0.0611, +0.0416, +0.0475, +0.0504 | 4 / 0 | +0.0501 [+0.0313,+0.0715] |
| L1  CONTENT s0, ALL: strength - lru | +0.0059 [+0.0048,+0.0071] SD 0.0007 n=4 PASS | +0.0057, +0.0054, +0.0070, +0.0056 | 1 / 0 | +0.0059 [+0.0001,+0.0121] |
| L2  own cos, ALL: strength - lru | +0.0072 [+0.0060,+0.0084] SD 0.0008 n=4  | +0.0073, +0.0067, +0.0082, +0.0065 | 4 / 0 | +0.0072 [+0.0018,+0.0128] |

Decision rule: a '>0'/'<0' contrast PASSES iff BOTH (i) the across-seed t95 CI (df = n-1) and (ii) the home-book cluster-bootstrap CI of the seed-averaged per-probe difference exclude 0 in the stated direction. All seeds read the same probes (CRN), so (i) alone is conditional on the 30 fixed eval books and is anti-conservative for generalising to other books; (ii) alone ignores training-seed variance.

## 3. Audit contrasts from the LOGS (dF_b = fidelity audit, dC_b = content audit); across-seed t95, no probe-level CI
| arm | dF_b per seed | mean | dC_b mean |
|---|---|---|---|
| strength | +0.1159, +0.1200, +0.1137, +0.1260 | +0.1189 | +0.0352 |
| reset | +0.1466, +0.1482, +0.1423, +0.1533 | +0.1476 | +0.0410 |
| merge | +0.1488, +0.1472, +0.1528, +0.1451 | +0.1485 | +0.0282 |
| lru | -0.0134, -0.0128, -0.0010, +0.0041 | -0.0058 | -0.0098 |

| contrast | dF_b | dC_b |
|---|---|---|
| strength - lru | +0.1247 [+0.1119,+0.1375] SD 0.0081 n=4 | +0.0450 [+0.0428,+0.0473] SD 0.0014 n=4 |
| reset - strength | +0.0287 [+0.0264,+0.0310] SD 0.0014 n=4 | +0.0058 [+0.0051,+0.0066] SD 0.0005 n=4 |
| merge - reset | +0.0009 [-0.0115,+0.0132] SD 0.0078 n=4 | -0.0129 [-0.0170,-0.0087] SD 0.0026 n=4 |
| merge - strength | +0.0296 [+0.0160,+0.0431] SD 0.0085 n=4 | -0.0070 [-0.0118,-0.0022] SD 0.0030 n=4 |
