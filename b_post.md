# b_diag stage=post arm=strength key=cos_mem  (std of cos by importance quintile, mean over 4 seeds)
| subset | q1 | q2 | q3 | q4 | q5 | q4-q3 (per seed) | mean n per bin |
|---|---|---|---|---|---|---|---|
| all | 0.085 | 0.087 | 0.062 | 0.091 | 0.043 | +0.015, +0.034, +0.034, +0.034 | 80/79/79/79/80 |
| resident | 0.060 | 0.068 | 0.055 | 0.091 | 0.043 | +0.020, +0.042, +0.041, +0.040 | 23/59/78/79/80 |
| evicted | 0.073 | 0.080 | nan | nan | nan | +nan, +nan, +nan, +nan | 57/20/1/0/0 |

Reading: bump present in 'all' AND 'resident' -> not an eviction artefact (multiplicative-w hypothesis stays open). Bump only in 'all' -> consistent with eviction-threshold bimodality. Evicted bins are small: treat as descriptive.
# b_diag stage=post arm=strength key=cos0_mem  (std of cos by importance quintile, mean over 4 seeds)
| subset | q1 | q2 | q3 | q4 | q5 | q4-q3 (per seed) | mean n per bin |
|---|---|---|---|---|---|---|---|
| all | 0.088 | 0.079 | 0.048 | 0.083 | 0.032 | +0.026, +0.030, +0.039, +0.042 | 80/79/79/79/80 |
| resident | 0.048 | 0.052 | 0.040 | 0.083 | 0.032 | +0.035, +0.040, +0.049, +0.050 | 23/59/78/79/80 |
| evicted | 0.077 | 0.078 | nan | nan | nan | +nan, +nan, +nan, +nan | 57/20/1/0/0 |

Reading: bump present in 'all' AND 'resident' -> not an eviction artefact (multiplicative-w hypothesis stays open). Bump only in 'all' -> consistent with eviction-threshold bimodality. Evicted bins are small: treat as descriptive.
