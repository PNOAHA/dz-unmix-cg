# R2 rerun summary

Evaluation R2: bootstrap_ci.r2_vw / weights_r2 (variance-weighted multioutput R2).

Delta = metric(KL_EM) - metric(other) for every accuracy metric; negative MAE and positive Top1/Top1_dom/R2 favor KL_EM. Runtime is measured wall time, not a sample statistic, and is not bootstrapped.

Seed summaries use sample SD (ddof=1); historical fold summaries use ddof=0.

## main

Mode: full. Wall time: 21.503 s. Details: [main.json](main.json).

Gaussian library smoothing: analytic.

| Method | MAE | Top1 | Top1 dom | n dom / N | R2 | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| KL_EM | 0.020156 | 0.971000 | 0.989714 | 875/1000 | 0.991394 | 0.065 |
| TRUNC05 | 0.020472 | 0.971000 | 0.989714 | 875/1000 | 0.991202 | 0.064 |
| UNSUP_NMF | 0.021826 | 0.966000 | 0.987429 | 875/1000 | 0.989933 | 0.351 |
| SIMPLEX_LS | 0.044435 | 0.957000 | 0.982857 | 875/1000 | 0.962597 | 0.006 |
| DMIX_R2KDE | 0.028102 | 0.945000 | 0.977143 | 875/1000 | 0.982905 | 12.862 |
| DMIX_DMAX | 0.031956 | 0.959000 | 0.982857 | 875/1000 | 0.980530 | 6.153 |

R1 headline comparison uses fold mean ± population SD:

| Method | Reproduced Top1 dom | Archived R1 Top1 dom |
|---|---:|---:|
| MAP_alpha_0.5 | 0.989712 ± 0.004295 | 0.989712 ± 0.004295 |
| unsupervised_NMF | 0.987413 ± 0.006718 | 0.949508 ± 0.018166 |

Quick values are smoke results; archived R1 values use 1000 samples.

## table2

Mode: full. Wall time: 17.758 s. Details: [table2.json](table2.json).

| alpha data | bw | Method | Top1 dom mean ± SD | MAE mean ± SD | R2 mean ± SD |
|---:|---:|---|---:|---:|---:|
| 0.3 | 8 | KL_EM | 0.983553 ± 0.004445 | 0.016494 ± 0.000548 | 0.994808 ± 0.000352 |
| 0.3 | 8 | SIMPLEX_LS | 0.978840 ± 0.003779 | 0.037465 ± 0.000560 | 0.981146 ± 0.000764 |
| 0.3 | 10 | KL_EM | 0.983553 ± 0.004445 | 0.016499 ± 0.000544 | 0.994807 ± 0.000350 |
| 0.3 | 10 | SIMPLEX_LS | 0.978618 ± 0.003161 | 0.042446 ± 0.000792 | 0.975407 ± 0.001090 |
| 0.3 | 12 | KL_EM | 0.983769 ± 0.004677 | 0.016513 ± 0.000540 | 0.994803 ± 0.000348 |
| 0.3 | 12 | SIMPLEX_LS | 0.976066 ± 0.003516 | 0.048411 ± 0.001054 | 0.967247 ± 0.001526 |
| 0.3 | 15 | KL_EM | 0.983343 ± 0.005311 | 0.016574 ± 0.000531 | 0.994781 ± 0.000344 |
| 0.3 | 15 | SIMPLEX_LS | 0.968164 ± 0.005187 | 0.058644 ± 0.001440 | 0.950218 ± 0.002387 |
| 0.3 | 20 | KL_EM | 0.983345 ± 0.005415 | 0.017055 ± 0.000495 | 0.994612 ± 0.000332 |
| 0.3 | 20 | SIMPLEX_LS | 0.953421 ± 0.007606 | 0.077199 ± 0.002035 | 0.910281 ± 0.004262 |
| 0.5 | 8 | KL_EM | 0.989750 ± 0.002337 | 0.019389 ± 0.000539 | 0.991874 ± 0.000351 |
| 0.5 | 8 | SIMPLEX_LS | 0.985429 ± 0.002422 | 0.035278 ± 0.000122 | 0.977707 ± 0.000633 |
| 0.5 | 10 | KL_EM | 0.989750 ± 0.002337 | 0.019392 ± 0.000541 | 0.991870 ± 0.000350 |
| 0.5 | 10 | SIMPLEX_LS | 0.983170 ± 0.004296 | 0.039643 ± 0.000288 | 0.971562 ± 0.000970 |
| 0.5 | 12 | KL_EM | 0.989750 ± 0.002337 | 0.019400 ± 0.000544 | 0.991861 ± 0.000349 |
| 0.5 | 12 | SIMPLEX_LS | 0.979743 ± 0.005053 | 0.044960 ± 0.000505 | 0.962691 ± 0.001485 |
| 0.5 | 15 | KL_EM | 0.989749 ± 0.002726 | 0.019439 ± 0.000552 | 0.991829 ± 0.000348 |
| 0.5 | 15 | SIMPLEX_LS | 0.971737 ± 0.004279 | 0.054249 ± 0.000838 | 0.943949 ± 0.002595 |
| 0.5 | 20 | KL_EM | 0.989747 ± 0.002067 | 0.019764 ± 0.000596 | 0.991608 ± 0.000347 |
| 0.5 | 20 | SIMPLEX_LS | 0.949803 ± 0.005274 | 0.071485 ± 0.001381 | 0.899476 ± 0.005205 |
| 1.0 | 8 | KL_EM | 0.991176 ± 0.003117 | 0.022912 ± 0.000753 | 0.983444 ± 0.001344 |
| 1.0 | 8 | SIMPLEX_LS | 0.986347 ± 0.004338 | 0.033545 ± 0.000649 | 0.967443 ± 0.001808 |
| 1.0 | 10 | KL_EM | 0.991176 ± 0.003117 | 0.022915 ± 0.000758 | 0.983446 ± 0.001345 |
| 1.0 | 10 | SIMPLEX_LS | 0.982355 ± 0.004272 | 0.037075 ± 0.000721 | 0.960102 ± 0.001965 |
| 1.0 | 12 | KL_EM | 0.991440 ± 0.002840 | 0.022923 ± 0.000765 | 0.983444 ± 0.001348 |
| 1.0 | 12 | SIMPLEX_LS | 0.976486 ± 0.007035 | 0.041659 ± 0.000761 | 0.949230 ± 0.002195 |
| 1.0 | 15 | KL_EM | 0.991440 ± 0.002840 | 0.022958 ± 0.000784 | 0.983414 ± 0.001354 |
| 1.0 | 15 | SIMPLEX_LS | 0.964262 ± 0.008904 | 0.050100 ± 0.000759 | 0.925789 ± 0.002666 |
| 1.0 | 20 | KL_EM | 0.990363 ± 0.003423 | 0.023232 ± 0.000837 | 0.983113 ± 0.001379 |
| 1.0 | 20 | SIMPLEX_LS | 0.934754 ± 0.011240 | 0.066231 ± 0.000699 | 0.869103 ± 0.003774 |

## decoupled

Mode: full. Wall time: 1.539 s. Details: [decoupled.json](decoupled.json).

Paired seed differences and t-statistics, and zero-weight fractions, are in the JSON.

## difficulty

Mode: full. Wall time: 9.329 s. Details: [difficulty.json](difficulty.json).

| Method | MAE | Top1 | Top1 dom | n dom / N | R2 | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| KL_EM | 0.055522 | 0.820000 | 0.961847 | 498/900 | 0.869885 | 0.170 |
| TRUNC05 | 0.072569 | 0.787778 | 0.925703 | 498/900 | 0.717943 | 0.148 |
| SIMPLEX_LS | 0.059215 | 0.815556 | 0.957831 | 498/900 | 0.855953 | 0.014 |
| DMIX_R2KDE | 0.059084 | 0.815556 | 0.953815 | 498/900 | 0.855700 | 17.659 |
| DMIX_DMAX | 0.071447 | 0.806667 | 0.947791 | 498/900 | 0.797201 | 7.473 |
| UNSUP_NMF | 0.058121 | 0.824444 | 0.963855 | 498/900 | 0.860073 | 0.235 |

## matched

Mode: full. Wall time: 35.752 s. Details: [matched.json](matched.json).

Matched: sigma_eff² = sigma² + bw². Matched noise adds (0.05 × mean_age)² as a Gaussian approximation to the generator's multiplicative age noise (clipping and the noise² × sigma² term omitted).

Fresh DMIX and held-out NMF fits are shared across variants on identical samples. Paired bootstrap differences use KL_EM − other; full B=10000, quick B=100.

| Smoothing | Method | MAE | Top1 dom | R2 |
|---|---|---:|---:|---:|
| analytic | KL_EM | 0.020156 | 0.989714 | 0.991394 |
| analytic | TRUNC05 | 0.020472 | 0.989714 | 0.991202 |
| analytic | UNSUP_NMF | 0.021826 | 0.987429 | 0.989933 |
| analytic | SIMPLEX_LS | 0.044435 | 0.982857 | 0.962597 |
| analytic | DMIX_R2KDE | 0.028102 | 0.977143 | 0.982905 |
| analytic | DMIX_DMAX | 0.031956 | 0.982857 | 0.980530 |
| matched | KL_EM | 0.020163 | 0.988571 | 0.991394 |
| matched | TRUNC05 | 0.020490 | 0.989714 | 0.991189 |
| matched | UNSUP_NMF | 0.021826 | 0.987429 | 0.989933 |
| matched | SIMPLEX_LS | 0.027114 | 0.989714 | 0.986552 |
| matched | DMIX_R2KDE | 0.028102 | 0.977143 | 0.982905 |
| matched | DMIX_DMAX | 0.031956 | 0.982857 | 0.980530 |
| matched_noise | KL_EM | 0.020176 | 0.989714 | 0.991383 |
| matched_noise | TRUNC05 | 0.020517 | 0.989714 | 0.991172 |
| matched_noise | UNSUP_NMF | 0.021826 | 0.987429 | 0.989933 |
| matched_noise | SIMPLEX_LS | 0.022175 | 0.988571 | 0.989861 |
| matched_noise | DMIX_R2KDE | 0.028102 | 0.977143 | 0.982905 |
| matched_noise | DMIX_DMAX | 0.031956 | 0.982857 | 0.980530 |

| Metric | Analytic rank order | Matched rank order | Matched noise rank order | ranking_changed |
|---|---|---|---|---|
| MAE | KL_EM > TRUNC05 > UNSUP_NMF > DMIX_R2KDE > DMIX_DMAX > SIMPLEX_LS | KL_EM > TRUNC05 > UNSUP_NMF > SIMPLEX_LS > DMIX_R2KDE > DMIX_DMAX | KL_EM > TRUNC05 > UNSUP_NMF > SIMPLEX_LS > DMIX_R2KDE > DMIX_DMAX | True |
| Top1 | KL_EM = TRUNC05 > UNSUP_NMF > DMIX_DMAX > SIMPLEX_LS > DMIX_R2KDE | TRUNC05 > KL_EM > SIMPLEX_LS > UNSUP_NMF > DMIX_DMAX > DMIX_R2KDE | KL_EM = TRUNC05 > SIMPLEX_LS > UNSUP_NMF > DMIX_DMAX > DMIX_R2KDE | True |
| Top1_dom | KL_EM = TRUNC05 > UNSUP_NMF > DMIX_DMAX = SIMPLEX_LS > DMIX_R2KDE | SIMPLEX_LS = TRUNC05 > KL_EM > UNSUP_NMF > DMIX_DMAX > DMIX_R2KDE | KL_EM = TRUNC05 > SIMPLEX_LS > UNSUP_NMF > DMIX_DMAX > DMIX_R2KDE | True |
| R2 | KL_EM > TRUNC05 > UNSUP_NMF > DMIX_R2KDE > DMIX_DMAX > SIMPLEX_LS | KL_EM > TRUNC05 > UNSUP_NMF > SIMPLEX_LS > DMIX_R2KDE > DMIX_DMAX | KL_EM > TRUNC05 > UNSUP_NMF > SIMPLEX_LS > DMIX_R2KDE > DMIX_DMAX | True |

Bandwidth sweep (alpha_data=0.5; mean ± sample SD over seeds):

| bw | Smoothing | Method | MAE mean ± SD | Top1 dom mean ± SD |
|---:|---|---|---:|---:|
| 8 | analytic | KL_EM | 0.019389 ± 0.000539 | 0.989750 ± 0.002337 |
| 8 | analytic | SIMPLEX_LS | 0.035278 ± 0.000122 | 0.985429 ± 0.002422 |
| 8 | matched | KL_EM | 0.019383 ± 0.000539 | 0.989526 ± 0.002500 |
| 8 | matched | SIMPLEX_LS | 0.027457 ± 0.000385 | 0.987479 ± 0.002656 |
| 10 | analytic | KL_EM | 0.019392 ± 0.000541 | 0.989750 ± 0.002337 |
| 10 | analytic | SIMPLEX_LS | 0.039643 ± 0.000288 | 0.983170 ± 0.004296 |
| 10 | matched | KL_EM | 0.019383 ± 0.000541 | 0.989526 ± 0.002500 |
| 10 | matched | SIMPLEX_LS | 0.027002 ± 0.000404 | 0.988158 ± 0.002242 |
| 12 | analytic | KL_EM | 0.019400 ± 0.000544 | 0.989750 ± 0.002337 |
| 12 | analytic | SIMPLEX_LS | 0.044960 ± 0.000505 | 0.979743 ± 0.005053 |
| 12 | matched | KL_EM | 0.019384 ± 0.000543 | 0.988846 ± 0.003059 |
| 12 | matched | SIMPLEX_LS | 0.026614 ± 0.000433 | 0.987935 ± 0.002953 |
| 15 | analytic | KL_EM | 0.019439 ± 0.000552 | 0.989749 ± 0.002726 |
| 15 | analytic | SIMPLEX_LS | 0.054249 ± 0.000838 | 0.971737 ± 0.004279 |
| 15 | matched | KL_EM | 0.019390 ± 0.000546 | 0.988846 ± 0.003059 |
| 15 | matched | SIMPLEX_LS | 0.026182 ± 0.000483 | 0.987930 ± 0.002875 |
| 20 | analytic | KL_EM | 0.019764 ± 0.000596 | 0.989747 ± 0.002067 |
| 20 | analytic | SIMPLEX_LS | 0.071485 ± 0.001381 | 0.949803 ± 0.005274 |
| 20 | matched | KL_EM | 0.019408 ± 0.000551 | 0.988846 ± 0.003059 |
| 20 | matched | SIMPLEX_LS | 0.025806 ± 0.000569 | 0.987712 ± 0.003704 |
