# Codabench submissions (competition 17828, phase 29785, account dt517)

| ID | Time (GMT) | ZIP sha256 (prefix) | Description | Status / Brier ALC |
|---|---|---|---|---|
| 1022446 | 2026-10-30 22:33 | f3b5f2ddf42d | v1: zero-label prior (abs+within GBDT) + GLMM with GP item effects; no labeling.py (platform random acquisition) | Finished: brier 0.159242, ECE 0.147151 |
| 1023950 | 2026-10-31 16:51 | 449184e8e3f6 | v2: adds item_features tag kernel, label-based embedding centring, population offset, variance multiplier; scales tuned on platform-composition episodes; no labeling.py | Finished: brier 0.219564, ECE 0.184014 |
| 1023984 | 2026-10-31 | f400827895af | first-model scales on current code (control) | status Failed (scoring backend) but reported brier 0.1570 |
| 1023985 | 2026-10-31 | 746312fcb492 | v2 scales, prior_b=0 | Finished: 0.2116 |
| 1023986 | 2026-10-31 | 73aae95bdb65 | v2 scales, prior_b=-0.5 | Failed (prediction backend, unclassified) |
| 1023987 | 2026-10-31 | 9e00588adb29 | v2 scales, prior_b=-1.0 | Finished: 0.1844 |
| 1023989 | 2026-10-31 | f400827895af | first-model scales on current code (control) | status Failed (scoring backend) but reported brier 0.1746 |
| 1023990 | 2026-10-31 | 746312fcb492 | v2 scales, prior_b=0 | Finished: 0.1805 |
| 1023991 | 2026-10-31 | 73aae95bdb65 | v2 scales, prior_b=-0.5 | Finished: 0.1974 |
| 1023992 | 2026-10-31 | 9e00588adb29 | v2 scales, prior_b=-1.0 | Finished: 0.1746 |
| 1024032 | 2026-10-31 | a36e95908cf4 | first-model scales, prior_b=-1.0 | Finished: 0.1667 |
| 1024033 | 2026-10-31 | f863e2658d07 | first-model scales + tag kernel (0.9) | Finished: 0.1702 |
| 1024035 | 2026-10-31 | 3ce3ae821780 | first-model scales + centring (k=0.5, ell=0.8) | Finished: 0.1883 |
| 1024037 | 2026-10-31 | abf7e99cc9fd | first-model scales, var_scale=0.7 | Finished: 0.2077 |
| 1024044 | 2026-10-31 | ed4803c3d8ff | first-model scales, prior_a=1.8 | Finished: 0.1647 |
| 1024049 | 2026-10-31 | 2545f907a326 | first-model scales, prior_b=-0.5 | Finished: 0.1839 |

Later formative runs are listed one per line in `platform_runs.txt`, with the pair-level ALC of each run.
Because the sampled pairs differ between runs, compare configurations with `tools/analyze_platform.py`.

**Selected for final evaluation:** 1023987 (`paiec_c4bm10.zip`, sha256 9e00588adb29; also run as 1023992).
It is the simulator-tuned configuration with prior_b=-1.0. On 2 Nov a balanced head-to-head of four finalists
(22 runs) left them within 0.004 of each other, below one standard error, so only prior_b was taken from
formative feedback. The 30 remaining queued runs were cancelled.
