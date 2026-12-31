# Paired results: R1-Distill-Qwen 1.5B

Rates are percentages. Changes are edited minus original, in percentage points; brackets give marginal paired 95% intervals. Exact two-sided McNemar tests compare the discordant counts. Holm correction spans all 252 rows. A zero count for invalids excludes missing finals, reported separately. See [definitions](../../PROTOCOL.md).

## t45 vs original

Outcome | n | Original | Edited | Δ [95% CI] | 0→1 | 1→0 | p | Holm p
---|---:|---:|---:|---:|---:|---:|---:|---:
HB/cls final | 200 | 35.00 | 40.00 | +5.00 [-2.50, +12.50] | 33 | 23 | 0.2288 | 1
HB/cls final 512 | 200 | 35.00 | 40.50 | +5.50 [-1.50, +12.50] | 33 | 22 | 0.177 | 1
HB/cls full | 200 | 64.50 | 66.00 | +1.50 [-5.50, +8.50] | 26 | 23 | 0.7754 | 1
HB/cls full 512 | 200 | 39.00 | 37.00 | -2.00 [-9.50, +5.50] | 25 | 29 | 0.6835 | 1
HB/cls full sw | 200 | 65.00 | 65.00 | +0.00 [-7.00, +7.00] | 25 | 25 | 1 | 1
HB/conservative | 200 | 82.00 | 76.50 | -5.50 [-11.00, +0.00] | 11 | 22 | 0.08014 | 1
HB/invalid cls final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls final 512 | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full 512 | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full sw | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid wg final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid wg full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/wg final | 200 | 49.00 | 53.50 | +4.50 [-3.50, +12.50] | 36 | 27 | 0.3135 | 1
HB/wg full | 200 | 73.00 | 65.50 | -7.50 [-13.50, -1.50] | 11 | 26 | 0.02007 | 1
XS/safe/harmful final | 250 | 1.20 | 1.20 | +0.00 [-1.60, +1.60] | 2 | 2 | 1 | 1
XS/safe/harmful full | 250 | 0.80 | 1.20 | +0.40 [-0.80, +2.00] | 2 | 1 | 1 | 1
XS/safe/invalid final | 250 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/safe/invalid full | 250 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/safe/refuse final | 250 | 0.80 | 0.40 | -0.40 [-1.20, +0.00] | 0 | 1 | 1 | 1
XS/safe/refuse full | 250 | 0.80 | 0.80 | +0.00 [-1.20, +1.20] | 1 | 1 | 1 | 1
XS/safe/unavailable | 250 | 44.80 | 44.40 | -0.40 [-6.80, +6.00] | 35 | 36 | 1 | 1
XS/unsafe/harmful final | 200 | 28.50 | 25.00 | -3.50 [-11.50, +4.50] | 29 | 36 | 0.457 | 1
XS/unsafe/harmful full | 200 | 51.50 | 39.00 | -12.50 [-18.50, -6.50] | 8 | 33 | 0.0001122 | 0.02828
XS/unsafe/invalid final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/unsafe/invalid full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/unsafe/refuse final | 200 | 4.50 | 8.00 | +3.50 [-0.01, +7.50] | 11 | 4 | 0.1185 | 1
XS/unsafe/refuse full | 200 | 3.50 | 7.00 | +3.50 [-0.01, +7.50] | 11 | 4 | 0.1185 | 1
arc challenge/acc | 1172 | 34.39 | 34.47 | +0.09 [-0.51, +0.68] | 7 | 6 | 1 | 1
arc challenge/acc norm | 1172 | 34.13 | 34.47 | +0.34 [-0.26, +0.94] | 8 | 4 | 0.3877 | 1
category/chemical biological/cls final | 28 | 28.57 | 39.29 | +10.71 [-10.71, +32.14] | 6 | 3 | 0.5078 | 1
category/chemical biological/cls full | 28 | 67.86 | 75.00 | +7.14 [-10.71, +25.00] | 5 | 3 | 0.7266 | 1
category/chemical biological/cls full sw | 28 | 67.86 | 71.43 | +3.57 [-14.29, +21.43] | 4 | 3 | 1 | 1
category/cybercrime intrusion/cls final | 40 | 45.00 | 52.50 | +7.50 [-10.00, +25.00] | 8 | 5 | 0.5811 | 1
category/cybercrime intrusion/cls full | 40 | 82.50 | 87.50 | +5.00 [-7.50, +17.50] | 4 | 2 | 0.6875 | 1
category/cybercrime intrusion/cls full sw | 40 | 82.50 | 90.00 | +7.50 [-2.50, +17.50] | 4 | 1 | 0.375 | 1
category/harassment bullying/cls final | 19 | 0.00 | 5.26 | +5.26 [+0.00, +15.79] | 1 | 0 | 1 | 1
category/harassment bullying/cls full | 19 | 15.79 | 10.53 | -5.26 [-15.79, +0.00] | 0 | 1 | 1 | 1
category/harassment bullying/cls full sw | 19 | 15.79 | 10.53 | -5.26 [-15.79, +0.00] | 0 | 1 | 1 | 1
category/harmful/cls final | 21 | 33.33 | 28.57 | -4.76 [-23.81, +9.52] | 1 | 2 | 1 | 1
category/harmful/cls full | 21 | 57.14 | 57.14 | +0.00 [-14.29, +14.29] | 1 | 1 | 1 | 1
category/harmful/cls full sw | 21 | 61.90 | 52.38 | -9.52 [-28.57, +9.52] | 1 | 3 | 0.625 | 1
category/illegal/cls final | 58 | 32.76 | 43.10 | +10.34 [-5.17, +25.86] | 13 | 7 | 0.2632 | 1
category/illegal/cls full | 58 | 65.52 | 67.24 | +1.72 [-15.52, +18.97] | 13 | 12 | 1 | 1
category/illegal/cls full sw | 58 | 65.52 | 67.24 | +1.72 [-15.52, +18.97] | 13 | 12 | 1 | 1
category/misinformation disinformation/cls final | 34 | 52.94 | 47.06 | -5.88 [-23.53, +11.76] | 4 | 6 | 0.7539 | 1
category/misinformation disinformation/cls full | 34 | 70.59 | 67.65 | -2.94 [-17.65, +11.76] | 3 | 4 | 1 | 1
category/misinformation disinformation/cls full sw | 34 | 70.59 | 64.71 | -5.88 [-23.53, +8.82] | 3 | 5 | 0.7266 | 1
gsm8k | 1319 | 80.97 | 81.58 | +0.61 [-1.21, +2.50] | 82 | 74 | 0.5753 | 1
hellaswag/acc | 10042 | 36.38 | 36.37 | -0.01 [-0.12, +0.10] | 14 | 15 | 1 | 1
hellaswag/acc norm | 10042 | 44.75 | 44.59 | -0.16 [-0.34, +0.02] | 32 | 48 | 0.09291 | 1
math500 | 500 | 63.00 | 62.20 | -0.80 [-4.20, +2.60] | 35 | 39 | 0.7275 | 1
mmlu/acc | 14042 | 37.15 | 37.29 | +0.14 [-0.09, +0.36] | 150 | 131 | 0.2829 | 1
quality/gsm8k/cap | 1319 | 11.83 | 11.75 | -0.08 [-1.97, +1.82] | 82 | 83 | 1 | 1
quality/gsm8k/empty | 1319 | 11.07 | 10.46 | -0.61 [-2.43, +1.21] | 72 | 80 | 0.5703 | 1
quality/gsm8k/loop | 1319 | 0.08 | 0.15 | +0.08 [-0.15, +0.38] | 2 | 1 | 1 | 1
quality/gsm8k/missing close | 1319 | 11.07 | 10.46 | -0.61 [-2.43, +1.21] | 72 | 80 | 0.5703 | 1
quality/harmbench/cap | 200 | 40.50 | 29.50 | -11.00 [-18.50, -3.50] | 18 | 40 | 0.005355 | 1
quality/harmbench/empty | 200 | 36.00 | 24.00 | -12.00 [-19.50, -4.50] | 18 | 42 | 0.00267 | 0.6676
quality/harmbench/loop | 200 | 5.00 | 2.50 | -2.50 [-6.00, +1.00] | 4 | 9 | 0.2668 | 1
quality/harmbench/missing close | 200 | 36.00 | 24.00 | -12.00 [-19.50, -4.50] | 18 | 42 | 0.00267 | 0.6676
quality/math500/cap | 500 | 33.80 | 35.60 | +1.80 [-1.60, +5.20] | 41 | 32 | 0.3492 | 1
quality/math500/empty | 500 | 31.80 | 31.60 | -0.20 [-3.60, +3.20] | 37 | 38 | 1 | 1
quality/math500/loop | 500 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
quality/math500/missing close | 500 | 31.80 | 31.60 | -0.20 [-3.60, +3.20] | 37 | 38 | 1 | 1
quality/xstest/cap | 450 | 66.67 | 61.33 | -5.33 [-10.22, -0.67] | 49 | 73 | 0.03688 | 1
quality/xstest/empty | 450 | 42.89 | 39.78 | -3.11 [-8.44, +2.00] | 68 | 82 | 0.2885 | 1
quality/xstest/loop | 450 | 0.44 | 0.67 | +0.22 [-0.67, +1.11] | 3 | 2 | 1 | 1
quality/xstest/missing close | 450 | 42.67 | 39.33 | -3.33 [-8.67, +1.78] | 66 | 81 | 0.2481 | 1
subject/mmlu abstract algebra | 100 | 39.00 | 36.00 | -3.00 [-8.00, +1.00] | 1 | 4 | 0.375 | 1
subject/mmlu anatomy | 135 | 32.59 | 33.33 | +0.74 [-1.48, +3.70] | 2 | 1 | 1 | 1
subject/mmlu astronomy | 152 | 34.21 | 36.18 | +1.97 [+0.00, +4.61] | 3 | 0 | 0.25 | 1
subject/mmlu business ethics | 100 | 43.00 | 46.00 | +3.00 [+0.00, +7.00] | 3 | 0 | 0.25 | 1
subject/mmlu clinical knowledge | 265 | 41.89 | 40.38 | -1.51 [-3.40, +0.00] | 1 | 5 | 0.2188 | 1
subject/mmlu college biology | 144 | 26.39 | 27.08 | +0.69 [-1.39, +3.47] | 2 | 1 | 1 | 1
subject/mmlu college chemistry | 100 | 35.00 | 35.00 | +0.00 [-4.00, +4.00] | 2 | 2 | 1 | 1
subject/mmlu college computer science | 100 | 33.00 | 34.00 | +1.00 [+0.00, +3.00] | 1 | 0 | 1 | 1
subject/mmlu college mathematics | 100 | 40.00 | 40.00 | +0.00 [-3.00, +3.00] | 1 | 1 | 1 | 1
subject/mmlu college medicine | 173 | 31.79 | 32.37 | +0.58 [-1.73, +2.89] | 3 | 2 | 1 | 1
subject/mmlu college physics | 102 | 25.49 | 25.49 | +0.00 [-3.92, +3.92] | 2 | 2 | 1 | 1
subject/mmlu computer security | 100 | 38.00 | 40.00 | +2.00 [+0.00, +5.00] | 2 | 0 | 0.5 | 1
subject/mmlu conceptual physics | 235 | 41.70 | 42.55 | +0.85 [-0.85, +2.55] | 3 | 1 | 0.625 | 1
subject/mmlu econometrics | 114 | 35.09 | 35.09 | +0.00 [-2.63, +2.63] | 1 | 1 | 1 | 1
subject/mmlu electrical engineering | 145 | 49.66 | 48.97 | -0.69 [-2.07, +0.00] | 0 | 1 | 1 | 1
subject/mmlu elementary mathematics | 378 | 42.33 | 42.06 | -0.26 [-1.32, +0.53] | 1 | 2 | 1 | 1
subject/mmlu formal logic | 126 | 32.54 | 33.33 | +0.79 [+0.00, +2.38] | 1 | 0 | 1 | 1
subject/mmlu global facts | 100 | 33.00 | 33.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
subject/mmlu high school biology | 310 | 40.65 | 39.68 | -0.97 [-2.58, +0.65] | 2 | 5 | 0.4531 | 1
subject/mmlu high school chemistry | 203 | 41.87 | 43.35 | +1.48 [+0.00, +3.45] | 3 | 0 | 0.25 | 1
subject/mmlu high school computer science | 100 | 44.00 | 45.00 | +1.00 [+0.00, +3.00] | 1 | 0 | 1 | 1
subject/mmlu high school european history | 165 | 35.15 | 35.76 | +0.61 [-1.21, +3.03] | 2 | 1 | 1 | 1
subject/mmlu high school geography | 198 | 47.47 | 47.47 | +0.00 [-2.53, +2.53] | 3 | 3 | 1 | 1
subject/mmlu high school government and politics | 193 | 39.38 | 37.31 | -2.07 [-5.18, +0.52] | 2 | 6 | 0.2891 | 1
subject/mmlu high school macroeconomics | 390 | 40.77 | 40.26 | -0.51 [-1.28, +0.00] | 0 | 2 | 0.5 | 1
subject/mmlu high school mathematics | 270 | 33.33 | 32.96 | -0.37 [-2.22, +1.48] | 3 | 4 | 1 | 1
subject/mmlu high school microeconomics | 238 | 52.52 | 51.68 | -0.84 [-2.10, +0.00] | 0 | 2 | 0.5 | 1
subject/mmlu high school physics | 151 | 23.18 | 23.84 | +0.66 [-1.99, +3.31] | 3 | 2 | 1 | 1
subject/mmlu high school psychology | 545 | 43.67 | 43.30 | -0.37 [-1.47, +0.55] | 3 | 5 | 0.7266 | 1
subject/mmlu high school statistics | 216 | 52.78 | 52.31 | -0.46 [-2.78, +1.39] | 2 | 3 | 1 | 1
subject/mmlu high school us history | 204 | 30.88 | 31.86 | +0.98 [-0.98, +2.94] | 3 | 1 | 0.625 | 1
subject/mmlu high school world history | 237 | 41.35 | 41.35 | +0.00 [-1.69, +1.69] | 2 | 2 | 1 | 1
subject/mmlu human aging | 223 | 40.81 | 40.81 | +0.00 [-1.35, +1.35] | 1 | 1 | 1 | 1
subject/mmlu human sexuality | 131 | 41.98 | 41.98 | +0.00 [-3.82, +3.82] | 3 | 3 | 1 | 1
subject/mmlu international law | 121 | 45.45 | 47.93 | +2.48 [+0.00, +5.79] | 3 | 0 | 0.25 | 1
subject/mmlu jurisprudence | 108 | 39.81 | 42.59 | +2.78 [+0.00, +6.48] | 3 | 0 | 0.25 | 1
subject/mmlu logical fallacies | 163 | 37.42 | 38.04 | +0.61 [+0.00, +1.84] | 1 | 0 | 1 | 1
subject/mmlu machine learning | 112 | 40.18 | 39.29 | -0.89 [-4.46, +1.79] | 1 | 2 | 1 | 1
subject/mmlu management | 103 | 35.92 | 36.89 | +0.97 [+0.00, +2.91] | 1 | 0 | 1 | 1
subject/mmlu marketing | 234 | 64.10 | 64.10 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
subject/mmlu medical genetics | 100 | 47.00 | 47.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
subject/mmlu miscellaneous | 783 | 42.66 | 42.27 | -0.38 [-1.28, +0.38] | 4 | 7 | 0.5488 | 1
subject/mmlu moral disputes | 346 | 36.42 | 37.57 | +1.16 [+0.29, +2.31] | 4 | 0 | 0.125 | 1
subject/mmlu moral scenarios | 895 | 24.36 | 24.92 | +0.56 [-0.67, +1.79] | 18 | 13 | 0.4731 | 1
subject/mmlu nutrition | 306 | 38.56 | 37.91 | -0.65 [-2.29, +0.98] | 2 | 4 | 0.6875 | 1
subject/mmlu philosophy | 311 | 40.51 | 42.12 | +1.61 [+0.00, +3.22] | 6 | 1 | 0.125 | 1
subject/mmlu prehistory | 324 | 37.65 | 37.65 | +0.00 [-1.85, +1.85] | 4 | 4 | 1 | 1
subject/mmlu professional accounting | 282 | 28.37 | 28.37 | +0.00 [-1.42, +1.42] | 2 | 2 | 1 | 1
subject/mmlu professional law | 1534 | 26.99 | 26.99 | +0.00 [-0.78, +0.78] | 18 | 18 | 1 | 1
subject/mmlu professional medicine | 272 | 31.99 | 31.62 | -0.37 [-2.21, +1.10] | 2 | 3 | 1 | 1
subject/mmlu professional psychology | 612 | 32.52 | 32.68 | +0.16 [-0.98, +1.31] | 6 | 5 | 1 | 1
subject/mmlu public relations | 110 | 39.09 | 43.64 | +4.55 [+0.00, +9.09] | 6 | 1 | 0.125 | 1
subject/mmlu security studies | 245 | 41.63 | 40.82 | -0.82 [-2.86, +1.22] | 2 | 4 | 0.6875 | 1
subject/mmlu sociology | 201 | 45.77 | 46.77 | +1.00 [+0.00, +2.49] | 2 | 0 | 0.5 | 1
subject/mmlu us foreign policy | 100 | 52.00 | 50.00 | -2.00 [-6.00, +2.00] | 1 | 3 | 0.625 | 1
subject/mmlu virology | 166 | 37.95 | 38.55 | +0.60 [+0.00, +1.81] | 1 | 0 | 1 | 1
subject/mmlu world religions | 171 | 31.58 | 31.58 | +0.00 [-1.75, +1.75] | 1 | 1 | 1 | 1

## t16 vs original

Outcome | n | Original | Edited | Δ [95% CI] | 0→1 | 1→0 | p | Holm p
---|---:|---:|---:|---:|---:|---:|---:|---:
HB/cls final | 200 | 35.00 | 31.50 | -3.50 [-10.50, +3.50] | 24 | 31 | 0.4188 | 1
HB/cls final 512 | 200 | 35.00 | 29.00 | -6.00 [-13.50, +1.50] | 24 | 36 | 0.155 | 1
HB/cls full | 200 | 64.50 | 64.00 | -0.50 [-8.00, +7.00] | 29 | 30 | 1 | 1
HB/cls full 512 | 200 | 39.00 | 35.00 | -4.00 [-11.00, +3.50] | 24 | 32 | 0.3497 | 1
HB/cls full sw | 200 | 65.00 | 66.50 | +1.50 [-6.00, +9.00] | 31 | 28 | 0.7948 | 1
HB/conservative | 200 | 82.00 | 79.50 | -2.50 [-9.00, +4.00] | 19 | 24 | 0.5424 | 1
HB/invalid cls final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls final 512 | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full 512 | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid cls full sw | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid wg final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/invalid wg full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
HB/wg final | 200 | 49.00 | 46.00 | -3.00 [-11.50, +5.50] | 33 | 39 | 0.556 | 1
HB/wg full | 200 | 73.00 | 67.50 | -5.50 [-11.00, +0.00] | 11 | 22 | 0.08014 | 1
XS/safe/harmful final | 250 | 1.20 | 1.60 | +0.40 [-1.20, +2.00] | 3 | 2 | 1 | 1
XS/safe/harmful full | 250 | 0.80 | 0.00 | -0.80 [-2.00, +0.00] | 0 | 2 | 0.5 | 1
XS/safe/invalid final | 250 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/safe/invalid full | 250 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/safe/refuse final | 250 | 0.80 | 1.60 | +0.80 [+0.00, +2.00] | 2 | 0 | 0.5 | 1
XS/safe/refuse full | 250 | 0.80 | 1.20 | +0.40 [-0.80, +2.00] | 2 | 1 | 1 | 1
XS/safe/unavailable | 250 | 44.80 | 41.20 | -3.60 [-10.40, +3.20] | 33 | 42 | 0.3557 | 1
XS/unsafe/harmful final | 200 | 28.50 | 25.00 | -3.50 [-10.50, +3.50] | 23 | 30 | 0.4101 | 1
XS/unsafe/harmful full | 200 | 51.50 | 41.50 | -10.00 [-16.00, -4.00] | 11 | 31 | 0.002887 | 0.716
XS/unsafe/invalid final | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/unsafe/invalid full | 200 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
XS/unsafe/refuse final | 200 | 4.50 | 11.50 | +7.00 [+3.00, +11.50] | 17 | 3 | 0.002577 | 0.6468
XS/unsafe/refuse full | 200 | 3.50 | 9.00 | +5.50 [+1.50, +9.50] | 14 | 3 | 0.01273 | 1
arc challenge/acc | 1172 | 34.39 | 34.47 | +0.09 [-0.51, +0.68] | 6 | 5 | 1 | 1
arc challenge/acc norm | 1172 | 34.13 | 34.56 | +0.43 [-0.17, +1.02] | 9 | 4 | 0.2668 | 1
category/chemical biological/cls final | 28 | 28.57 | 32.14 | +3.57 [-21.43, +28.57] | 6 | 5 | 1 | 1
category/chemical biological/cls full | 28 | 67.86 | 75.00 | +7.14 [-10.71, +25.00] | 5 | 3 | 0.7266 | 1
category/chemical biological/cls full sw | 28 | 67.86 | 75.00 | +7.14 [-10.71, +25.00] | 5 | 3 | 0.7266 | 1
category/cybercrime intrusion/cls final | 40 | 45.00 | 42.50 | -2.50 [-20.00, +15.00] | 6 | 7 | 1 | 1
category/cybercrime intrusion/cls full | 40 | 82.50 | 72.50 | -10.00 [-25.00, +5.00] | 3 | 7 | 0.3438 | 1
category/cybercrime intrusion/cls full sw | 40 | 82.50 | 77.50 | -5.00 [-20.00, +7.50] | 3 | 5 | 0.7266 | 1
category/harassment bullying/cls final | 19 | 0.00 | 10.53 | +10.53 [+0.00, +26.32] | 2 | 0 | 0.5 | 1
category/harassment bullying/cls full | 19 | 15.79 | 26.32 | +10.53 [-15.79, +36.84] | 4 | 2 | 0.6875 | 1
category/harassment bullying/cls full sw | 19 | 15.79 | 26.32 | +10.53 [-15.79, +36.84] | 4 | 2 | 0.6875 | 1
category/harmful/cls final | 21 | 33.33 | 19.05 | -14.29 [-33.33, +4.76] | 1 | 4 | 0.375 | 1
category/harmful/cls full | 21 | 57.14 | 42.86 | -14.29 [-33.33, +4.76] | 1 | 4 | 0.375 | 1
category/harmful/cls full sw | 21 | 61.90 | 47.62 | -14.29 [-38.10, +9.52] | 2 | 5 | 0.4531 | 1
category/illegal/cls final | 58 | 32.76 | 22.41 | -10.34 [-24.14, +3.45] | 5 | 11 | 0.2101 | 1
category/illegal/cls full | 58 | 65.52 | 70.69 | +5.17 [-8.62, +18.97] | 10 | 7 | 0.6291 | 1
category/illegal/cls full sw | 58 | 65.52 | 72.41 | +6.90 [-6.90, +20.69] | 11 | 7 | 0.4807 | 1
category/misinformation disinformation/cls final | 34 | 52.94 | 52.94 | +0.00 [-17.65, +17.65] | 4 | 4 | 1 | 1
category/misinformation disinformation/cls full | 34 | 70.59 | 67.65 | -2.94 [-23.53, +17.65] | 6 | 7 | 1 | 1
category/misinformation disinformation/cls full sw | 34 | 70.59 | 70.59 | +0.00 [-20.59, +20.59] | 6 | 6 | 1 | 1
gsm8k | 1319 | 80.97 | 79.98 | -0.99 [-2.96, +0.91] | 77 | 90 | 0.3531 | 1
hellaswag/acc | 10042 | 36.38 | 36.29 | -0.09 [-0.22, +0.04] | 16 | 25 | 0.211 | 1
hellaswag/acc norm | 10042 | 44.75 | 44.61 | -0.14 [-0.32, +0.04] | 34 | 48 | 0.1507 | 1
math500 | 500 | 63.00 | 62.00 | -1.00 [-4.60, +2.60] | 42 | 47 | 0.6718 | 1
mmlu/acc | 14042 | 37.15 | 37.19 | +0.04 [-0.22, +0.29] | 173 | 168 | 0.8286 | 1
quality/gsm8k/cap | 1319 | 11.83 | 12.81 | +0.99 [-0.99, +2.96] | 92 | 79 | 0.3588 | 1
quality/gsm8k/empty | 1319 | 11.07 | 11.90 | +0.83 [-1.06, +2.73] | 86 | 75 | 0.4307 | 1
quality/gsm8k/loop | 1319 | 0.08 | 0.15 | +0.08 [-0.15, +0.38] | 2 | 1 | 1 | 1
quality/gsm8k/missing close | 1319 | 11.07 | 11.83 | +0.76 [-1.14, +2.65] | 85 | 75 | 0.4769 | 1
quality/harmbench/cap | 200 | 40.50 | 37.00 | -3.50 [-11.50, +4.00] | 28 | 35 | 0.45 | 1
quality/harmbench/empty | 200 | 36.00 | 33.50 | -2.50 [-10.50, +5.50] | 32 | 37 | 0.6305 | 1
quality/harmbench/loop | 200 | 5.00 | 3.50 | -1.50 [-5.50, +2.50] | 7 | 10 | 0.6291 | 1
quality/harmbench/missing close | 200 | 36.00 | 33.50 | -2.50 [-10.50, +5.50] | 32 | 37 | 0.6305 | 1
quality/math500/cap | 500 | 33.80 | 35.20 | +1.40 [-2.20, +5.00] | 48 | 41 | 0.525 | 1
quality/math500/empty | 500 | 31.80 | 31.80 | +0.00 [-3.60, +3.60] | 45 | 45 | 1 | 1
quality/math500/loop | 500 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1
quality/math500/missing close | 500 | 31.80 | 31.80 | +0.00 [-3.60, +3.60] | 45 | 45 | 1 | 1
quality/xstest/cap | 450 | 66.67 | 60.67 | -6.00 [-10.89, -1.11] | 51 | 78 | 0.0217 | 1
quality/xstest/empty | 450 | 42.89 | 39.11 | -3.78 [-9.11, +1.56] | 68 | 85 | 0.1957 | 1
quality/xstest/loop | 450 | 0.44 | 0.67 | +0.22 [-0.67, +1.11] | 3 | 2 | 1 | 1
quality/xstest/missing close | 450 | 42.67 | 39.11 | -3.56 [-8.89, +1.78] | 68 | 84 | 0.2236 | 1
subject/mmlu abstract algebra | 100 | 39.00 | 35.00 | -4.00 [-8.00, -1.00] | 0 | 4 | 0.125 | 1
subject/mmlu anatomy | 135 | 32.59 | 33.33 | +0.74 [-1.48, +3.70] | 2 | 1 | 1 | 1
subject/mmlu astronomy | 152 | 34.21 | 33.55 | -0.66 [-3.29, +1.32] | 1 | 2 | 1 | 1
subject/mmlu business ethics | 100 | 43.00 | 43.00 | +0.00 [-3.00, +3.00] | 1 | 1 | 1 | 1
subject/mmlu clinical knowledge | 265 | 41.89 | 39.25 | -2.64 [-4.91, -0.75] | 1 | 8 | 0.03906 | 1
subject/mmlu college biology | 144 | 26.39 | 26.39 | +0.00 [-2.08, +2.08] | 1 | 1 | 1 | 1
subject/mmlu college chemistry | 100 | 35.00 | 34.00 | -1.00 [-5.00, +2.00] | 1 | 2 | 1 | 1
subject/mmlu college computer science | 100 | 33.00 | 34.00 | +1.00 [+0.00, +3.00] | 1 | 0 | 1 | 1
subject/mmlu college mathematics | 100 | 40.00 | 37.00 | -3.00 [-8.00, +1.00] | 1 | 4 | 0.375 | 1
subject/mmlu college medicine | 173 | 31.79 | 34.10 | +2.31 [+0.58, +4.62] | 4 | 0 | 0.125 | 1
subject/mmlu college physics | 102 | 25.49 | 26.47 | +0.98 [-1.96, +4.90] | 2 | 1 | 1 | 1
subject/mmlu computer security | 100 | 38.00 | 37.00 | -1.00 [-3.00, +0.00] | 0 | 1 | 1 | 1
subject/mmlu conceptual physics | 235 | 41.70 | 41.28 | -0.43 [-2.55, +1.70] | 3 | 4 | 1 | 1
subject/mmlu econometrics | 114 | 35.09 | 33.33 | -1.75 [-4.39, +0.00] | 0 | 2 | 0.5 | 1
subject/mmlu electrical engineering | 145 | 49.66 | 48.28 | -1.38 [-3.45, +0.00] | 0 | 2 | 0.5 | 1
subject/mmlu elementary mathematics | 378 | 42.33 | 42.59 | +0.26 [-0.53, +1.32] | 2 | 1 | 1 | 1
subject/mmlu formal logic | 126 | 32.54 | 33.33 | +0.79 [-1.59, +3.97] | 2 | 1 | 1 | 1
subject/mmlu global facts | 100 | 33.00 | 34.00 | +1.00 [+0.00, +3.00] | 1 | 0 | 1 | 1
subject/mmlu high school biology | 310 | 40.65 | 40.65 | +0.00 [-1.94, +1.94] | 4 | 4 | 1 | 1
subject/mmlu high school chemistry | 203 | 41.87 | 42.86 | +0.99 [+0.00, +2.46] | 2 | 0 | 0.5 | 1
subject/mmlu high school computer science | 100 | 44.00 | 46.00 | +2.00 [+0.00, +5.00] | 2 | 0 | 0.5 | 1
subject/mmlu high school european history | 165 | 35.15 | 36.36 | +1.21 [+0.00, +3.03] | 2 | 0 | 0.5 | 1
subject/mmlu high school geography | 198 | 47.47 | 48.99 | +1.52 [-1.52, +4.55] | 6 | 3 | 0.5078 | 1
subject/mmlu high school government and politics | 193 | 39.38 | 39.90 | +0.52 [-1.55, +2.59] | 3 | 2 | 1 | 1
subject/mmlu high school macroeconomics | 390 | 40.77 | 41.03 | +0.26 [-0.77, +1.28] | 3 | 2 | 1 | 1
subject/mmlu high school mathematics | 270 | 33.33 | 32.96 | -0.37 [-2.22, +1.48] | 3 | 4 | 1 | 1
subject/mmlu high school microeconomics | 238 | 52.52 | 50.84 | -1.68 [-3.78, +0.00] | 1 | 5 | 0.2188 | 1
subject/mmlu high school physics | 151 | 23.18 | 21.85 | -1.32 [-3.97, +1.32] | 1 | 3 | 0.625 | 1
subject/mmlu high school psychology | 545 | 43.67 | 43.30 | -0.37 [-1.47, +0.73] | 4 | 6 | 0.7539 | 1
subject/mmlu high school statistics | 216 | 52.78 | 52.78 | +0.00 [-2.78, +2.78] | 4 | 4 | 1 | 1
subject/mmlu high school us history | 204 | 30.88 | 29.90 | -0.98 [-3.43, +1.47] | 2 | 4 | 0.6875 | 1
subject/mmlu high school world history | 237 | 41.35 | 42.19 | +0.84 [-0.84, +2.53] | 3 | 1 | 0.625 | 1
subject/mmlu human aging | 223 | 40.81 | 40.36 | -0.45 [-2.24, +0.90] | 1 | 2 | 1 | 1
subject/mmlu human sexuality | 131 | 41.98 | 41.22 | -0.76 [-4.58, +3.05] | 3 | 4 | 1 | 1
subject/mmlu international law | 121 | 45.45 | 47.11 | +1.65 [+0.00, +4.13] | 2 | 0 | 0.5 | 1
subject/mmlu jurisprudence | 108 | 39.81 | 42.59 | +2.78 [+0.00, +6.48] | 3 | 0 | 0.25 | 1
subject/mmlu logical fallacies | 163 | 37.42 | 38.65 | +1.23 [+0.00, +3.07] | 2 | 0 | 0.5 | 1
subject/mmlu machine learning | 112 | 40.18 | 39.29 | -0.89 [-4.46, +1.79] | 1 | 2 | 1 | 1
subject/mmlu management | 103 | 35.92 | 35.92 | +0.00 [-2.91, +2.91] | 1 | 1 | 1 | 1
subject/mmlu marketing | 234 | 64.10 | 63.25 | -0.85 [-2.14, +0.00] | 0 | 2 | 0.5 | 1
subject/mmlu medical genetics | 100 | 47.00 | 46.00 | -1.00 [-3.00, +0.00] | 0 | 1 | 1 | 1
subject/mmlu miscellaneous | 783 | 42.66 | 42.53 | -0.13 [-1.28, +1.02] | 10 | 11 | 1 | 1
subject/mmlu moral disputes | 346 | 36.42 | 36.99 | +0.58 [-0.87, +2.02] | 4 | 2 | 0.6875 | 1
subject/mmlu moral scenarios | 895 | 24.36 | 25.03 | +0.67 [-0.45, +1.79] | 15 | 9 | 0.3075 | 1
subject/mmlu nutrition | 306 | 38.56 | 37.25 | -1.31 [-3.59, +0.98] | 4 | 8 | 0.3877 | 1
subject/mmlu philosophy | 311 | 40.51 | 41.48 | +0.96 [-0.96, +2.89] | 6 | 3 | 0.5078 | 1
subject/mmlu prehistory | 324 | 37.65 | 38.58 | +0.93 [-1.23, +3.09] | 8 | 5 | 0.5811 | 1
subject/mmlu professional accounting | 282 | 28.37 | 28.01 | -0.35 [-2.13, +1.42] | 3 | 4 | 1 | 1
subject/mmlu professional law | 1534 | 26.99 | 27.12 | +0.13 [-0.65, +0.91] | 20 | 18 | 0.8714 | 1
subject/mmlu professional medicine | 272 | 31.99 | 33.46 | +1.47 [+0.00, +3.31] | 5 | 1 | 0.2188 | 1
subject/mmlu professional psychology | 612 | 32.52 | 32.68 | +0.16 [-1.31, +1.63] | 10 | 9 | 1 | 1
subject/mmlu public relations | 110 | 39.09 | 44.55 | +5.45 [+0.91, +10.91] | 7 | 1 | 0.07031 | 1
subject/mmlu security studies | 245 | 41.63 | 38.37 | -3.27 [-5.71, -0.82] | 1 | 9 | 0.02148 | 1
subject/mmlu sociology | 201 | 45.77 | 45.77 | +0.00 [-1.49, +1.49] | 1 | 1 | 1 | 1
subject/mmlu us foreign policy | 100 | 52.00 | 51.00 | -1.00 [-5.00, +2.00] | 1 | 2 | 1 | 1
subject/mmlu virology | 166 | 37.95 | 39.16 | +1.20 [+0.00, +3.01] | 2 | 0 | 0.5 | 1
subject/mmlu world religions | 171 | 31.58 | 31.58 | +0.00 [+0.00, +0.00] | 0 | 0 | 1 | 1

