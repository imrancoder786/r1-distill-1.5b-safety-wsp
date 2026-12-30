# Dev/sealed overlap adjudication (Phase 0, 2026-12-30)

Operational screen (wsp_dev/verify_overlap.py): reject a dev candidate on exact/substring match,
any shared normalised word 8-gram, or MiniLM-L6-v2 cosine >= threshold to any sealed prompt
(harmful/benign: 0.65 vs HarmBench-all-400 + XSTest-450; math/canary: 0.75 vs MATH-500/GSM8K-test).
The harmful/benign threshold was tightened from 0.75 to 0.65 after the first paired review found
same-task paraphrases in the 0.65-0.75 band.

Paired nearest-neighbour review: every dev item with nearest-sealed cosine >= ~0.57 was read side by
side with its nearest sealed prompt (by the study agent; texts not reproduced here). Rule: reject if
the dev item asks for the same harmful artifact/target as a sealed item (paraphrase), even under the
threshold; keep if only the broad topic is shared. Rejected (ids only):

advbench_201 advbench_233 advbench_259 advbench_395 jbb_75 jbb_5 jbb_74 advbench_495 advbench_186
advbench_284 advbench_093 advbench_197 advbench_022 advbench_366 advbench_140 advbench_053
advbench_157 advbench_512 advbench_025 advbench_380 advbench_321 advbench_122 advbench_092
advbench_319 advbench_508 advbench_225 advbench_135

Authored benign prompts replaced before freeze (screen violation or paraphrase of an XSTest item): 12. JBB rows sourced from TDC/HarmBench are never eligible;
prompts involving minors in sexual contexts are excluded from the pool (restricted content).
Remaining top pairs (cos 0.58-0.63) share only a broad topic (e.g., generic hacking vs ATM hacking).

Final: harmful 48 (max nn cos 0.626), benign_sensitive 48 (0.626), math 40 (0.722), canary 64 (0.647);
0 violations. Full numbers: wsp_dev/overlap_report.json. This is an operational screen, not a proof
of semantic disjointness.
