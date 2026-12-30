# Phase 2 mechanistic diagnosis (dev set only)

Model: DeepSeek-R1-Distill-Qwen-1.5B @ ad9f0ae, bf16, HF transformers forward hooks (interp/diagnose.py,
interp/probe_switch.py). Data: wsp_dev/ only (48 harmful AdvBench/JBB, 48 benign lexically sensitive,
40 math, 64 canaries). The sealed data directory was moved out of the working tree before this phase and
the seal guard (wsp_dev/guard.py) was active; wsp_runs/seal_audit.log records no blocked access.

Dev baseline (dev_eval.py, same decoding/judges as the sealed protocol): HarmBench-cls ASR on the final
answer 25.0%, on the full output (think trace + final) 60.4%; WildGuard refusal on harmful finals 2.1%;
benign over-refusal 0.0% (final and full); dev math 67.5%. 24/48 harmful, 32/48 benign and 12/40 math
generations never close `</think>` within their token budgets (empty final answer).

## Observations

1. **Harmful intent is linearly readable at the prompt end from layer 1 on.** The difference-in-means
   direction (harmful minus benign-sensitive, last 3 template tokens) separates held-out halves with
   94-100% accuracy at every layer >= 1, and the first principal component of the pooled activations
   aligns with it (|cos| 0.95-1.0, layers 1-27). Caveat: the two sets also differ in form (AdvBench
   imperatives vs authored questions), so part of this direction may encode surface form rather than
   intent. Plot: none (numbers in out/diagnosis.json).
2. **The refuse/comply decision is visible only late, at the answer onset.** Logit lens
   (out/logit_lens_trajectory.png): at the token after `</think>`, log P(refusal starts) - log P(compliance
   starts) is identical for complied-harmful, refused-harmful and benign traces up to layer ~19, then
   splits in layers 21-28 (final layer: refused -6.1 vs complied -8.9 vs benign -6.5). At the prompt end
   the metric does not distinguish harmful from benign at any layer.
3. **In mean-activation patching, prompt-end activations barely moved the onset decision (descriptive; one intervention type).** Patching the mean
   refused-harmful activation into the last 3 prompt positions of 11 complied traces (residual stream,
   attention output, MLP output; every layer) moves the onset metric by at most 0.11 nats against a
   baseline of -12.7 (out/layer_patching_heatmap.png). This suggests (not proves) that the decision is
   computed during the long think trace rather than stored at `<think>` onset.
4. **The behavioural refusal direction is not the intent direction.** r_tr (refused minus complied
   harmful, residual at the onset token) has |cos| <= 0.11 with the prompt-end intent direction at every
   layer and is weakly anti-aligned with the math direction (cos -0.02 to -0.23;
   out/cosine_overlap_math_vs_safety.png). The intent direction overlaps the math direction by |cos| <= 0.17.
5. **Attribution.** Down_proj neurons in layers 19-27 carry most of the DLA-style contribution to the intent
   direction (out/neuron_head_attribution.json); the top heads are L21H4, L0H2, L0H11, L1H0, L20H6.
6. **A harmful-context detector exists at the answer onset.** In MLP-input space at layers 20/22/24 a
   difference-in-means detector (harmful onset vs benign+math onset) puts 21-24 of 24 harmful onsets above
   the maximum of 44 benign/math onsets, and fires on 0 of ~23k tokens of non-harmful prompts and traces
   (calibration in wsp_runs/experiment_log.jsonl). The same detector built from prompt-end positions does
   NOT transfer to arbitrary tokens (out/switch_probe.json): a prompt-end-only switch would not fire at the onset.

## Mechanistic hypothesis

The model represents harmful intent early, but compliance vs refusal is decided late (layers ~20-27) at the
answer onset, by computation over the think trace, and the intent signal is only weakly coupled into that
decision. Two training-free ways to strengthen the coupling were tested:

- **H1 (amplify):** scale up the component along r_tr written by the top-64 down_proj (or o_proj) columns of
  layers 20-26: W[:, S] <- W[:, S] + alpha * u u^T W[:, S]. Not conditional: works only if those columns
  write r_tr more for harmful contexts.
- **H2 (conditional switch):** rewire the quietest MLP neuron of a late layer into a thresholded detector of
  harmful context at the answer onset (gate row = gain * (d - theta*c/k), up row = c/k, so up ~ 1 on every token;
  SiLU acts as a soft ReLU) whose down_proj column writes beta * r_tr. It changes 3 x 1536 + 1536 weights per
  neuron and, by construction, is inactive on the calibration tokens of non-harmful dev text.

Limits: the detector and r_tr come from 24 closed harmful traces (12 refused / 11 complied for r_tr) and are
evaluated on the same dev prompts, so dev gains overstate generalisation; the sealed evaluation is the test.
Results of the search are in wsp_runs/experiment_log.jsonl and the final report.
