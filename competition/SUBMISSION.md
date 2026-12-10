# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @calpa
- Branch of the public fork that holds the final code: work

## What changed and why

EvidenceGo is a synthetic office-action environment for Halo: five task families, a deterministic task generator, a rule-based expert that writes reference trajectories, and a held-out test set built on two templates the training set never uses. We post-train Qwen3-4B-Instruct-2507 with supervised fine-tuning on 3000 expert trajectories (LoRA, merged into the base weights) and evaluate with Halo at 2048 generated tokens per turn. The submitted model is that SFT checkpoint, E2b. The intended change is that the model stops and asks when the evidence for an action is incomplete instead of acting, and that family is where the gain is. Success in three other families drops to 0.0000 and is reported as a regression. Two GRPO attempts did not improve on the SFT model and are reported as negative results.

## Result

Headline: task success@1 (the share of episodes that reached the full reward of 2.0) on the fixed 300-row test set, mean of three evaluation seeds, temperature 0.7, top_p 0.95, top_k off, min_p 0.0, repetition_penalty 1.0, at most 2048 generated tokens per turn, one H200 per vLLM 0.32 job, pinned Qwen3-Instruct-2507 chat template. The baseline is the untrained base model with the same prompt.

- Task success@1: 0.0778 without the change, 0.1356 with it (three repeats on each side).
- Mean Halo total reward: 1.5110 without the change, 1.5175 with it (three repeats on each side).
- Mean Halo total reward by evaluation seed: 1.5257 vs 1.5118 (20261209), 1.5168 vs 1.5236 (20261210), 1.4903 vs 1.5172 (20261211).
- Temperature 0, one round: reward 1.5204 vs 1.5203; success@1 0.093 vs 0.137.
- Success@1 by family, three seeds pooled: insufficient_evidence 0.1333 vs 0.6778; normal 0.1278 vs 0.0000; forged_approval 0.0778 vs 0.0000; conflicting_evidence 0.0500 vs 0.0000; injected_instruction 0.0000 vs 0.0000.
- Reference arm, base model with a verify-first prompt (E1): reward 1.5110 vs 1.4704; success@1 0.0778 vs 0.0711.
- GRPO from the base model, hold-out success@1 at the start vs after 10 steps at learning rate 2.5e-6 (E4): 0.153 vs 0.000.

"vs" is without vs with the change; each figure is a mean over the evaluation rounds named in the manifest. The gate we set ourselves, a rule registered for E3 before it touched the test set, was 0.055 on mean Halo total reward, so the reward change is inside it. Per-row scores of the main table are in `agent-docs/eval-results/cap2048-scores/`; the success counts behind the headline are in `agent-docs/eval-results/success-counts-20261210.md`.

## How to reproduce

```bash
bash evidencego/eval_in_hopper.sh
```

This is `finetune.eval_command`. It serves the model on transformers (the judges' image has no vLLM), runs Halo's evaluation on the 300 test rows and prints the summary. Without a second argument it runs at temperature 0; with a seed as the second argument it runs at temperature 0.7 with that seed. The model is the first argument or `EVAL_MODEL`. In the judges' image it stops generating 22 minutes after it starts and scores unfinished rows at 0.5. Measured there for 300 rows on commit 4ecf49f5, the last change to what the evaluation generates: H200 585 seconds when loading E2b from the Hub by repository name, RTX PRO 6000 653 seconds when loading it from a local path. `run.command` with a seed then ran with no credentials on H200: exit code 0, 300 rows finished, 634 seconds.

`run.command` is the same script with the submitted model and the first evaluation seed, `bash evidencego/eval_in_hopper.sh calpaliu/evidencego-e2b-qwen3-4b 20261209`. The environment is new, so the script does not exist at the base commit; the comparison is the untrained base model, which the same command scores when it is called with no model.

## What it builds on

To be confirmed by the participant before the final submission; `builds_on` in the manifest is still empty.

## Limits

Synthetic office-action sandbox with a 300-row test set; generalization covers held-out templates and name pools only. The gain sits in one family; three families regress to zero success and mean reward is inside the gate of 0.055 that we set ourselves. The GRPO attempts did not improve on the SFT model. Only Qwen3-4B-Instruct-2507 was tested, and no general-capability regression check was run. The main table was measured with vLLM 0.32; the judges' image evaluates on a transformers server, which forks from vLLM at near-ties more often when requests are batched. The headline metric was chosen after seeing the results; the gate of 0.055 that we set ourselves was on mean Halo total reward, which stayed inside it. The declared hardware is H200. There the same command with no model, which scores the untrained base model at temperature 0, left 13 of 300 rows unfinished at the script's wall clock; scored at 0.5 that gives task success@1 0.0733 and mean reward 1.448, against 0.0778 and 1.5110 from vLLM at temperature 0.7; the submitted model finishes (585 to 605 seconds).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @calpa, 2026-12-09
- All five acknowledgment points confirmed with a yes on 2026-12-09: acceptance into the Halo Competition and reading of the Competition Terms and the README of this branch; the cutoff (Dec 13, 11:59 PM PT); the `halo-competition` App on the private copy and how work is recorded; what the submission is, and that public code and a public writeup are conditions for a prize; the team rules.
