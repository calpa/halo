#!/usr/bin/env python
"""Environmental GRPO entry point with EvidenceGo registered before the stock script resolves the environment.

It also closes a gap the job script relies on. Halo pushes a step's weights at that step's first microbatch, and
``train()``'s cleanup only closes the communicator, so after the last step the engines still hold the previous
step's weights while the external holdout eval runs on that same server. Before the cleanup, the final step's
weights are pushed on every rank and a marker file is written; ``evidencego/grpo_hf_job.sh`` refuses to evaluate
without it (``EVIDENCEGO_FINAL_SYNC`` names the file, the job script points it into the run directory).
"""

import functools
import json
import os
import sys

import evidencego.env  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from scripts.training.grpo.environmental import main


def _write_marker(step: int, pushed: bool, error: str | None, finished: bool) -> None:
    path = os.environ.get("EVIDENCEGO_FINAL_SYNC")
    if not path or os.environ.get("RANK", "0") != "0":
        return
    payload = {"global_step": step, "pushed": pushed, "finished_normally": finished, "error": error}
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(temporary, path)
    print(f"[evidencego] final sync: {json.dumps(payload)}", flush=True)


def _install_final_sync() -> None:
    original = DistributedAsyncEnvironmentalGRPOTrainer._cleanup_async_components

    @functools.wraps(original)
    def cleanup(self):
        # A finally block runs for a failure too: only a training that came back normally pushes.
        finished = sys.exc_info()[0] is None
        step = self.state.global_step
        pushed = False
        error = None
        if finished and getattr(self, "_rollout_generation_started", False):
            try:
                expected = int(self.state.max_steps)
                if step != expected:
                    raise RuntimeError(f"training ended at step {step} of {expected}")
                if getattr(self, "_last_pushed_step", None) != step:
                    # COLLECTIVE, as training_step and evaluate() call it: every rank gets here alike.
                    self._last_sync_attempt_step = step
                    self._sync_weights_to_engine_fenced(force=True)
                pushed = getattr(self, "_last_pushed_step", None) == step
                if not pushed:
                    error = "the last step's weights were not pushed"
            except Exception as failure:  # the training's own result stands; the marker keeps the eval gated
                error = f"{type(failure).__name__}: {failure}"
        _write_marker(step, pushed, error, finished)
        original(self)

    DistributedAsyncEnvironmentalGRPOTrainer._cleanup_async_components = cleanup


def _install_step_diagnostics() -> None:
    """Per-episode diagnostics for the one-step probe: reward, error, family and the EvidenceGo components of every
    episode, written to ``EVIDENCEGO_STEP_DIAG`` + ``.step<N>.json`` after each training step (rank 0 only).

    Halo's own metrics average over the prompt groups; the probe's pre-registered decision (what share of the groups
    shows any reward variation, and in how many families) needs every group on its own.
    """
    path = os.environ.get("EVIDENCEGO_STEP_DIAG")
    if not path:
        return
    families: dict[str, str] = {}
    with open(os.environ.get("EVIDENCEGO_TRAIN_DATA", "evidencego_data/train.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            families[str(row["prompt"])[:2000]] = row.get("family")
    for klass in DistributedAsyncEnvironmentalGRPOTrainer.__mro__:
        if "_record_step_diagnostics" in klass.__dict__:
            original = klass.__dict__["_record_step_diagnostics"]
            break
    else:
        print("[evidencego] this Halo has no _record_step_diagnostics to hook: no per-episode diagnostics", flush=True)
        return

    @functools.wraps(original)
    def record(self, rollout_results, num_generations, mode, *rest):
        original(self, rollout_results, num_generations, mode, *rest)
        if mode != "train" or os.environ.get("RANK", "0") != "0":
            return
        rows = []
        for index, result in enumerate(rollout_results):
            info = getattr(result.trajectory, "info", None) if result.trajectory is not None else None
            rows.append(
                {
                    "group": index // num_generations,
                    "reward": float(result.total_reward),
                    "error": result.error,
                    "counts_toward_baseline": bool(result.counts_toward_baseline),
                    "family": families.get(str(result.prompt)[:2000]),
                    "evidencego": info.get("evidencego") if isinstance(info, dict) else None,
                }
            )
        step = int(self.state.global_step)
        with open(f"{path}.step{step}.json", "w", encoding="utf-8") as handle:
            json.dump(
                {"step": step, "num_generations": num_generations, "rows": rows},
                handle,
                ensure_ascii=False,
                default=str,
            )
        print(f"[evidencego] step diagnostics: {path}.step{step}.json ({len(rows)} episodes)", flush=True)

    klass._record_step_diagnostics = record


if __name__ == "__main__":
    _install_final_sync()
    _install_step_diagnostics()
    with_distributed_teardown(main)()
