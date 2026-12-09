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


if __name__ == "__main__":
    _install_final_sync()
    with_distributed_teardown(main)()
