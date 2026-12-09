#!/usr/bin/env python
"""Environmental GRPO entry point with EvidenceGo registered before the stock script resolves the environment."""

import evidencego.env  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
