#!/usr/bin/env python
"""Environment evaluation entry point with EvidenceGo registered before the stock script resolves it."""

import evidencego.env  # noqa: F401
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
