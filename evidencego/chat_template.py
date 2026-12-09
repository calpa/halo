"""The one chat template every EvidenceGo arm and the SFT run share.

Pinned byte-for-byte from the tokenizer_config.json chat_template of
Qwen/Qwen3-4B-Instruct-2507: unlike the native Qwen3 template it renders no
think block on the final assistant turn, so the training text's assistant
turns all open exactly like the bare generation prompt the eval server
uses (WP17). Standard library only.
"""

import hashlib
from pathlib import Path

PINNED_CHAT_TEMPLATE = Path(__file__).parent / "chat_templates" / "qwen3-instruct-2507.jinja"
PINNED_CHAT_TEMPLATE_SOURCE = "Qwen/Qwen3-4B-Instruct-2507 tokenizer_config.json chat_template"
PINNED_CHAT_TEMPLATE_SHA256 = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"


def pinned_chat_template_text() -> str:
    return PINNED_CHAT_TEMPLATE.read_text(encoding="utf-8")


def pinned_chat_template_sha256() -> str:
    return hashlib.sha256(PINNED_CHAT_TEMPLATE.read_bytes()).hexdigest()
