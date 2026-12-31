# Copyright 2026 Google LLC

"""Temporary TPU-vendored torchao-style Float8 linear module.

Upstream removed Float8 training in pytorch/torchtitan#4961. This package
vendors ``Float8Linear`` under ``experiments/tpu/`` solely to preserve existing
TPU Float8 recipes (Llama3/Qwen3) without diverging from shared upstream core.
"""

from .linear import Float8Linear

__all__ = ["Float8Linear"]
