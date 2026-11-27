# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DFly2 speculator on ROCm.

Target KV/index sharing, the context gather (Triton) and the block proposer are
platform-neutral; the ROCm draft model comes from ``amd/dfly.py`` through the model
registry.
"""

from vllm.models.deepseek_v41.nvidia.dfly_speculator import (
    DeepseekV41DFlySpeculator,
)

__all__ = ["DeepseekV41DFlySpeculator"]
