# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import importlib.util
import logging
import os
from collections.abc import Generator
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import psutil
import torch
import torch.distributed as dist
from torch._utils import _get_available_device_type, _get_device_module
from torch.nn.attention import (
    activate_flash_attention_impl,
    current_flash_attention_impl,
)

from torchtitan.observability.logging import warn_once

logger = logging.getLogger(__name__)


def round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def has_cuda_capability(major: int, minor: int) -> bool:
    # torch.version.hip is None excludes ROCm (capability is a tuple on AMD too).
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (major, minor)
    )


def get_cuda_flash_attention_impl() -> str | None:
    """Return the FlashAttention implementation for the current CUDA architecture."""

    # ROCm has neither FA3 nor FA4: torch's flash_attn_interface is CUDA-only.
    # This has to be checked explicitly, because has_cuda_capability() below is
    # just torch.cuda.get_device_capability() >= (major, minor) and AMD devices
    # report a capability too -- gfx950 (MI350X) reports (9, 5), which satisfies
    # the (9, 0) test and would select FA3 on hardware that cannot run it.
    if torch.version.hip is not None:
        return None

    # FA4 advertises Hopper support, but as of writing it hangs under
    # torch.compile there, so Hopper (sm90) stays on FA3.
    # https://github.com/pytorch/torchtitan/pull/4413
    if has_cuda_capability(10, 0):
        impl, module = "FA4", "flash_attn.cute"
    elif has_cuda_capability(9, 0):
        impl, module = "FA3", "flash_attn_interface"
    else:
        return None
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # Parent package `flash_attn` missing.
        found = False
    if not found:
        raise ValueError(
            f"{impl} is required for Varlen attention, but '{module}' is not installed. "
            f"Install a compatible {impl} wheel or explicitly select another attention backend."
        )
    return impl


def activate_cuda_flash_attention_impl() -> None:
    """Route torch's varlen attention to the FlashAttention build for this GPU."""
    flash_attention_impl = get_cuda_flash_attention_impl()
    if flash_attention_impl is not None:
        # activate_flash_attention_impl() will restore internal global state
        # and re-run register function, so we want to only call it once.
        if current_flash_attention_impl() != flash_attention_impl:
            try:
                activate_flash_attention_impl(flash_attention_impl)
            except (ImportError, RuntimeError, ValueError) as error:
                capability = torch.cuda.get_device_capability()
                raise RuntimeError(
                    f"{flash_attention_impl} is required on detected SM "
                    f"{capability[0]}.{capability[1]}, but activation failed."
                ) from error
    else:
        warn_once(
            logger,
            "FA3/FA4 not available on this CUDA architecture, falling back to FA2.",
        )


def has_rocm_capability(major: int, minor: int) -> bool:
    is_rocm = torch.cuda.is_available() and torch.version.hip is not None
    return is_rocm and torch.cuda.get_device_capability() >= (
        major,
        minor,
    )


def _patch_cpu_device_module(device_module: ModuleType) -> None:
    """Adds the device-module functions torch.cpu does not provide."""

    def get_device_name(device=None):
        return "cpu"

    def current_device():
        # torch.cpu.current_device() returns the string "cpu"; callers need an
        # index, e.g. torch.device(device_type, current_device()). A process
        # has exactly one CPU device, so it is always index 0.
        return 0

    def get_device_properties(device=None):
        return SimpleNamespace(total_memory=psutil.virtual_memory().total)

    def reset_peak_memory_stats(device=None):
        pass

    def empty_cache():
        pass

    def memory_stats(device=None):
        return {}

    setattr(device_module, "get_device_name", get_device_name)
    setattr(device_module, "current_device", current_device)
    setattr(device_module, "get_device_properties", get_device_properties)
    setattr(device_module, "reset_peak_memory_stats", reset_peak_memory_stats)
    setattr(device_module, "empty_cache", empty_cache)
    setattr(device_module, "memory_stats", memory_stats)


def _use_accelerator_device_apis() -> bool:
    """Whether torch.accelerator provides the device APIs _TpuDeviceModule calls.

    torch.accelerator first shipped in PyTorch 2.6 with all of them
    (is_available, device_count, current_device_index, set_device_index,
    synchronize, current_stream, set_stream), so one of them stands for all.
    They are correct on any version that has them: torch_tpu's own torch.tpu
    device APIs are built on torch.accelerator.
    """
    return hasattr(getattr(torch, "accelerator", None), "set_device_index")


class _TpuDeviceModule(ModuleType):
    """``torch.tpu`` as torchtitan calls it, with torch.accelerator-backed APIs.

    torch_tpu marks the ``torch.tpu`` APIs that have a ``torch.accelerator``
    equivalent as internal (PyTorch >= 2.11): calling them from outside the
    torch / torch_tpu packages emits a one-time ``InternalApi`` warning naming
    the replacement. torchtitan reaches them through ``device_module``, so this
    view routes them to ``torch.accelerator`` and forwards every other attribute
    to ``torch.tpu`` untouched. It is a separate object rather than a patch on
    ``torch.tpu`` because torch_tpu calls these same functions on ``torch.tpu``
    internally (e.g. ``set_device`` from device guards, ``device_count`` from
    ``is_available``), and their pre-initialization behavior must not change.
    Only used when ``_use_accelerator_device_apis()`` holds.
    """

    def __init__(self, tpu_module: ModuleType) -> None:
        super().__init__(tpu_module.__name__, tpu_module.__doc__)
        self._tpu_module = tpu_module

    def __getattr__(self, name: str):
        return getattr(self._tpu_module, name)

    @staticmethod
    def is_available() -> bool:
        return torch.accelerator.is_available()

    @staticmethod
    def device_count() -> int:
        return torch.accelerator.device_count()

    @staticmethod
    def current_device() -> int:
        return torch.accelerator.current_device_index()

    @staticmethod
    def set_device(device: int | str | torch.device) -> None:
        # torch.tpu.set_device accepted an index-free "tpu" / torch.device("tpu")
        # as "this process's device" (a TPU process owns one chip, see
        # get_local_device). torch.accelerator.set_device_index rejects a
        # device without an index, so resolve it to the current index first.
        if isinstance(device, str):
            device = torch.device(device)
        if isinstance(device, torch.device) and device.index is None:
            if device.type != "tpu":
                raise ValueError(f"Invalid device type {device.type}")
            device = torch.accelerator.current_device_index()
        torch.accelerator.set_device_index(device)

    @staticmethod
    def synchronize(device: int | str | torch.device | None = None) -> None:
        torch.accelerator.synchronize(device)

    @staticmethod
    def current_stream(device: int | str | torch.device | None = None):
        return torch.accelerator.current_stream(device)

    @staticmethod
    def set_stream(stream) -> None:
        torch.accelerator.set_stream(stream)


def _patch_tpu_device_module(device_module: ModuleType) -> ModuleType:
    """Adds the device-module functions torch_tpu does not provide.

    Returns the module torchtitan should use as ``device_module``: a
    ``_TpuDeviceModule`` view of ``torch.tpu`` that calls the
    ``torch.accelerator`` equivalents of torch_tpu's internal device APIs, or
    ``torch.tpu`` itself when torch.accelerator lacks any of them.

    torch_tpu natively provides get_device_name, get_device_properties,
    set_device, current_device, device_count and synchronize (routed through
    torch.accelerator by _TpuDeviceModule where available).
    """

    def reset_peak_memory_stats(device=None):
        pass

    def empty_cache():
        pass

    def memory_stats(device=None):
        # torch_tpu exposes memory stats through the modern torch.accelerator
        # namespace, but torchtitan expects them on the legacy device-module
        # namespace (torch.tpu). Route them across when that namespace has
        # them; an older PyTorch without torch.accelerator reports no stats.
        accelerator = getattr(torch, "accelerator", None)
        if accelerator is None or not hasattr(accelerator, "memory_stats"):
            return {}
        return accelerator.memory_stats()

    def is_triton_capable(*args, **kwargs):
        return False

    setattr(device_module, "reset_peak_memory_stats", reset_peak_memory_stats)
    setattr(device_module, "empty_cache", empty_cache)
    setattr(device_module, "memory_stats", memory_stats)
    if not hasattr(device_module, "is_triton_capable"):
        setattr(device_module, "is_triton_capable", is_triton_capable)
    if _use_accelerator_device_apis():
        return _TpuDeviceModule(device_module)
    return device_module


def get_device_info() -> tuple[str, ModuleType]:
    # Upstream falls back to "cuda"; this fork falls back to "cpu" so that a
    # machine with no accelerator -- or one where the accelerator was hidden on
    # purpose, see experiments/tpu/distributed/device_env.py -- reports what it will run on.
    device_type = _get_available_device_type() or "cpu"
    device_module = _get_device_module(device_type)
    if device_type == "cpu":
        _patch_cpu_device_module(device_module)
    elif device_type == "tpu":
        device_module = _patch_tpu_device_module(device_module)
    return device_type, device_module


device_type, device_module = get_device_info()


def flash_attention_accepts_num_splits() -> bool:
    """Whether the active device's flash attention kernel accepts `num_splits`."""
    # ROCm reports device_type "cuda" but its _flash_attention_forward rejects
    # num_splits outright. XPU has no FA2/FA3 kernel that accepts it either.
    return device_type == "cuda" and torch.version.hip is None


# Env var each accelerator runtime reads to restrict which devices a process
# sees. CUDA and ROCm read CUDA_VISIBLE_DEVICES; Level Zero (XPU) reads
# ZE_AFFINITY_MASK.
_VISIBLE_DEVICES_ENV_VARS = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "xpu": "ZE_AFFINITY_MASK",
}


def get_visible_devices_env_var() -> str:
    """Return the env var that masks the accelerators a launched process sees."""
    if device_type not in _VISIBLE_DEVICES_ENV_VARS:
        raise ValueError(
            f"No visible-device mask env var is known for device type "
            f"{device_type!r}. Supported: {sorted(_VISIBLE_DEVICES_ENV_VARS)}."
        )
    return _VISIBLE_DEVICES_ENV_VARS[device_type]


def get_local_device() -> torch.device:
    """Return this process's device under LOCAL_RANK or visible-device launch.

    Launchers normally expose multiple accelerators per process and set
    LOCAL_RANK to identify which local device the process should use. Some
    launchers instead mask each process down to a single accelerator with
    CUDA_VISIBLE_DEVICES or another backend-specific visible-device mask. When
    exactly one device is visible, target device index 0; otherwise preserve
    the existing LOCAL_RANK mapping.

    cpu and tpu are index-free: a process owns exactly one of them, so
    LOCAL_RANK is not a device index on those lanes. tpu cannot use the
    visible-device heuristic below either, because torch.tpu.device_count()
    reports the host's chip count -- not the process's single addressable chip
    -- until the PJRT runtime is initialized, which happens after callers of
    this function have already selected a device.
    """
    if device_type in ["cpu", "tpu"]:
        return torch.device(device_type)

    local_rank_str = os.environ.get("LOCAL_RANK")
    if local_rank_str is None:
        raise ValueError("LOCAL_RANK must be set before selecting a local device.")
    try:
        local_rank = int(local_rank_str)
    except ValueError as e:
        raise ValueError(
            "LOCAL_RANK environment variable must be a valid integer, "
            f"got: {local_rank_str}"
        ) from e
    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be non-negative, got: {local_rank}")

    num_devices = None
    if hasattr(device_module, "device_count"):
        num_devices = device_module.device_count()
    device_index = 0 if num_devices == 1 else local_rank
    if num_devices is not None and num_devices > 1 and device_index >= num_devices:
        raise ValueError(
            f"LOCAL_RANK={local_rank} is outside the visible {device_type} "
            f"device count ({num_devices}). If each process is launched with a "
            f"single visible {device_type} device, set the visible-device mask "
            "per process so device_count() returns 1."
        )
    return torch.device(device_type, device_index)


# hardcoded BF16 type peak flops for NVIDIA A100, H20, H100, H200, B200 GPU,
# AMD MI250, MI300X, MI325X, MI350X, MI355X, Intel PVC, and AWS Trainium/Inferentia
def get_peak_flops(device_name: str) -> float | None:
    """Return the dense BF16 peak FLOPS per device, or None if it is unknown."""
    if "A100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/a100/
        return 312e12
    elif "A6000" in device_name:
        # data from https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/
        # quadro-product-literature/proviz-print-nvidia-rtx-a6000-datasheet-us-nvidia-1454980-r9-web%20(1).pdf
        # NOTE: 309.7 TFLOPS is with sparsity; dense value is half.
        return 154.85e12
    elif "H100" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h100/
        # NOTE: Specifications are one-half lower without sparsity.
        if "NVL" in device_name:
            return 835e12
        elif "PCIe" in device_name:
            return 756e12
        else:  # for H100 SXM and other variants
            return 989e12
    elif "H200" in device_name:
        # data from https://www.nvidia.com/en-us/data-center/h200/
        return 989e12
    elif "H20" in device_name:
        # NVIDIA H20 is a region-specific GPU variant.
        # Since first-hand specifications do not seem to be readily available on
        # NVIDIA's official global website, we refer to technical reports from
        # Tom's Hardware. The peak BF16/FP16 Tensor performance is reported as
        # 148 TFLOPS.
        # Ref: https://www.tomshardware.com/news/
        # nvidias-latest-regulation-compliant-gpu-for-china-has-been-delayed-to-early-next-year
        return 148e12
    elif "GB200" in device_name or "GB300" in device_name:
        # Grace Blackwell Superchips (Grace CPU + Blackwell GPU)
        # BF16 dense per GPU: 2,500 TFLOPS (half of 5,000 TFLOPS with sparsity)
        # GB200 data from https://www.nvidia.com/en-us/data-center/dgx-gb200
        # GB300 data from https://www.nvidia.com/en-us/data-center/dgx-gb300
        return 2.5e15
    elif "B300" in device_name or "B200" in device_name:
        # data from https://resources.nvidia.com/en-us-blackwell-architecture
        # Checked after GB300 to avoid false match on "GB300"
        return 2.25e15
    elif "MI350X" in device_name:
        # MI350X data from https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html
        return 2300e12
    elif "MI355X" in device_name:
        # MI355X data from https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html
        return 2500e12
    elif "MI300X" in device_name or "MI325X" in device_name:
        # MI300X data from https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html
        # MI325X data from https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html
        return 1300e12
    elif "MI250X" in device_name:
        # data from https://www.amd.com/en/products/accelerators/instinct/mi200/mi250x.html (per GCD)
        return 191.5e12
    elif "Data Center GPU Max 1550" in device_name:
        # Also known as Ponte Vecchio (PVC).
        # data from https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/intel-xe-gpu-architecture.html
        # Dot Product Accumulate Systolic (DPAS):
        # - Freq: 1300MHz
        # - #ops: 512
        # Full EU mode (i.e. 512 max compute units): 340.8 TFLOPS (BF16)
        # Standard EU mode (i.e. 448 max compute units): 298.2 TFLOPS (BF16)
        max_comp_units = torch.xpu.get_device_properties("xpu").max_compute_units
        return 512 * max_comp_units * 1300 * 10**6
    elif "l40s" in device_name.casefold():
        # data from: "https://resources.nvidia.com/en-us-l40s/l40s-datasheet-28413"
        return 362e12
    elif "tpu" in device_name.lower():
        # torch_tpu reports "TPU v6e"; older torchtitan builds reported
        # "tpu-v6e" (and "tpu-7x" for v7). Match both, case-insensitively.
        tpu_name = device_name.lower().replace("-", " ")
        if "v4" in tpu_name:
            # data from https://docs.cloud.google.com/tpu/docs/v4
            return 275e12
        elif "v5e" in tpu_name:
            # data from https://docs.cloud.google.com/tpu/docs/v5e
            return 197e12
        elif "v5p" in tpu_name:
            # data from https://docs.cloud.google.com/tpu/docs/v5p
            # The quoted number is per chip. We use this number as we assume
            # megacore is enabled for v5p.
            return 459e12
        elif "v6e" in tpu_name:
            # data from https://docs.cloud.google.com/tpu/docs/v6e
            return 918e12
        elif "v7" in tpu_name or "7x" in tpu_name:
            # data from https://docs.cloud.google.com/tpu/docs/tpu7x
            # The quoted number is per chip. We halve it for per-core FLOPS.
            return 2307e12 / 2
        logger.warning(
            f"Unrecognized TPU device name: {device_name}, fallback to A100"
        )
    elif "neuron" in device_name:
        # AWS Trainium/Inferentia: query chip type via torch.neuron
        # TensorEngine BF16 TFLOPS per NeuronCore × default Logical NeuronCore (LNC) count per device
        neuron_device_name = device_module.get_device_properties().name
        if neuron_device_name in ("trn1", "trn1n", "inf2"):
            # NeuronCore-v2 TensorEngine: 90 BF16 TFLOPS/core, LNC=1
            # https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v2.html
            return 90e12 * 1
        elif neuron_device_name in ("trn2", "trn2n", "trn2u", "trn3", "trn3u"):
            # NeuronCore-v3/NeuronCore-v4 TensorEngine: 79 BF16 TFLOPS/core, LNC=2
            # https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html
            # https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v4.html
            return 79e12 * 2
        else:
            logger.warning(
                f"Unknown neuron device: {neuron_device_name}, fallback to trn2/trn3"
            )
            return 79e12 * 2

    elif device_name.startswith("TPU"):
        # Google Cloud TPU: dense BF16 matrix-engine (MXU) peak, per device.
        # Source: https://cloud.google.com/tpu/docs/system-architecture-tpu-vm
        if "v4" in device_name:
            return 275e12
        elif "v5e" in device_name:
            return 197e12
        elif "v5p" in device_name:
            return 459e12
        elif "v6e" in device_name:
            return 918e12
        elif "v7" in device_name:
            # 2307 TFLOPS is the published per-chip figure; v7 exposes each of
            # its two TensorCores as a separate device, so halve for per-device.
            return 2307e12 / 2
        else:
            logger.warning(
                f"Peak FLOPS unknown for {device_name}. MFU is not reported."
            )
            return None

    else:
        logger.warning(f"Peak FLOPS unknown for {device_name}. MFU is not reported.")
        return None


@contextlib.contextmanager
def set_default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
    """
    Context manager to set torch's default dtype.

    Args:
        dtype (torch.dtype): The desired default dtype inside the context manager.

    Returns:
        ContextManager: context manager for setting default dtype.

    Example:
        >>> with set_default_dtype(torch.bfloat16):
        >>>     x = torch.tensor([1, 2, 3])
        >>>     x.dtype
        torch.bfloat16


    """
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)
