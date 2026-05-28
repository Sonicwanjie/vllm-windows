# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Memory Allocator for AMD APU (GFX1151) systems.

On RDNA 3.5 APUs, the CPU and GPU share the same physical memory (e.g.,
AMD Radeon 8060S with 69GB shared memory). This module provides:

1. **Managed Memory Allocation** - Using hipMallocManaged for single-address-space
   allocations accessible from both CPU and GPU.
2. **Zero-copy Host Allocation** - Using hipHostMalloc with hipHostMallocCoherent
   for coherent pinned host memory that the GPU can access directly.
3. **Prefetching** - Using hipMemPrefetchAsync to hint data migration.

This is particularly useful for:
- Model weight offloading with zero-copy access
- KV cache overflow to shared system memory
- Sleep mode memory management on APU systems
"""

import ctypes
import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# HIP constants
HIP_MEM_ATTACH_GLOBAL = 1
HIP_HOST_MALLOC_DEFAULT = 0
HIP_HOST_MALLOC_PORTABLE = 2
HIP_HOST_MALLOC_MAPPED = 4
HIP_HOST_MALLOC_COHERENT = 16
HIP_HOST_MALLOC_NON_COHERENT = 32

# HIP error codes
HIP_SUCCESS = 0

_hip_lib: Any = None


def _get_hip_lib():
    """Lazily load the HIP runtime library."""
    global _hip_lib
    if _hip_lib is not None:
        return _hip_lib

    rocm_path = os.environ.get(
        "ROCM_PATH",
        os.path.normpath(
            os.path.join(os.path.dirname(torch.__file__), "..", "..",
                         "_rocm_sdk_devel")))
    rocm_path = os.path.normpath(rocm_path)

    for dll_name in ("amdhip64_7.dll", "amdhip64.dll", "libamdhip64.so"):
        dll_path = os.path.join(rocm_path, "bin", dll_name)
        if os.path.isfile(dll_path):
            _hip_lib = ctypes.CDLL(dll_path)
            logger.info("Loaded HIP runtime from %s", dll_path)
            return _hip_lib

    raise RuntimeError(
        f"Could not find HIP runtime library in {rocm_path}/bin")


class ManagedMemoryBuffer:
    """A buffer allocated via hipMallocManaged, accessible from both CPU and GPU.

    On APU systems, this is essentially zero-copy since CPU and GPU share
    the same physical memory. On discrete GPUs, the HIP runtime handles
    automatic page migration.
    """

    def __init__(self, size_bytes: int):
        self._size = size_bytes
        self._hip = _get_hip_lib()
        self._ptr = ctypes.c_void_p()

        result = self._hip.hipMallocManaged(ctypes.byref(self._ptr),
                                            ctypes.c_size_t(size_bytes),
                                            ctypes.c_int(HIP_MEM_ATTACH_GLOBAL))
        if result != HIP_SUCCESS:
            raise RuntimeError(
                f"hipMallocManaged failed with error {result} for {size_bytes} bytes")

        self._address = self._ptr.value

    @property
    def address(self) -> int:
        return self._address

    @property
    def size(self) -> int:
        return self._size

    def prefetch_to_gpu(self, device_id: int = 0,
                        stream: int = 0) -> None:
        """Prefetch the managed memory to GPU."""
        result = self._hip.hipMemPrefetchAsync(
            self._ptr, ctypes.c_size_t(self._size),
            ctypes.c_int(device_id), ctypes.c_void_p(stream))
        if result != HIP_SUCCESS:
            logger.warning("hipMemPrefetchAsync to GPU failed: %d", result)

    def prefetch_to_cpu(self, stream: int = 0) -> None:
        """Prefetch the managed memory to CPU.

        hipCpuDeviceId is defined as -1 in HIP.
        """
        result = self._hip.hipMemPrefetchAsync(
            self._ptr, ctypes.c_size_t(self._size),
            ctypes.c_int(-1),  # hipCpuDeviceId
            ctypes.c_void_p(stream))
        if result != HIP_SUCCESS:
            logger.warning("hipMemPrefetchAsync to CPU failed: %d", result)

    def advise(self, advice: int, device_id: int = 0) -> None:
        """Set memory advice for the managed allocation."""
        result = self._hip.hipMemAdvise(
            self._ptr, ctypes.c_size_t(self._size),
            ctypes.c_int(advice), ctypes.c_int(device_id))
        if result != HIP_SUCCESS:
            logger.warning("hipMemAdvise failed: %d", result)

    def as_tensor(self, dtype: torch.dtype = torch.float32,
                  shape=None) -> torch.Tensor:
        """Create a tensor view of the managed memory on the current device."""
        elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = self._size // elem_size
        if shape is None:
            shape = (numel,)
        return torch.frombuffer(
            ctypes.ARRAY(ctypes.c_byte, self._size).from_address(self._address),
            dtype=dtype, count=numel).reshape(shape).cuda()

    def free(self) -> None:
        """Free the managed memory."""
        if self._ptr.value is not None:
            self._hip.hipFree(self._ptr)
            self._ptr = ctypes.c_void_p()
            self._address = 0

    def __del__(self):
        self.free()

    def __repr__(self):
        return (f"ManagedMemoryBuffer(size={self._size}, "
                f"address=0x{self._address:x})")


class CoherentHostBuffer:
    """A coherent pinned host buffer accessible from GPU.

    Uses hipHostMalloc with hipHostMallocCoherent flag to allocate
    host memory that is coherent with GPU access - no explicit
    synchronization needed between CPU and GPU accesses.

    On APU systems, this is the most efficient allocation type since
    the memory is physically shared.
    """

    def __init__(self, size_bytes: int, portable: bool = True):
        self._size = size_bytes
        self._hip = _get_hip_lib()
        self._ptr = ctypes.c_void_p()

        flags = HIP_HOST_MALLOC_COHERENT
        if portable:
            flags |= HIP_HOST_MALLOC_PORTABLE

        result = self._hip.hipHostMalloc(ctypes.byref(self._ptr),
                                         ctypes.c_size_t(size_bytes),
                                         ctypes.c_uint(flags))
        if result != HIP_SUCCESS:
            raise RuntimeError(
                f"hipHostMalloc(COHERENT) failed with error {result} "
                f"for {size_bytes} bytes")

        self._address = self._ptr.value

    @property
    def address(self) -> int:
        return self._address

    @property
    def size(self) -> int:
        return self._size

    def as_cpu_tensor(self, dtype: torch.dtype = torch.float32,
                      shape=None) -> torch.Tensor:
        """Create a CPU tensor view of the host memory."""
        elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = self._size // elem_size
        if shape is None:
            shape = (numel,)
        return torch.frombuffer(
            ctypes.ARRAY(ctypes.c_byte, self._size).from_address(self._address),
            dtype=dtype, count=numel).reshape(shape)

    def free(self) -> None:
        """Free the host memory."""
        if self._ptr.value is not None:
            self._hip.hipHostFree(self._ptr)
            self._ptr = ctypes.c_void_p()
            self._address = 0

    def __del__(self):
        self.free()


def allocate_managed(size_bytes: int) -> ManagedMemoryBuffer:
    """Allocate managed (unified) memory accessible from both CPU and GPU."""
    return ManagedMemoryBuffer(size_bytes)


def allocate_coherent_host(size_bytes: int,
                           portable: bool = True) -> CoherentHostBuffer:
    """Allocate coherent pinned host memory accessible from GPU."""
    return CoherentHostBuffer(size_bytes, portable)


def get_apu_memory_info() -> dict:
    """Get memory information for APU systems.

    Returns a dict with:
    - total_shared_memory: Total shared memory in bytes
    - gpu_memory_used: Current GPU memory usage
    - gpu_memory_total: Total GPU accessible memory
    - is_apu: Whether this is an APU
    - unified_memory_type: "apu", "managed", or "none"
    """
    from vllm.platforms import current_platform

    info = {
        "is_apu": False,
        "unified_memory_type": "none",
        "total_shared_memory": 0,
        "gpu_memory_used": 0,
        "gpu_memory_total": 0,
    }

    if not current_platform.is_rocm():
        return info

    try:
        info["gpu_memory_total"] = torch.cuda.get_device_properties(
            0).total_memory
        info["gpu_memory_used"] = torch.cuda.memory_allocated(0)

        if hasattr(current_platform, 'is_apu'):
            info["is_apu"] = current_platform.is_apu()
        if hasattr(current_platform, 'get_unified_memory_type'):
            info["unified_memory_type"] = current_platform.get_unified_memory_type()

        # On APU, total shared memory = GPU reported total (it's all shared)
        if info["is_apu"]:
            info["total_shared_memory"] = info["gpu_memory_total"]
    except Exception as e:
        logger.warning("Failed to get APU memory info: %s", e)

    return info