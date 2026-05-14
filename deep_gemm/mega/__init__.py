import torch
from typing import Tuple, Optional
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    from torch.distributed._symmetric_memory import _SymmetricMemory
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C


def _alloc_symm_buffer(num_bytes: int, group: dist.ProcessGroup):
    """Allocate symmetric memory buffer with cross-GPU visibility.
    Uses CUDA IPC handles for P2P memory access.
    """
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)

    # Try PyTorch >= 2.9 API first (module-level empty/rendezvous)
    if hasattr(symm_mem, 'empty') and callable(getattr(symm_mem, 'empty', None)):
        try:
            buffer = symm_mem.empty(num_bytes, dtype=torch.int8, device='cuda')
            handle = symm_mem.rendezvous(buffer, group=group)
            return buffer, handle
        except (TypeError, RuntimeError):
            pass

    # Try PyTorch 2.5+ _SymmetricMemory
    try:
        group_name = group.group_name if hasattr(group, 'group_name') else "default"
        symm_mem.enable_symm_mem_for_group(group_name)
        buffer = _SymmetricMemory.empty_strided_p2p(
            (num_bytes,), (1,), dtype=torch.int8,
            device=torch.device('cuda'),
            group_name=group_name)
        handle = _SymmetricMemory.rendezvous(buffer)
        return buffer, handle
    except RuntimeError:
        pass

    # Fallback: CUDA IPC handles for cross-GPU P2P memory access
    import ctypes

    class _IpcHandle(ctypes.Structure):
        _fields_ = [('reserved', ctypes.c_byte * 64)]

    cuda_rt = ctypes.CDLL('libcudart.so')
    current_device = torch.cuda.current_device()

    # Enable P2P access between all GPU pairs
    for i in range(world_size):
        if i != current_device:
            cuda_rt.cudaDeviceEnablePeerAccess(ctypes.c_int(i), ctypes.c_uint(0))

    # Allocate local buffer
    local_buffer = torch.zeros(num_bytes, dtype=torch.int8, device='cuda')

    # Get IPC handle for our buffer
    local_ipc = _IpcHandle()
    ret = cuda_rt.cudaIpcGetMemHandle(ctypes.byref(local_ipc), ctypes.c_void_p(local_buffer.data_ptr()))
    assert ret == 0, f'cudaIpcGetMemHandle failed: {ret}'

    # Exchange IPC handles across all ranks
    handle_bytes = bytes(bytearray(local_ipc.reserved))
    all_handles = [None] * world_size
    dist.all_gather_object(all_handles, handle_bytes)

    # Open remote IPC handles to get valid device pointers
    cuda_rt.cudaIpcOpenMemHandle.restype = ctypes.c_int
    cuda_rt.cudaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint
    ]

    buffer_ptrs = []
    for i in range(world_size):
        if i == rank:
            buffer_ptrs.append(local_buffer.data_ptr())
        else:
            remote_ipc = _IpcHandle()
            ctypes.memmove(remote_ipc.reserved, all_handles[i], 64)
            remote_ptr = ctypes.c_void_p()
            ret = cuda_rt.cudaIpcOpenMemHandle(
                ctypes.byref(remote_ptr), remote_ipc, ctypes.c_uint(1))
            assert ret == 0, f'cudaIpcOpenMemHandle for rank {i} failed: {ret}'
            buffer_ptrs.append(remote_ptr.value)

    class IPCSymmHandle:
        def __init__(self, ptrs):
            self.buffer_ptrs = ptrs

    return local_buffer, IPCSymmHandle(buffer_ptrs)


class _SymmHandle:
    """Adapter to provide buffer_ptrs from _SymmetricMemory handle."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def buffer_ptrs(self):
        if hasattr(self._handle, 'buffer_ptrs'):
            return self._handle.buffer_ptrs
        elif hasattr(self._handle, 'buffer_ptrs_dev'):
            # PyTorch 2.5: buffer_ptrs_dev returns device tensor of pointers
            # We need host list of int64 pointers
            dev_ptrs = self._handle.buffer_ptrs_dev
            return [self._handle.get_buffer(r, (self._handle.buffer_size,), torch.int8).data_ptr()
                    for r in range(self._handle.world_size)]
        raise RuntimeError("Cannot get buffer_ptrs from symmetric memory handle")


class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup,
                 # MoE arguments
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 use_fp8_dispatch: bool = True,
                 activation: str = 'swiglu'):
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden

        # Allocate a symmetric buffer
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            use_fp8_dispatch, activation
        )
        self.buffer, self.handle = _alloc_symm_buffer(num_bytes, group)
        self.buffer.zero_()
        self.group.barrier()
        torch.cuda.synchronize()

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

    def destroy(self):
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None


def get_symm_buffer_for_mega_moe(group: dist.ProcessGroup,
                                 num_experts: int,
                                 num_max_tokens_per_rank: int, num_topk: int,
                                 hidden: int, intermediate_hidden: int,
                                 use_fp8_dispatch: bool = True,
                                 activation: str = 'swiglu') -> SymmBuffer:
    # Token count must be aligned to block sizes
    num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

    return SymmBuffer(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        use_fp8_dispatch, activation
    )


def _interleave_l1_weights(l1_weights: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    def interleave(t, gran: int = 8) -> torch.Tensor:
        orig_dtype = t.dtype
        # Use uint8 view for FP8 tensors (cat/stack not supported for FP8 in older PyTorch)
        if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            t = t.view(torch.uint8)
        g, n, *rest = t.shape
        half = n // 2
        gate = t[:, :half].reshape(g, half // gran, gran, *rest)
        up = t[:, half:].reshape(g, half // gran, gran, *rest)
        result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
        if orig_dtype != result.dtype:
            result = result.view(orig_dtype)
        return result

    return interleave(l1_weights[0]), interleave(l1_weights[1])


def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    return torch.empty_like(sf).copy_(result)


def transform_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    # L1: interleave gate/up, then transpose SF for UTCCP
    l1_interleaved = _interleave_l1_weights(l1_weights)
    l1_weights = (l1_interleaved[0], _transpose_sf_for_utccp(l1_interleaved[1]))
    # L2: only transpose SF for UTCCP
    l2_weights = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    return l1_weights, l2_weights


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True):
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math
    )


def transform_weights_for_mega_moe_fp8(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor]
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Transform weights for SM90 FP8×FP8 Mega MoE (no FP4, no UTCCP transpose needed).
    L1: interleave gate/up only (no UTCCP SF transpose for SM90).
    L2: pass through (no UTCCP SF transpose for SM90).
    """
    l1_interleaved = _interleave_l1_weights(l1_weights)
    return l1_interleaved, l2_weights


def fp8_mega_moe(y: torch.Tensor,
                 l1_weights: Tuple[torch.Tensor, torch.Tensor],
                 l2_weights: Tuple[torch.Tensor, torch.Tensor],
                 sym_buffer: SymmBuffer,
                 cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                 recipe: Tuple[int, int, int] = (1, 1, 128),
                 activation: str = 'swiglu',
                 activation_clamp: Optional[float] = None,
                 fast_math: bool = True):
    """SM90 Hopper FP8×FP8 Mega MoE with per-128-channel scaling."""
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math
    )
