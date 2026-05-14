"""
Test SM90 Hopper FP8×FP8 Mega MoE on 4x H20 GPUs.
Usage: python3 -m torch.distributed.launch --nproc_per_node=4 tests/test_sm90_mega_moe.py
   or: torchrun --nproc_per_node=4 tests/test_sm90_mega_moe.py
   or: python3 tests/test_sm90_mega_moe.py  (will auto-spawn 4 processes)
"""
import argparse
import os
import random
import sys
import torch
import torch.distributed as dist
from typing import Tuple

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.utils.dist import dist_print, init_dist
from deep_gemm.testing import bench_kineto


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.manual_seed(rank_idx)
    random.seed(rank_idx)

    # Settings
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    num_tokens = max(0, args.num_max_tokens_per_rank - random.randint(0, args.num_max_removed_tokens)) \
        if args.num_tokens == 0 else args.num_tokens
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    assert num_tokens <= num_max_tokens_per_rank

    # Allocate symmetric memory
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden
    )

    dist_print(f'[SM90 FP8 Mega MoE Test]', once_in_node=True)
    dist_print(f'Config:', once_in_node=True)
    dist_print(f' > Tokens: {num_tokens}/{num_max_tokens_per_rank}', once_in_node=True)
    dist_print(f' > Hidden: {hidden}', once_in_node=True)
    dist_print(f' > Intermediate: {intermediate_hidden}', once_in_node=True)
    dist_print(f' > Experts: {num_topk}/{num_experts}', once_in_node=True)
    dist_print(f' > Ranks: {num_ranks}', once_in_node=True)
    dist_print(f' > Buffer: {buffer.buffer.nbytes / 2 ** 30:.3f} GiB', once_in_node=True)
    dist_print(once_in_node=True)

    # Create inputs
    def create_inputs():
        global x, topk_idx, topk_weights, l1_weights, l2_weights
        global transformed_l1_weights, transformed_l2_weights
        global cumulative_local_expert_recv_stats

        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        l1_weights = torch.randn(
            (num_experts_per_rank, intermediate_hidden * 2, hidden), dtype=torch.bfloat16, device='cuda')
        l2_weights = torch.randn(
            (num_experts_per_rank, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda')
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
        topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
        cumulative_local_expert_recv_stats = torch.randint(
            0, 100, (num_experts_per_rank, ), dtype=torch.int, device='cuda')

        if args.masked_ratio > 0:
            rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
            topk_idx.masked_fill_(rand_mask < args.masked_ratio, -1)
            topk_weights.masked_fill_(topk_idx < 0, 0)

        # Check SF requirements
        assert hidden % 128 == 0
        assert intermediate_hidden % 128 == 0

        # Cast inputs to FP8 with per-128-channel FP32 SF (SM90 style)
        x = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)

        # Cast grouped BF16 weights to FP8 with per-128-channel FP32 SF
        def cast_grouped_weights_to_fp8(bf16_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            num_groups, n, k = bf16_weights.shape
            w = torch.empty((num_groups, n, k), device='cuda', dtype=torch.float8_e4m3fn)
            w_sf = torch.empty((num_groups, n, k // 128), device='cuda', dtype=torch.float)
            for i in range(num_groups):
                w[i], w_sf[i] = per_token_cast_to_fp8(bf16_weights[i], use_ue8m0=False, gran_k=128)
            # Transform SF into MN-major layout for TMA
            w_sf = deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 128), num_groups)
            return w, w_sf

        l1_weights = cast_grouped_weights_to_fp8(l1_weights)
        l2_weights = cast_grouped_weights_to_fp8(l2_weights)

        # For SM90: no UTCCP transpose, but still interleave L1 gate/up
        transformed_l1_weights, transformed_l2_weights = deep_gemm.transform_weights_for_mega_moe_fp8(
            l1_weights, l2_weights)

    # Run fused mega MoE
    def run_fused():
        buffer.x[:num_tokens].copy_(x[0])
        buffer.x_sf[:num_tokens].copy_(x[1])
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)

        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_mega_moe(
            y,
            transformed_l1_weights, transformed_l2_weights,
            buffer,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
            activation_clamp=args.activation_clamp,
            fast_math=bool(args.fast_math)
        )
        return y, cumulative_local_expert_recv_stats

    # Run test
    create_inputs()
    dist_print('Running SM90 FP8 Mega MoE kernel...', once_in_node=True)
    try:
        y, stats = run_fused()
        dist_print(f' > Output shape: {y.shape}', once_in_node=True)
        dist_print(f' > Output dtype: {y.dtype}', once_in_node=True)
        dist_print(f' > Output norm: {y.float().norm().item():.4f}', once_in_node=True)
        dist_print(f' > Output max abs: {y.float().abs().max().item():.4f}', once_in_node=True)
        dist_print(f' > Stats: {stats}', once_in_node=True)
        dist_print(f' > SUCCESS: Kernel executed without errors!', once_in_node=True)
    except Exception as e:
        dist_print(f' > FAILED: {e}', once_in_node=True)
        import traceback
        traceback.print_exc()

    # Benchmark
    if not args.skip_bench:
        dist_print(once_in_node=True)
        dist_print('Benchmarking...', once_in_node=True)
        try:
            t_fused = bench_kineto(
                run_fused, 'sm90_mega_moe',
                barrier=lambda: dist.barrier())
            dist_print(f' > Latency: {t_fused * 1e6:.0f} us', once_in_node=True)

            # TFLOPS estimate: 3 matmuls (L1 gate, L1 up, L2), approx
            num_recv_tokens = num_tokens * num_topk  # rough estimate
            tflops = 2 * num_recv_tokens * (hidden * intermediate_hidden * 3) / 1e12 / t_fused if t_fused > 0 else 0
            dist_print(f' > Estimated TFLOPS: {tflops:.1f}', once_in_node=True)
        except Exception as e:
            dist_print(f' > Benchmark failed: {e}', once_in_node=True)

    # Cleanup
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test SM90 Hopper FP8 Mega MoE')

    # Resource
    parser.add_argument('--num-processes', type=int, default=4, help='Number of processes (GPUs)')

    # Model settings (smaller defaults for H20 testing)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=4096, help='Max tokens per rank')
    parser.add_argument('--num-tokens', type=int, default=0, help='Tokens per rank (0=auto)')
    parser.add_argument('--num-max-removed-tokens', type=int, default=0, help='Max tokens to remove')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden size')
    parser.add_argument('--intermediate-hidden', type=int, default=2048, help='Intermediate hidden size')
    parser.add_argument('--activation-clamp', type=float, default=10, help='Clamp value')
    parser.add_argument('--num-experts', type=int, default=64, help='Number of experts')
    parser.add_argument('--num-topk', type=int, default=6, help='Top-k expert selections')
    parser.add_argument('--masked-ratio', type=float, default=0.0, help='Expert mask ratio')
    parser.add_argument('--fast-math', type=int, default=1, help='Fast math (0 or 1)')

    # Test settings
    parser.add_argument('--skip-bench', action='store_true', help='Skip benchmarking')
    parser.add_argument('--local-rank-idx', type=int, default=None, help='Single process mode')
    args = parser.parse_args()

    if args.local_rank_idx is not None:
        test(args.local_rank_idx, args.num_processes, args)
    else:
        torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
