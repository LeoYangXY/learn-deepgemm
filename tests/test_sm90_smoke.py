#!/usr/bin/env python3
"""
Smoke test for SM90 Mega MoE on 4x H20 GPUs.
"""
import os
import sys
import torch
import torch.distributed as dist

def test(local_rank, num_ranks):
    os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', '127.0.0.1')
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '29500')
    os.environ['RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = str(num_ranks)
    os.environ['LOCAL_RANK'] = str(local_rank)

    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', rank=local_rank, world_size=num_ranks)

    ranks = list(range(num_ranks))
    group = dist.new_group(ranks, backend='nccl')

    if local_rank == 0:
        print(f"=== SM90 Mega MoE Smoke Test ===", flush=True)
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
        print(f"Ranks: {num_ranks}", flush=True)

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import deep_gemm

    # Step 1: Allocate symmetric buffer
    if local_rank == 0:
        print("\n[Step 1] Allocating symmetric buffer...", flush=True)

    num_experts = 8
    num_max_tokens = 384
    num_topk = 2
    hidden = 1024
    intermediate_hidden = 512

    try:
        buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts,
            num_max_tokens, num_topk,
            hidden, intermediate_hidden
        )
        if local_rank == 0:
            print(f"  Buffer size: {buffer.buffer.nbytes / 1024:.1f} KB", flush=True)
            print(f"  x shape: {buffer.x.shape}", flush=True)
            print(f"  [OK] Symmetric buffer allocated!", flush=True)
    except Exception as e:
        print(f"  [FAIL] Rank {local_rank}: {e}", flush=True)
        import traceback; traceback.print_exc()
        dist.barrier()
        dist.destroy_process_group()
        return

    # Step 2: Prepare inputs
    if local_rank == 0:
        print("\n[Step 2] Preparing FP8 inputs...", flush=True)

    num_tokens = 4  # Use enough tokens to have some work per expert
    num_experts_per_rank = num_experts // num_ranks

    from deep_gemm.utils import per_token_cast_to_fp8

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    x_fp8 = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)

    l1_w_bf16 = torch.randn((num_experts_per_rank, intermediate_hidden * 2, hidden), dtype=torch.bfloat16, device='cuda')
    l2_w_bf16 = torch.randn((num_experts_per_rank, hidden, intermediate_hidden), dtype=torch.bfloat16, device='cuda')

    def cast_weights(w):
        g, n, k = w.shape
        w_fp8 = torch.empty((g, n, k), device='cuda', dtype=torch.float8_e4m3fn)
        w_sf = torch.empty((g, n, k // 128), device='cuda', dtype=torch.float)
        for i in range(g):
            w_fp8[i], w_sf[i] = per_token_cast_to_fp8(w[i], use_ue8m0=False, gran_k=128)
        return w_fp8, w_sf

    l1_weights = cast_weights(l1_w_bf16)
    l2_weights = cast_weights(l2_w_bf16)
    transformed_l1, transformed_l2 = deep_gemm.transform_weights_for_mega_moe_fp8(l1_weights, l2_weights)

    # Fill buffer
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    buffer.x[:num_tokens].copy_(x_fp8[0][:num_tokens])
    buffer.x_sf[:num_tokens].copy_(x_fp8[1][:num_tokens])
    buffer.topk_idx[:num_tokens].copy_(topk_idx)
    buffer.topk_weights[:num_tokens].copy_(topk_weights)

    if local_rank == 0:
        print(f"  L1 weights: {transformed_l1[0].shape}, SF: {transformed_l1[1].shape}", flush=True)
        print(f"  L2 weights: {transformed_l2[0].shape}, SF: {transformed_l2[1].shape}", flush=True)
        print(f"  num_tokens: {num_tokens}", flush=True)
        print(f"  topk_idx: {topk_idx}", flush=True)
        print("  [OK] Inputs prepared!", flush=True)

    dist.barrier()
    torch.cuda.synchronize()

    # Step 3: Launch kernel
    if local_rank == 0:
        print("\n[Step 3] Launching SM90 FP8 Mega MoE kernel...", flush=True)

    y = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    stats = torch.zeros((num_experts_per_rank,), dtype=torch.int, device='cuda')

    try:
        deep_gemm.fp8_mega_moe(
            y,
            transformed_l1, transformed_l2,
            buffer,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=10.0,
            fast_math=True
        )
        torch.cuda.synchronize()
        if local_rank == 0:
            print(f"  Output shape: {y.shape}", flush=True)
            print(f"  Output norm: {y.float().norm().item():.4f}", flush=True)
            print(f"  Output max: {y.float().abs().max().item():.4f}", flush=True)
            print(f"  Stats: {stats.tolist()}", flush=True)
            print("  [OK] Kernel executed successfully!", flush=True)
    except Exception as e:
        print(f"  [FAIL] Rank {local_rank}: {e}", flush=True)
        import traceback; traceback.print_exc()

    # Cleanup
    dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()

    if local_rank == 0:
        print("\n=== Test Complete ===", flush=True)

if __name__ == '__main__':
    num_gpus = int(os.environ.get('NUM_GPUS', '4'))
    if num_gpus == 1:
        test(0, 1)
    else:
        torch.multiprocessing.spawn(test, args=(num_gpus,), nprocs=num_gpus)
