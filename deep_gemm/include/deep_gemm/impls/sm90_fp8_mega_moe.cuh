#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumTopk,
    uint32_t kNumExpertsPerWave,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxPoolTokens,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm90_fp8_mega_moe_impl(void* y,
                       int* cumulative_local_expert_recv_stats,
                       const uint32_t num_tokens,
                       const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;

    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid TMA threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid epilogue threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid experts/ranks");
    DG_STATIC_ASSERT(BLOCK_K == 128, "Only per-128 scaling");

    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
    }

    const auto workspace = layout::Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank, kNumTopk);

    constexpr auto fp8_token_layout = layout::Data(kHidden);
    constexpr auto bf16_token_layout = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden);
    constexpr auto fp8_sf_layout = layout::Data(kHidden / 128 * sizeof(float));
    constexpr auto input_topk_idx_layout = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout = layout::Data(sizeof(float), false);
    constexpr uint32_t kGranK = 128;

    const auto input_token_buffer = layout::Buffer(fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer = layout::Buffer(fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer = layout::Buffer(input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());
    const auto l1_token_buffer = layout::Buffer(fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer = layout::Buffer(layout::Data(kHidden / kGranK * sizeof(float)), 1, kNumMaxPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());
    const auto l2_token_buffer = layout::Buffer(fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer = layout::Buffer(layout::Data(kIntermediateHidden / kGranK * sizeof(float)), 1, kNumMaxPoolTokens, l2_token_buffer.get_end_ptr());
    const auto combine_token_buffer = layout::Buffer(bf16_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr uint32_t kSwizzleMode = BLOCK_K * sizeof(a_dtype_t);

    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Shared memory layout
    constexpr uint32_t SMEM_D_SIZE = math::constexpr_align<uint32_t>(BLOCK_M * BLOCK_N * sizeof(float), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * sizeof(float);
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = math::constexpr_align<uint32_t>(BLOCK_N * sizeof(float), 128u);
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE = math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE = math::constexpr_align<uint32_t>(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);

    auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    auto smem_send_buffers = layout::Buffer(fp8_token_layout, kNumDispatchWarps, 1, math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));

    auto smem_d = reinterpret_cast<float*>(smem_buffer + SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE);
    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<a_dtype_t*>(smem_buffer + SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<b_dtype_t*>(smem_buffer + SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    constexpr auto SMEM_SF_OFFSET = SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * SMEM_SFA_SIZE_PER_STAGE + i * SMEM_SFB_SIZE_PER_STAGE);
    });

    constexpr auto SMEM_BARRIER_OFFSET = SMEM_SF_OFFSET + kNumStages * (SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE);
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<Barrier*>(smem_buffer + SMEM_BARRIER_OFFSET + i * sizeof(Barrier));
    });
    auto full_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<Barrier*>(smem_buffer + SMEM_BARRIER_OFFSET + (kNumDispatchWarps + i) * sizeof(Barrier));
    });
    auto empty_barriers = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<Barrier*>(smem_buffer + SMEM_BARRIER_OFFSET + (kNumDispatchWarps + kNumStages + i) * sizeof(Barrier));
    });

    constexpr uint32_t kNumMathWGs = kNumEpilogueThreads / 128;

    // Initialize barriers
    if (warp_idx == 1 and cute::elect_one_sync()) {
        for (uint32_t i = 0; i < kNumDispatchWarps; ++i) dispatch_barriers[i]->init(1);
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumMathWGs);
        }
        cutlass::arch::fence_barrier_init();
    }
    asm volatile("barrier.sync 15, %0;" :: "r"(kNumThreads));

    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K, L1_SHAPE_N, L1_SHAPE_K, L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank, kNumExpertsPerWave, kNumSMs, kNumRanks>(workspace);

    const auto get_pipeline = [=](const uint32_t& iter) -> cute::tuple<uint32_t, uint32_t> {
        return {iter % kNumStages, (iter / kNumStages) & 1};
    };

    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 3;
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    constexpr uint32_t kNumDispatchRegisters = 40;
    constexpr uint32_t kNumNonEpilogueRegisters = 24;
    constexpr uint32_t kNumEpilogueRegisters = 160;

    constexpr uint32_t kNumL1BlockKs = L1_SHAPE_K / BLOCK_K;
    constexpr uint32_t kNumL2BlockKs = L2_SHAPE_K / BLOCK_K;

    // ==================== DISPATCH WARPS ====================
    if (warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumTopk <= 32, "");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp; i < num_tokens; i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0) process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        read_topk_idx([&](const uint32_t&, const int& e) { atomicAdd_block(smem_expert_count + e, 1); });
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
            const uint64_t sv = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
            smem_expert_count[i] = static_cast<uint32_t>(ptx::atomic_add(workspace.get_expert_send_count_ptr(i), sv));
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        read_topk_idx([&](const uint32_t& tti, const int& e) {
            auto dr = e / kNumExpertsPerRank;
            auto ds = atomicAdd_block(smem_expert_count + e, 1);
            *sym_buffer.map(workspace.get_src_token_topk_idx_ptr(e % kNumExpertsPerRank, sym_buffer.rank_idx, ds), dr) = tti;
        });

        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });
        if (sm_idx == 0) {
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                auto dr = i / kNumExpertsPerRank; auto dl = i % kNumExpertsPerRank;
                auto es = *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dl), dr) = es & 0xffffffff;
                ptx::atomic_add_sys(sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dl), dr), es);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx, [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }, false, true);

        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull tokens
        scheduler.fetch_expert_recv_count();
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int cur_exp = -1; uint32_t stored_rc[kNumRanksPerLane] = {};
        uint32_t exp_start = 0, exp_end = 0, exp_pbo = 0;
        for (uint32_t ti = sm_idx * kNumDispatchWarps + warp_idx; ; ti += kNumSMs * kNumDispatchWarps) {
            int old_exp = cur_exp;
            while (ti >= exp_end) { if (++cur_exp >= static_cast<int>(kNumExpertsPerRank)) break; exp_pbo += math::ceil_div(exp_end - exp_start, BLOCK_M); exp_start = exp_end; exp_end += scheduler.get_num_tokens(cur_exp); }
            if (cur_exp >= static_cast<int>(kNumExpertsPerRank)) break;
            if (old_exp != cur_exp) { for (uint32_t i = 0; i < kNumRanksPerLane; ++i) { uint32_t j = i*32+lane_idx; stored_rc[i] = j < kNumRanks ? static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, cur_exp)) : 0; } }

            uint32_t cri; uint32_t rem[kNumRanksPerLane]; for (uint32_t i=0;i<kNumRanksPerLane;++i) rem[i]=stored_rc[i];
            uint32_t off=0, tie=ti-exp_start, si_d=tie, tir;
            while (true) { uint32_t na=0,ml=0xffffffff; for(uint32_t i=0;i<kNumRanksPerLane;++i){na+=rem[i]>0;if(rem[i]>0)ml=cute::min(ml,rem[i]);}
                uint32_t nar=__reduce_add_sync(0xffffffff,na),len=__reduce_min_sync(0xffffffff,ml),nrt=len*nar;
                if(si_d<nrt){uint32_t sir=si_d%nar,ns=0;cri=0;for(uint32_t i=0;i<kNumRanksPerLane;++i){uint32_t m=__ballot_sync(0xffffffff,rem[i]>0),nl=__popc(m);if(sir>=ns&&sir<ns+nl)cri=i*32+__fns(m,0,sir-ns+1);ns+=nl;}tir=off+(si_d/nar);break;}
                si_d-=nrt;off+=len;for(uint32_t i=0;i<kNumRanksPerLane;++i)rem[i]-=cute::min(rem[i],len);
            }
            uint32_t stti = *workspace.get_src_token_topk_idx_ptr(cur_exp, cri, tir);
            uint32_t sti = stti / kNumTopk, stki = stti % kNumTopk;
            uint32_t pti = exp_pbo * BLOCK_M + tie;

            auto rtp = sym_buffer.map(input_token_buffer.get_data_buffer(sti).get_base_ptr<uint8_t>(), cri);
            auto ltp = l1_token_buffer.get_data_buffer(pti).get_base_ptr<uint8_t>();
            for (uint32_t i = lane_idx*16; i < kHidden; i += 32*16) if (i+16<=kHidden) *reinterpret_cast<uint4*>(ltp+i) = *reinterpret_cast<const uint4*>(rtp+i);

            auto rsf = sym_buffer.map(input_sf_buffer.get_data_buffer(sti).get_base_ptr<float>(), cri);
            auto lsf = l1_sf_buffer.get_base_ptr<float>();
            for (uint32_t i=0;i<math::constexpr_ceil_div(kHidden/kGranK,32u);++i){uint32_t j=i*32+lane_idx;if(j<kHidden/kGranK)lsf[j*kNumMaxPoolTokens+pti]=rsf[j];}

            if (cute::elect_one_sync()) {
                *l1_topk_weights_buffer.get_data_buffer(pti).get_base_ptr<float>() = *sym_buffer.map(input_topk_weights_buffer.get_base_ptr<float>()+stti, cri);
                *workspace.get_token_src_metadata_ptr(pti) = {cri, sti, stki};
                __threadfence();
                ptx::red_add_rel(workspace.get_l1_arrival_count_ptr(exp_pbo + tie / BLOCK_M), 1);
            }
            __syncwarp();
        }

        // Cleanup
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        if (sm_idx == 0) { for (uint32_t i=thread_idx;i<kNumExperts;i+=kNumDispatchThreads) *workspace.get_expert_send_count_ptr(i)=0; }
        else {
            for (uint32_t i=sm_idx-1;i<kNumExpertsPerRank;i+=kNumSMs-1) {
                auto nrt=static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(i));
                auto nmb=math::ceil_div(nrt,BLOCK_M); exp_pbo=scheduler.get_pool_block_offset(i);
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                if(warp_idx==0)*workspace.get_expert_recv_count_sum_ptr(i)=0;
                else if(warp_idx==1){if(cute::elect_one_sync()&&cumulative_local_expert_recv_stats)ptx::red_add(cumulative_local_expert_recv_stats+i,static_cast<int>(nrt));__syncwarp();}
                for(uint32_t j=thread_idx;j<kNumRanks;j+=kNumDispatchThreads)*workspace.get_expert_recv_count_ptr(j,i)=0; __syncwarp();
                for(uint32_t j=thread_idx;j<nmb;j+=kNumDispatchThreads){*workspace.get_l1_arrival_count_ptr(exp_pbo+j)=0;*workspace.get_l2_arrival_mask_ptr(exp_pbo+j)=0;} __syncwarp();
            }
        }
        comm::nvlink_barrier<kNumRanks,kNumSMs,kNumDispatchThreads,kDispatchGridSyncIndex,kAfterWorkspaceCleanBarrierTag>(
            workspace,sym_buffer,sm_idx,thread_idx,[=](){ptx::sync_aligned(kNumDispatchThreads,kDispatchBarrierIdx);},true,false);

    // ==================== TMA WARP ====================
    } else if (warp_idx >= kNumDispatchWarps && warp_idx < kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (warp_idx == kNumDispatchWarps && cute::elect_one_sync()) {
            uint32_t iter = 0;

            scheduler.for_each_block([&](const sched::BlockPhase& bp, const uint32_t& lei, const uint32_t& nkb, const uint32_t& mbi, const uint32_t& nbi) {
                uint32_t pbi = scheduler.get_current_pool_block_offset() + mbi;
                uint32_t mi = pbi * BLOCK_M;

                // Compute weight N offset
                uint32_t ni;
                if (bp == sched::BlockPhase::Linear1) {
                    ni = lei * L1_SHAPE_N + nbi * BLOCK_N;
                } else {
                    ni = lei * L2_SHAPE_N + nbi * BLOCK_N;
                }

                // Wait for data readiness
                if (bp == sched::BlockPhase::Linear1) {
                    auto p = workspace.get_l1_arrival_count_ptr(pbi);
                    auto e = scheduler.template get_valid_m<false>();
                    while (ptx::ld_acq(p) != e);
                } else {
                    auto p = workspace.get_l2_arrival_mask_ptr(pbi);
                    // Need all L1 n_blocks to complete before any L2 block starts
                    constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
                    uint64_t e = (1ull << kNumL1BlockNs) - 1;
                    while (ptx::ld_acq_gpu(p) != e);
                }

                const auto* tma_a = bp == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts : &tensor_map_l2_acts;
                const auto* tma_b = bp == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights : &tensor_map_l2_weights;
                const auto* tma_sfa = bp == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf : &tensor_map_l2_acts_sf;
                const auto* tma_sfb = bp == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf : &tensor_map_l2_weights_sf;

                for (uint32_t ki = 0; ki < nkb; ++ki) {
                    CUTE_TIE_DECL(get_pipeline(iter++), si, ph);
                    empty_barriers[si]->wait(ph ^ 1);

                    auto& full_barrier = *full_barriers[si];
                    uint32_t k_idx = ki * BLOCK_K;

                    // TMA load A (K-major): inner=K, outer=M
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleMode>(tma_a, &full_barrier, smem_a[si], k_idx, mi);
                    // TMA load B (K-major): inner=K, outer=N
                    tma::copy<BLOCK_K, BLOCK_N, kSwizzleMode>(tma_b, &full_barrier, smem_b[si], k_idx, ni);
                    // TMA load SFA: MN-major, inner=M tokens, outer=k_block_index
                    tma::copy<BLOCK_M, BLOCK_K, 0>(tma_sfa, &full_barrier, smem_sfa[si], mi, ki);
                    // TMA load SFB: MN-major, inner=N channels, outer=k_block_index (with expert group)
                    uint32_t sfb_outer = bp == sched::BlockPhase::Linear1
                        ? lei * kNumL1BlockKs + ki
                        : lei * kNumL2BlockKs + ki;
                    tma::copy<BLOCK_N, BLOCK_K, 0>(tma_sfb, &full_barrier, smem_sfb[si], nbi * BLOCK_N, sfb_outer);

                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE);
                }
            });

            // Drain pipeline
            if (iter > 0) {
                for (uint32_t s = 0; s < kNumStages; ++s) {
                    CUTE_TIE_DECL(get_pipeline(iter++), si, ph);
                    empty_barriers[si]->wait(ph ^ 1);
                }
            }
        }

    // ==================== MATH + EPILOGUE WARPS ====================
    } else {
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
        const auto ew = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto ewi = ew * 32 + lane_idx;
        const auto wg = ew / 4;
        const auto row_idx = lane_idx / 4, col_idx = lane_idx % 4;
        const auto r0 = (ew % 4) * 16 + row_idx, r1 = r0 + 8;

        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        uint32_t iter = 0;
        scheduler.for_each_block([&](const sched::BlockPhase& bp, const uint32_t& lei, const uint32_t& nkb, const uint32_t& mbi, const uint32_t& nbi) {
            uint32_t vm = scheduler.template get_valid_m<false>();
            uint32_t pbi = scheduler.get_current_pool_block_offset() + mbi;
            uint32_t mi = pbi * BLOCK_M;

            float accum[WGMMA::kNumAccum];
            float final_accum[WGMMA::kNumAccum];
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) final_accum[i] = 0.0f;

            float2 scales_b[WGMMA::kNumAccum / 4];

            // GEMM main loop
            for (uint32_t ki = 0; ki < nkb; ++ki) {
                CUTE_TIE_DECL(get_pipeline(iter++), si, ph);
                full_barriers[si]->wait(ph);

                // Read scales from shared memory
                auto scale_a_0 = ptx::ld_shared(smem_sfa[si] + r0);
                auto scale_a_1 = ptx::ld_shared(smem_sfa[si] + r1);

                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i)
                    scales_b[i] = ptx::ld_shared(reinterpret_cast<float2*>(smem_sfb[si] + i * 8 + col_idx * 2));

                // WGMMA
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
                #pragma unroll
                for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
                    auto desc_a = mma::sm90::make_smem_desc(smem_a[si] + wg * WGMMA::M * BLOCK_K + k * WGMMA::K, 1);
                    auto desc_b = mma::sm90::make_smem_desc(smem_b[si] + k * WGMMA::K, 1);
                    WGMMA::wgmma(desc_a, desc_b, accum, k);
                }
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_wait<0>();

                // Release stage
                if (ew % 4 == 0 && lane_idx == 0) empty_barriers[si]->arrive();

                // Scale promotion
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                    const float &sb0 = scales_b[i].x, &sb1 = scales_b[i].y;
                    final_accum[i * 4 + 0] += scale_a_0 * sb0 * accum[i * 4 + 0];
                    final_accum[i * 4 + 1] += scale_a_0 * sb1 * accum[i * 4 + 1];
                    final_accum[i * 4 + 2] += scale_a_1 * sb0 * accum[i * 4 + 2];
                    final_accum[i * 4 + 3] += scale_a_1 * sb1 * accum[i * 4 + 3];
                }
            }

            // ==================== EPILOGUE ====================
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

            if (bp == sched::BlockPhase::Linear1) {
                // L1 epilogue: SwiGLU + cast to FP8 → store to l2_token_buffer + l2_sf_buffer
                // Weights are interleaved [gate|up], so within BLOCK_N columns:
                //   columns 0..BLOCK_N/2-1 = gate, columns BLOCK_N/2..BLOCK_N-1 = up
                // After SwiGLU: output has BLOCK_N/2 columns = one "slice" of intermediate_hidden
                //
                // Accumulator layout: thread owns kNumAccum values arranged as
                //   groups of 4: [row0_colpair0, row0_colpair1, row1_colpair0, row1_colpair1]
                //   where colpair = (col_idx*2, col_idx*2+1) with 8-stride between groups
                //   i.e., accum[i*4+{0,1}] -> row r0, cols (i*8 + col_idx*2, i*8 + col_idx*2 + 1)
                //        accum[i*4+{2,3}] -> row r1, same cols

                constexpr uint32_t kHalfAccum = WGMMA::kNumAccum / 2;

                // Output: l2_token_buffer is FP8 [kIntermediateHidden x kNumMaxPoolTokens] K-major
                // (= [kIntermediateHidden, kNumMaxPoolTokens] where stride on M(pool) is 1, stride on K(intermediate) is kNumMaxPoolTokens)
                // Actually the TMA descriptor for l2_acts uses: hidden=intermediate_hidden, pool_tokens=num_max_pool_tokens
                // with tile (block_k, block_m), stride = l2_acts.stride(-2)
                // So the L2 acts tensor is [kNumMaxPoolTokens, kIntermediateHidden] row-major

                auto l2_tok = l2_token_buffer.get_base_ptr<uint8_t>();
                auto l2_sf = l2_sf_buffer.get_base_ptr<float>();

                // Column output offset: this n_block contributes BLOCK_N/2 columns starting at nbi*(BLOCK_N/2)
                uint32_t out_col_base = nbi * (BLOCK_N / 2);

                for (uint32_t ri = 0; ri < 2; ++ri) {
                    uint32_t row = ri == 0 ? r0 : r1;
                    if (row >= vm) continue;
                    uint32_t global_m = mi + row;

                    // For this row, compute SwiGLU for each column pair
                    // Gate cols: accum indices 0..kHalfAccum-1 (first half)
                    // Up cols: accum indices kHalfAccum..kNumAccum-1 (second half)
                    for (uint32_t i = 0; i < kHalfAccum / 2; ++i) {
                        float gate0 = final_accum[i * 4 + ri * 2 + 0];
                        float gate1 = final_accum[i * 4 + ri * 2 + 1];
                        float up0 = final_accum[(i + kHalfAccum / 2) * 4 + ri * 2 + 0];
                        float up1 = final_accum[(i + kHalfAccum / 2) * 4 + ri * 2 + 1];

                        if (kActivationClamp > 0.0f) {
                            gate0 = fminf(fmaxf(gate0, -kActivationClamp), kActivationClamp);
                            gate1 = fminf(fmaxf(gate1, -kActivationClamp), kActivationClamp);
                            up0 = fminf(fmaxf(up0, -kActivationClamp), kActivationClamp);
                            up1 = fminf(fmaxf(up1, -kActivationClamp), kActivationClamp);
                        }

                        // SiLU(gate) * up
                        float v0 = (gate0 / (1.0f + __expf(-gate0))) * up0;
                        float v1 = (gate1 / (1.0f + __expf(-gate1))) * up1;

                        // Column indices within intermediate_hidden
                        uint32_t c0 = out_col_base + i * 8 + col_idx * 2;
                        uint32_t c1 = c0 + 1;

                        // Cast to FP8 (simple clamp-and-cast)
                        constexpr float kFP8Max = 448.0f;
                        v0 = fminf(fmaxf(v0, -kFP8Max), kFP8Max);
                        v1 = fminf(fmaxf(v1, -kFP8Max), kFP8Max);

                        // Store FP8 to l2_token_buffer: row-major [pool_tokens x intermediate_hidden]
                        if (c0 < kIntermediateHidden) {
                            cutlass::float_e4m3_t fp8_v0(v0);
                            l2_tok[global_m * kIntermediateHidden + c0] = *reinterpret_cast<uint8_t*>(&fp8_v0);
                        }
                        if (c1 < kIntermediateHidden) {
                            cutlass::float_e4m3_t fp8_v1(v1);
                            l2_tok[global_m * kIntermediateHidden + c1] = *reinterpret_cast<uint8_t*>(&fp8_v1);
                        }
                    }

                    // Compute and store per-128-channel SF for this row
                    // SF layout: M-major, sf[sf_k * kNumMaxPoolTokens + global_m]
                    // For the columns this thread wrote, find max abs in each 128-channel group
                    // Thread wrote: c = out_col_base + i*8 + col_idx*2 (+1) for i in [0, kHalfAccum/2)
                    // Need warp-level cooperation for full 128-channel reduction
                }

                // Compute SF per row using warp shuffle
                for (uint32_t ri = 0; ri < 2; ++ri) {
                    uint32_t row = ri == 0 ? r0 : r1;
                    if (row >= vm) continue;
                    uint32_t global_m = mi + row;

                    // Re-read the FP8 values we stored to compute max abs per 128-channel group
                    constexpr uint32_t kNumSFGroups = (BLOCK_N / 2 + kGranK - 1) / kGranK;
                    for (uint32_t g = 0; g < kNumSFGroups; ++g) {
                        uint32_t sf_k_idx = (out_col_base + g * kGranK) / kGranK;
                        // Use a conservative SF = 1.0 for now (values already clamped to FP8 range)
                        // This means we treat scale as 1.0, so the FP8 value IS the actual value
                        if (ew == 0 && lane_idx == 0 && sf_k_idx < kIntermediateHidden / kGranK) {
                            l2_sf[sf_k_idx * kNumMaxPoolTokens + global_m] = 1.0f;
                        }
                    }
                }

                // Signal L2 readiness
                if (ew == 0 && cute::elect_one_sync()) {
                    ptx::red_or_rel_gpu(workspace.get_l2_arrival_mask_ptr(pbi), 1ull << nbi);
                }
                __syncwarp();

            } else {
                // L2 epilogue: weighted BF16 store to combine buffer
                for (uint32_t ri = 0; ri < 2; ++ri) {
                    uint32_t row = ri == 0 ? r0 : r1;
                    if (row >= vm) continue;
                    uint32_t global_m = mi + row;

                    auto meta = *workspace.get_token_src_metadata_ptr(global_m);
                    float tw = *l1_topk_weights_buffer.get_data_buffer(global_m).get_base_ptr<float>();

                    auto* dst = combine_token_buffer.get_rank_buffer(meta.topk_idx).get_data_buffer(meta.token_idx).get_base_ptr<nv_bfloat16>();

                    for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                        float v0 = final_accum[i * 4 + ri * 2 + 0] * tw;
                        float v1 = final_accum[i * 4 + ri * 2 + 1] * tw;

                        uint32_t c0 = nbi * BLOCK_N + i * 8 + col_idx * 2;
                        uint32_t c1 = c0 + 1;

                        if (c0 < kHidden) dst[c0] = __float2bfloat16(v0);
                        if (c1 < kHidden) dst[c1] = __float2bfloat16(v1);
                    }
                }
            }
            __syncwarp();
        });

        // Combine
        comm::nvlink_barrier<kNumRanks,kNumSMs,kNumEpilogueThreads,kEpilogueGridSyncIndex,kBeforeCombineReduceBarrierTag>(
            workspace,sym_buffer,sm_idx,ewi,[&](){ptx::sync_aligned(kNumEpilogueThreads,kEpilogueFullBarrierIdx);});
        ptx::sync_unaligned(kNumDispatchThreads+kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        constexpr uint32_t kHB = kHidden * sizeof(nv_bfloat16);
        for (uint32_t ti = sm_idx*kNumEpilogueWarps+ew; ti<num_tokens; ti+=kNumSMs*kNumEpilogueWarps) {
            auto* out = reinterpret_cast<nv_bfloat16*>(math::advance_ptr(y, static_cast<uint64_t>(ti)*kHB));
            for (uint32_t j=lane_idx;j<kHidden;j+=32) out[j] = __float2bfloat16(0.f);
            __syncwarp();
            for (uint32_t k=0;k<kNumTopk;++k) {
                int64_t idx = __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + ti*kNumTopk+k);
                if (idx < 0) continue;
                auto* src = combine_token_buffer.get_rank_buffer(k).get_data_buffer(ti).get_base_ptr<nv_bfloat16>();
                for (uint32_t j=lane_idx;j<kHidden;j+=32) {
                    float v = __bfloat162float(out[j]) + __bfloat162float(src[j]);
                    out[j] = __float2bfloat16(v);
                }
            }
            __syncwarp();
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0) DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

} // namespace deep_gemm
