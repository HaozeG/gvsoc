// Rotary position embedding on Spatz, ported from upstream GVSoC soft_hier_je 4610405
// (implementation/sw/RoPE/include/RoPE.h, author Chi Zhang, ETH Zurich) for the stage-1 deployment plan.
//
// One token per cluster at a time (token stride = number of clusters). The token's ROPE_N_SIZE values are
// rotated in interleaved pairs (2j, 2j+1) with the position's (cos, sin) table entry j:
//   o[2j] = a c - b s,  o[2j+1] = a s + b c      (a = i[2j], b = i[2j+1])
// View mode (ROPE_VIEW_ENABLE): the data is head-major, (N / VIEW_N heads, M rows, VIEW_N), as attention reads it;
// a token is gathered from every head with a 2D DMA (stride M * VIEW_N) and scattered back the same way.
// The Spatz cores split each token evenly (pairs never straddle: N / cores is even).
//
// Change from upstream (stage-1, recorded): the vector strip loop advanced the input and output pointers by avl
// elements while each strip covers avl pairs (2 * avl elements); they now advance by 2 * avl. Upstream's result
// is the same whenever a core's half-token fits in one strip (all stage-1 shapes). The Spatz core lists are read
// from static const tables (see RoPEAnaylze), as in Eltwise.h.
#ifndef _ROPE_H_
#define _ROPE_H_

#include "flex_runtime.h"
#include "flex_printf.h"
#include "flex_dma_pattern.h"
#include "flex_libfp16.h"
#include "rope.h"
#include "../../common/region.h"

typedef struct RoPEInfo
{
    uint64_t        input_address;
    uint64_t        output_address;
    uint64_t        costab_address;
    uint64_t        sintab_address;
    uint64_t        position_address;
    uint32_t        num_total_token;
    uint32_t        token_embedded_length;
    uint32_t        start_token;
    uint32_t        L1_I;
    uint32_t        L1_C;
    uint32_t        L1_S;
    uint32_t        L1_P;
    uint32_t        L1_Area;
    uint32_t        L1_I_size;
    uint32_t        L1_CS_size;

    uint32_t        spatz_attached;
    uint32_t        spatz_sid;
    uint32_t        L1SP_I;
    uint32_t        L1SP_C;
    uint32_t        L1SP_S;
} RoPEInfo;

RoPEInfo RoPEAnaylze(
    uint32_t num_total_token,
    uint32_t token_embedded_length,
    uint64_t input_address,
    uint64_t output_address,
    uint64_t costab_address,
    uint64_t sintab_address,
    uint64_t position_address)
{
    RoPEInfo info;
    info.input_address          = input_address;
    info.output_address         = output_address;
    info.costab_address         = costab_address;
    info.sintab_address         = sintab_address;
    info.position_address       = position_address;
    info.token_embedded_length  = token_embedded_length;
    info.num_total_token        = num_total_token;
    //row rank over the region R (sw/common/region.h; default the whole chip); outside R: no rows
    uint32_t rank               = region_row_rank();
    info.start_token            = REGION_ROW_START(rank, 1, num_total_token);
    info.L1_I_size              = DATA_TYPE_BYTE * token_embedded_length;
    info.L1_CS_size             = DATA_TYPE_BYTE * (token_embedded_length / 2);
    info.L1_I                   = local(0);
    info.L1_C                   = info.L1_I + info.L1_I_size;
    info.L1_S                   = info.L1_C + info.L1_CS_size;
    info.L1_P                   = info.L1_S + info.L1_CS_size;
    info.L1_Area                = info.L1_P + 8;

    // static const (as Eltwise.h): a local array initialised from these lists is copied by gcc -O3 with vle32 from
    // .rodata in L3, which the Spatz VLSU has no port to (simulator segfault in Vlsu::handle_pending_io_access)
    static const uint32_t check[ARCH_NUM_CORE_PER_CLUSTER] = ARCH_SPATZ_ATTACED_CHECK_LIST;
    static const uint32_t sid[ARCH_NUM_CORE_PER_CLUSTER]   = ARCH_SPATZ_ATTACED_SID_LIST;
    info.spatz_attached         = check[flex_get_core_id()];
    info.spatz_sid              = sid[flex_get_core_id()];
    info.L1SP_I                 = info.L1_I + info.spatz_sid * (info.L1_I_size  / ARCH_SPATZ_ATTACED_CORES);
    info.L1SP_C                 = info.L1_C + info.spatz_sid * (info.L1_CS_size / ARCH_SPATZ_ATTACED_CORES);
    info.L1SP_S                 = info.L1_S + info.spatz_sid * (info.L1_CS_size / ARCH_SPATZ_ATTACED_CORES);
    return info;
}

static inline void vector_lib_rope(uint32_t i_addr, uint32_t o_addr, uint32_t c_addr, uint32_t s_addr,
                                   uint32_t vlen_whole)
{
    uint32_t avl;
    uint32_t vlen = vlen_whole / 2;           // pairs
    while (vlen > 0) {
        asm volatile("vsetvli %0, %1, e" XSTR(DATA_TYPE_WIDTH) ", m4, ta, ma" : "=r"(avl) : "r"(vlen));
        asm volatile("vlse" XSTR(DATA_TYPE_WIDTH) ".v v0,  (%0), %1" ::"r"(i_addr), "r"(DATA_TYPE_BYTE * 2));
        asm volatile("vlse" XSTR(DATA_TYPE_WIDTH) ".v v4,  (%0), %1" ::"r"(i_addr + DATA_TYPE_BYTE), "r"(DATA_TYPE_BYTE * 2));
        asm volatile("vle" XSTR(DATA_TYPE_WIDTH) ".v  v8,  (%0)" ::"r"(c_addr));
        asm volatile("vle" XSTR(DATA_TYPE_WIDTH) ".v  v12, (%0)" ::"r"(s_addr));
        asm volatile("vfmul.vv v16, v0, v8");    // a c
        asm volatile("vfmul.vv v20, v4, v8");    // b c
        asm volatile("vfmul.vv v24, v0, v12");   // a s
        asm volatile("vfmul.vv v28, v4, v12");   // b s
        asm volatile("vfsub.vv v0,  v16, v28");  // a c - b s
        asm volatile("vfadd.vv v4,  v24, v20");  // a s + b c
        asm volatile("vsse" XSTR(DATA_TYPE_WIDTH) ".v v0,  (%0), %1" ::"r"(o_addr), "r"(DATA_TYPE_BYTE * 2));
        asm volatile("vsse" XSTR(DATA_TYPE_WIDTH) ".v v4,  (%0), %1" ::"r"(o_addr + DATA_TYPE_BYTE), "r"(DATA_TYPE_BYTE * 2));
        vlen   -= avl;
        i_addr += DATA_TYPE_BYTE * avl * 2;      // upstream: avl (see header comment)
        o_addr += DATA_TYPE_BYTE * avl * 2;
        c_addr += DATA_TYPE_BYTE * avl;
        s_addr += DATA_TYPE_BYTE * avl;
    }
}

void RoPERun(RoPEInfo *info)
{
    volatile uint32_t *position_ptr = (uint32_t *)info->L1_P;
    while (info->start_token < info->num_total_token)
    {
        if (flex_is_dm_core())
        {
#if ROPE_VIEW_ENABLE == 1
            flex_dma_async_2d(
                info->L1_I,
                info->input_address + info->start_token * ROPE_VIEW_N * DATA_TYPE_BYTE,
                ROPE_VIEW_N * DATA_TYPE_BYTE,
                ROPE_VIEW_N * DATA_TYPE_BYTE,
                info->num_total_token * ROPE_VIEW_N * DATA_TYPE_BYTE,
                info->token_embedded_length / ROPE_VIEW_N);
#else
            flex_dma_async_1d(info->L1_I, info->input_address + info->start_token * info->L1_I_size,
                              info->L1_I_size);
#endif
            flex_dma_async_1d(info->L1_P, info->position_address + info->start_token * sizeof(uint32_t),
                              sizeof(uint32_t));
            flex_dma_async_wait_all();
            uint32_t position = *position_ptr;
            flex_dma_async_1d(info->L1_C, info->costab_address + position * info->L1_CS_size, info->L1_CS_size);
            flex_dma_async_1d(info->L1_S, info->sintab_address + position * info->L1_CS_size, info->L1_CS_size);
            flex_dma_async_wait_all();
        }
        flex_intra_cluster_sync();

        if (info->spatz_attached)
        {
            vector_lib_rope(info->L1SP_I, info->L1SP_I, info->L1SP_C, info->L1SP_S,
                            info->token_embedded_length / ARCH_SPATZ_ATTACED_CORES);
        }
        flex_intra_cluster_sync();

        if (flex_is_dm_core())
        {
#if ROPE_VIEW_ENABLE == 1
            flex_dma_async_2d(
                info->output_address + info->start_token * ROPE_VIEW_N * DATA_TYPE_BYTE,
                info->L1_I,
                ROPE_VIEW_N * DATA_TYPE_BYTE,
                info->num_total_token * ROPE_VIEW_N * DATA_TYPE_BYTE,
                ROPE_VIEW_N * DATA_TYPE_BYTE,
                info->token_embedded_length / ROPE_VIEW_N);
#else
            flex_dma_async_1d(info->output_address + info->start_token * info->L1_I_size, info->L1_I,
                              info->L1_I_size);
#endif
            flex_dma_async_wait_all();
        }
        info->start_token += REGION_NUM_CLUSTER;
    }
}

#endif
