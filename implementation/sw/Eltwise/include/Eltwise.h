// Elementwise row operators on Spatz: add, bias, scale, axpy, rope.
//
// Rows are dealt round-robin to the clusters. Two schedules, chosen by the configuration:
//   default (stage 1): per row the DM core loads the row and its second operand into L1, the
//          Spatz cores each process a slice, and the DM core stores the row back (two cluster
//          barriers per row, nothing overlaps).
//   ELT_PIPELINE (config pipeline = 1): while the Spatz cores process row j in place, the DM
//          core stores row j-1 and loads row j+1 (and its second operand), then waits for both;
//          one cluster barrier per row. The row is computed in place, so three row buffers are
//          needed: with two, the store of j-1 and the load of j+1 would share a buffer, and
//          bare_dma_wait_all cannot order two transfers in flight. The second operand is only
//          read, so two buffers suffice (bias: one, loaded once). pixel_shuffle (no compute)
//          always uses the default schedule: pipelined it was slower (17.6 vs 16.3 us on H1).
//
//   add:   y = x + z            (residual add, position-embedding add)
//   bias:  y = x + b            (b: one row of N, loaded once per cluster and broadcast)
//   scale: y = alpha x
//   axpy:  y = x + alpha z      (vfmacc, one rounding; the flow-matching Euler update)
//   rope:  per head of ELT_HEAD_DIM columns, with (c | s) the row's table entry (cos[dh/2] then
//          sin[dh/2], precomputed for the row's position): y1 = x1 c - x2 s, y2 = x2 c + x1 s
//          (HF rotate-half convention, as softhier-mlir sh_rope); Spatz cores split the heads.
//   pixel_shuffle: SmolVLM connector, one output row = the ELT_PIX_SCALE x ELT_PIX_SCALE patch block
//          of an ELT_GRID x ELT_GRID image, row-major: one 2D DMA (ELT_PIX_SCALE chunks of
//          ELT_PIX_SCALE consecutive patch rows) into L1, then the row is stored. No Spatz work.
//
// Scalars are static NaN-boxed constants loaded with "m" operands (see Activation.h); no
// vfmv.v.f (wrong in the GVSoC model) and none of the untimed vfwadd.wv / vfwsub.vf / vmv.*.

#ifndef _ELTWISE_H_
#define _ELTWISE_H_

#include "flex_runtime.h"
#include "elt.h"
#include "../../common/region.h"

#if defined(ELT_PIPELINE) && !defined(ELT_OP_PIXEL_SHUFFLE)
/* ------------------------------------------------------------ pipelined schedule */
#include "flex_runtime.h"
#include "flex_printf.h"
#include "flex_dma_pattern.h"
#include "elt.h"

#if !defined(ELT_FP16)
#error "Eltwise supports fp16 only"
#endif

typedef struct EltwiseInfo
{
    uint64_t        Input;
    uint64_t        Second;         /* z (add, axpy), b (bias), table (rope) */
    uint64_t        Output;
    uint32_t        num_rows;
    uint32_t        row_elems;
    uint32_t        row_bytes;
    uint32_t        second_bytes;   /* bytes of the second operand per row */
    uint32_t        start_token;
    uint32_t        num_local;      /* rows of this cluster: start_token + j * REGION_NUM_CLUSTER */
    uint32_t        L1_I[3];        /* row buffers, computed in place */
    uint32_t        L1_Z[2];        /* second operand buffers (bias: L1_Z[0] only) */
    uint32_t        L1_Area;        /* first free L1 address (scratch for the output check) */
    uint32_t        spatz_attached;
    uint32_t        spatz_sid;
} EltwiseInfo;

EltwiseInfo EltwiseAnalyze(
    uint32_t num_rows,
    uint32_t row_elems,
    uint64_t input_address,
    uint64_t second_address,
    uint64_t output_address)
{
    EltwiseInfo info;
    info.Input          = input_address;
    info.Second         = second_address;
    info.Output         = output_address;
    info.num_rows       = num_rows;
    info.row_elems      = row_elems;
    info.row_bytes      = row_elems * DATA_TYPE_BYTE;
#if defined(ELT_OP_ROPE)
    info.second_bytes   = ELT_HEAD_DIM * DATA_TYPE_BYTE;
#elif defined(ELT_OP_SCALE) || defined(ELT_OP_PIXEL_SHUFFLE)
    info.second_bytes   = 0;
#else
    info.second_bytes   = info.row_bytes;
#endif
    //row rank over the region R (sw/common/region.h; default the whole chip); outside R: no rows
    uint32_t rank       = region_row_rank();
    info.start_token    = REGION_ROW_START(rank, 1, num_rows);
    info.num_local      = info.start_token < num_rows
                          ? (num_rows - info.start_token - 1) / REGION_NUM_CLUSTER + 1 : 0;
    info.L1_I[0]        = local(0);
    info.L1_I[1]        = info.L1_I[0] + info.row_bytes;
    info.L1_I[2]        = info.L1_I[1] + info.row_bytes;
    info.L1_Z[0]        = info.L1_I[2] + info.row_bytes;
#if defined(ELT_OP_BIAS)
    info.L1_Z[1]        = info.L1_Z[0];                     /* one bias row, shared by all rows */
    info.L1_Area        = info.L1_Z[0] + info.row_bytes;
#else
    info.L1_Z[1]        = info.L1_Z[0] + info.second_bytes;
    info.L1_Area        = info.L1_Z[1] + info.second_bytes;
#endif

    /* static: a local initializer becomes a copy onto the stack (out-of-bound TCDM access, as in LayerNorm) */
    static const uint32_t check[ARCH_NUM_CORE_PER_CLUSTER] = ARCH_SPATZ_ATTACED_CHECK_LIST;
    static const uint32_t sid[ARCH_NUM_CORE_PER_CLUSTER]   = ARCH_SPATZ_ATTACED_SID_LIST;
    info.spatz_attached = check[flex_get_core_id()];
    info.spatz_sid      = sid[flex_get_core_id()];
    return info;
}

/* Two-operand ops on one slice of vlen elements (LMUL 8, strip-mined). */
static inline void vector_lib_binary(uint32_t x_addr, uint32_t z_addr, uint32_t vlen)
{
    uint32_t avl;
#if defined(ELT_OP_SCALE) || defined(ELT_OP_AXPY)
    static const uint64_t c_alpha = 0xffffffffffff0000ull | (uint64_t)ELT_ALPHA_H;
    asm volatile("fld fa5, %0" :: "m"(c_alpha) : "fa5");
#endif
    while (vlen > 0) {
        asm volatile("vsetvli %0, %1, e16, m8, ta, ma" : "=r"(avl) : "r"(vlen));
        asm volatile("vle16.v v8, (%0)" :: "r"(x_addr));                 // x
#if defined(ELT_OP_SCALE)
        asm volatile("vfmul.vf v8, v8, fa5");                            // alpha x
#else
        asm volatile("vle16.v v0, (%0)" :: "r"(z_addr));                 // z or b
#if defined(ELT_OP_AXPY)
        asm volatile("vfmacc.vf v8, fa5, v0");                           // x + alpha z
#else
        asm volatile("vfadd.vv v8, v8, v0");                             // x + z
#endif
#endif
        asm volatile("vse16.v v8, (%0)" :: "r"(x_addr));
        vlen   -= avl;
        x_addr += DATA_TYPE_BYTE * avl;
        z_addr += DATA_TYPE_BYTE * avl;
    }
}

#if defined(ELT_OP_ROPE)
/* RoPE on the heads h = sid, sid + spatz_num, ... of one row in place (LMUL 1: dh/2 <= 1024). */
static inline void vector_lib_rope(uint32_t row_addr, uint32_t table_addr, uint32_t sid, uint32_t num_heads)
{
    const uint32_t half = ELT_HEAD_DIM / 2;
    uint32_t avl;
    asm volatile("vsetvli %0, %1, e16, m1, ta, ma" : "=r"(avl) : "r"(half));
    asm volatile("vle16.v v2, (%0)" :: "r"(table_addr));                         // c
    asm volatile("vle16.v v3, (%0)" :: "r"(table_addr + half * DATA_TYPE_BYTE)); // s
    for (uint32_t h = sid; h < num_heads; h += ARCH_SPATZ_ATTACED_CORES) {
        uint32_t x1 = row_addr + h * ELT_HEAD_DIM * DATA_TYPE_BYTE;
        uint32_t x2 = x1 + half * DATA_TYPE_BYTE;
        asm volatile("vle16.v v4, (%0)" :: "r"(x1));
        asm volatile("vle16.v v5, (%0)" :: "r"(x2));
        asm volatile("vfmul.vv v6, v4, v2");    // x1 c
        asm volatile("vfmul.vv v7, v5, v3");    // x2 s
        asm volatile("vfsub.vv v6, v6, v7");    // y1 = x1 c - x2 s
        asm volatile("vfmul.vv v8, v5, v2");    // x2 c
        asm volatile("vfmul.vv v9, v4, v3");    // x1 s
        asm volatile("vfadd.vv v8, v8, v9");    // y2 = x2 c + x1 s
        asm volatile("vse16.v v6, (%0)" :: "r"(x1));
        asm volatile("vse16.v v8, (%0)" :: "r"(x2));
    }
}
#endif

/* DM core: start loading local row j (and its second operand) into buffer slots j % 3 / j % 2 */
static inline void elt_load_row(EltwiseInfo *info, uint32_t j)
{
    const uint32_t t   = info->start_token + j * REGION_NUM_CLUSTER;
    const uint32_t dst = info->L1_I[j % 3];
#if defined(ELT_OP_PIXEL_SHUFFLE)
    const uint32_t g     = ELT_GRID / ELT_PIX_SCALE;          /* output tokens per image side */
    const uint32_t d     = ELT_N_SIZE / (ELT_PIX_SCALE * ELT_PIX_SCALE);
    const uint32_t img   = t / (g * g), gr = (t % (g * g)) / g, gb = t % g;
    const uint64_t src   = info->Input + ((uint64_t)img * ELT_GRID * ELT_GRID
                           + (gr * ELT_PIX_SCALE) * ELT_GRID + gb * ELT_PIX_SCALE) * d * DATA_TYPE_BYTE;
    const uint32_t chunk = ELT_PIX_SCALE * d * DATA_TYPE_BYTE;  /* scale consecutive patches */
    flex_dma_async_2d(dst, src, chunk, chunk, ELT_GRID * d * DATA_TYPE_BYTE, ELT_PIX_SCALE);
#else
    flex_dma_async_1d(dst, info->Input + t * info->row_bytes, info->row_bytes);
#endif
#if defined(ELT_OP_ADD) || defined(ELT_OP_AXPY) || defined(ELT_OP_ROPE)
    flex_dma_async_1d(info->L1_Z[j % 2], info->Second + t * info->second_bytes, info->second_bytes);
#endif
}

/* DM core: start storing local row j from buffer slot j % 3 */
static inline void elt_store_row(EltwiseInfo *info, uint32_t j)
{
    const uint32_t t = info->start_token + j * REGION_NUM_CLUSTER;
    flex_dma_async_1d(info->Output + t * info->row_bytes, info->L1_I[j % 3], info->row_bytes);
}

void EltwiseRun(EltwiseInfo *info)
{
    const uint32_t n = info->num_local;     /* same on every core of a cluster: equal barrier counts */
    if (n == 0) return;

#if defined(ELT_OP_PIXEL_SHUFFLE)
    /* data movement only, no compute to hide: load then store each row, as in stage 1. The pipelined loop was
       slower here (17.6 us, and 17.8 us with store and load serialised, vs 16.3 us; cause not found). */
    if (flex_is_dm_core()) {
        for (uint32_t j = 0; j < n; j++) {
            elt_load_row(info, j);
            flex_dma_async_wait_all();
            flex_dma_async_1d(info->Output + (info->start_token + j * REGION_NUM_CLUSTER) * info->row_bytes,
                              info->L1_I[j % 3], info->row_bytes);
            flex_dma_async_wait_all();
        }
    }
    return;
#endif

    /* prologue: row 0, and the bias row (the same for every row) */
    if (flex_is_dm_core()) {
#if defined(ELT_OP_BIAS)
        flex_dma_async_1d(info->L1_Z[0], info->Second, info->row_bytes);
#endif
        elt_load_row(info, 0);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();

    for (uint32_t j = 0; j < n; j++)
    {
        /* DM: store j-1 and load j+1 while the Spatz cores compute j (three different row buffers) */
        if (flex_is_dm_core()) {
            if (j > 0)     elt_store_row(info, j - 1);
            if (j + 1 < n) elt_load_row(info, j + 1);
        }

        if (info->spatz_attached) {
            const uint32_t x = info->L1_I[j % 3];
#if defined(ELT_OP_PIXEL_SHUFFLE)
            (void)x;                /* data movement only */
#elif defined(ELT_OP_ROPE)
            vector_lib_rope(x, info->L1_Z[j % 2], info->spatz_sid, info->row_elems / ELT_HEAD_DIM);
#else
            uint32_t slice = info->row_elems / ARCH_SPATZ_ATTACED_CORES;
            uint32_t off   = info->spatz_sid * slice * DATA_TYPE_BYTE;
            vector_lib_binary(x + off, info->L1_Z[j % 2] + off, slice);
#endif
        }

        if (flex_is_dm_core()) flex_dma_async_wait_all();
        flex_intra_cluster_sync();
    }

    /* epilogue: the last row; main's global barrier after EltwiseRun waits for it (timed) */
    if (flex_is_dm_core()) {
        elt_store_row(info, n - 1);
        flex_dma_async_wait_all();
    }
}

#else
/* ------------------------------------------------------------ stage-1 schedule (kernel commit de53537, verbatim: the time depends on the code generated, so the struct is kept too) */
#include "flex_runtime.h"
#include "flex_printf.h"
#include "flex_dma_pattern.h"
#include "elt.h"

#if !defined(ELT_FP16)
#error "Eltwise supports fp16 only"
#endif

typedef struct EltwiseInfo
{
    uint64_t        Input;
    uint64_t        Second;         /* z (add, axpy), b (bias), table (rope) */
    uint64_t        Output;
    uint32_t        num_rows;
    uint32_t        row_elems;
    uint32_t        row_bytes;
    uint32_t        second_bytes;   /* bytes of the second operand per row */
    uint32_t        start_token;
    uint32_t        L1_I;
    uint32_t        L1_Z;
    uint32_t        L1_Area;
    uint32_t        spatz_attached;
    uint32_t        spatz_sid;
} EltwiseInfo;

EltwiseInfo EltwiseAnalyze(
    uint32_t num_rows,
    uint32_t row_elems,
    uint64_t input_address,
    uint64_t second_address,
    uint64_t output_address)
{
    EltwiseInfo info;
    info.Input          = input_address;
    info.Second         = second_address;
    info.Output         = output_address;
    info.num_rows       = num_rows;
    info.row_elems      = row_elems;
    info.row_bytes      = row_elems * DATA_TYPE_BYTE;
#if defined(ELT_OP_ROPE)
    info.second_bytes   = ELT_HEAD_DIM * DATA_TYPE_BYTE;
#elif defined(ELT_OP_SCALE) || defined(ELT_OP_PIXEL_SHUFFLE)
    info.second_bytes   = 0;
#else
    info.second_bytes   = info.row_bytes;
#endif
    //row rank over the region R (sw/common/region.h; default the whole chip); outside R: no rows
    uint32_t rank       = region_row_rank();
    info.start_token    = REGION_ROW_START(rank, 1, num_rows);
    info.L1_I           = local(0);
    info.L1_Z           = info.L1_I + info.row_bytes;
    info.L1_Area        = info.L1_Z + info.row_bytes;

    /* static: a local initializer becomes a copy onto the stack (out-of-bound TCDM access, as in LayerNorm) */
    static const uint32_t check[ARCH_NUM_CORE_PER_CLUSTER] = ARCH_SPATZ_ATTACED_CHECK_LIST;
    static const uint32_t sid[ARCH_NUM_CORE_PER_CLUSTER]   = ARCH_SPATZ_ATTACED_SID_LIST;
    info.spatz_attached = check[flex_get_core_id()];
    info.spatz_sid      = sid[flex_get_core_id()];
    return info;
}

/* Two-operand ops on one slice of vlen elements (LMUL 8, strip-mined). */
static inline void vector_lib_binary(uint32_t x_addr, uint32_t z_addr, uint32_t vlen)
{
    uint32_t avl;
#if defined(ELT_OP_SCALE) || defined(ELT_OP_AXPY)
    static const uint64_t c_alpha = 0xffffffffffff0000ull | (uint64_t)ELT_ALPHA_H;
    asm volatile("fld fa5, %0" :: "m"(c_alpha) : "fa5");
#endif
    while (vlen > 0) {
        asm volatile("vsetvli %0, %1, e16, m8, ta, ma" : "=r"(avl) : "r"(vlen));
        asm volatile("vle16.v v8, (%0)" :: "r"(x_addr));                 // x
#if defined(ELT_OP_SCALE)
        asm volatile("vfmul.vf v8, v8, fa5");                            // alpha x
#else
        asm volatile("vle16.v v0, (%0)" :: "r"(z_addr));                 // z or b
#if defined(ELT_OP_AXPY)
        asm volatile("vfmacc.vf v8, fa5, v0");                           // x + alpha z
#else
        asm volatile("vfadd.vv v8, v8, v0");                             // x + z
#endif
#endif
        asm volatile("vse16.v v8, (%0)" :: "r"(x_addr));
        vlen   -= avl;
        x_addr += DATA_TYPE_BYTE * avl;
        z_addr += DATA_TYPE_BYTE * avl;
    }
}

#if defined(ELT_OP_ROPE)
/* RoPE on the heads h = sid, sid + spatz_num, ... of one row in place (LMUL 1: dh/2 <= 1024). */
static inline void vector_lib_rope(uint32_t row_addr, uint32_t table_addr, uint32_t sid, uint32_t num_heads)
{
    const uint32_t half = ELT_HEAD_DIM / 2;
    uint32_t avl;
    asm volatile("vsetvli %0, %1, e16, m1, ta, ma" : "=r"(avl) : "r"(half));
    asm volatile("vle16.v v2, (%0)" :: "r"(table_addr));                         // c
    asm volatile("vle16.v v3, (%0)" :: "r"(table_addr + half * DATA_TYPE_BYTE)); // s
    for (uint32_t h = sid; h < num_heads; h += ARCH_SPATZ_ATTACED_CORES) {
        uint32_t x1 = row_addr + h * ELT_HEAD_DIM * DATA_TYPE_BYTE;
        uint32_t x2 = x1 + half * DATA_TYPE_BYTE;
        asm volatile("vle16.v v4, (%0)" :: "r"(x1));
        asm volatile("vle16.v v5, (%0)" :: "r"(x2));
        asm volatile("vfmul.vv v6, v4, v2");    // x1 c
        asm volatile("vfmul.vv v7, v5, v3");    // x2 s
        asm volatile("vfsub.vv v6, v6, v7");    // y1 = x1 c - x2 s
        asm volatile("vfmul.vv v8, v5, v2");    // x2 c
        asm volatile("vfmul.vv v9, v4, v3");    // x1 s
        asm volatile("vfadd.vv v8, v8, v9");    // y2 = x2 c + x1 s
        asm volatile("vse16.v v6, (%0)" :: "r"(x1));
        asm volatile("vse16.v v8, (%0)" :: "r"(x2));
    }
}
#endif

void EltwiseRun(EltwiseInfo *info)
{
#if defined(ELT_OP_BIAS)
    /* the bias row is the same for every row: load it once */
    if (flex_is_dm_core()) {
        flex_dma_async_1d(info->L1_Z, info->Second, info->row_bytes);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
#endif
    while (info->start_token < info->num_rows)
    {
        if (flex_is_dm_core()) {
#if defined(ELT_OP_PIXEL_SHUFFLE)
            {
                const uint32_t g     = ELT_GRID / ELT_PIX_SCALE;          /* output tokens per image side */
                const uint32_t d     = ELT_N_SIZE / (ELT_PIX_SCALE * ELT_PIX_SCALE);
                const uint32_t t     = info->start_token;
                const uint32_t img   = t / (g * g), gr = (t % (g * g)) / g, gb = t % g;
                const uint64_t src   = info->Input + ((uint64_t)img * ELT_GRID * ELT_GRID
                                       + (gr * ELT_PIX_SCALE) * ELT_GRID + gb * ELT_PIX_SCALE) * d * DATA_TYPE_BYTE;
                const uint32_t chunk = ELT_PIX_SCALE * d * DATA_TYPE_BYTE;  /* scale consecutive patches */
                flex_dma_async_2d(info->L1_I, src, chunk, chunk, ELT_GRID * d * DATA_TYPE_BYTE, ELT_PIX_SCALE);
            }
#else
            flex_dma_async_1d(info->L1_I, info->Input + info->start_token * info->row_bytes, info->row_bytes);
#endif
#if defined(ELT_OP_ADD) || defined(ELT_OP_AXPY) || defined(ELT_OP_ROPE)
            flex_dma_async_1d(info->L1_Z, info->Second + info->start_token * info->second_bytes, info->second_bytes);
#endif
            flex_dma_async_wait_all();
        }
        flex_intra_cluster_sync();

        if (info->spatz_attached) {
#if defined(ELT_OP_PIXEL_SHUFFLE)
            /* data movement only */
#elif defined(ELT_OP_ROPE)
            vector_lib_rope(info->L1_I, info->L1_Z, info->spatz_sid, info->row_elems / ELT_HEAD_DIM);
#else
            uint32_t slice = info->row_elems / ARCH_SPATZ_ATTACED_CORES;
            uint32_t off   = info->spatz_sid * slice * DATA_TYPE_BYTE;
            vector_lib_binary(info->L1_I + off, info->L1_Z + off, slice);
#endif
        }
        flex_intra_cluster_sync();

        if (flex_is_dm_core()) {
            flex_dma_async_1d(info->Output + info->start_token * info->row_bytes, info->L1_I, info->row_bytes);
            flex_dma_async_wait_all();
        }
        info->start_token += REGION_NUM_CLUSTER;
    }
}
#endif /* ELT_PIPELINE */

#endif
