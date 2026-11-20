// Copyright 2025 ETH Zurich and 
// University of Bologna

// Solderpad Hardware License
// Version 0.51, see LICENSE for details.

// SPDX-License-Identifier: SHL-0.51

// Author: Chi Zhang <chizhang@iis.ee.ethz.ch>, ETH Zurich
// Date: 1.Oct.2025

#include "flex_runtime.h"
#include "attn.h"
#include "preload.h"
#include "FlatAttention.h"
#include "../common/fp16_check.h"

// Output check against scripts/kernels/attn_preload.py: float64 softmax(Q K^T / sqrt(d)) V rounded to fp16.
// The kernel computes in fp16 (RedMulE, Spatz vfexp and custom row reductions, online softmax), so the check
// uses an absolute tolerance; the measured worst error is reported with each result (max_ulp, bad count).
#ifndef ATTN_CHECK_ABS_TOL
#define ATTN_CHECK_ABS_TOL (0.02f)
#endif

int main()
{
    uint32_t eoc_val = 0;
    flex_barrier_xy_init();
    flex_global_barrier_xy();
    /**************************************/
    /*  Program Execution Region -- Start */
    /**************************************/

    flat_attention(
        ATTN_KV_SEQUENCE_LENGTH/*kv_sequence_length*/,
        ATTN_Q_SEQUENCE_LENGTH/*q_sequence_length*/,
        ATTN_SPECULATIVE_LENGTH/*speculative_length*/,
        ATTN_HEAD_DIMEMSION/*head_dimemsion*/,
        ATTN_NUM_HEAD/*num_head*/,
        ATTN_NUM_HEAD_GROUP/*num_head_group*/,
        ATTN_BATCH_SIZE/*batch_size*/,
        ATTN_FLATTEN_SCALE_X/*flatten_scale_x*/,
        ATTN_FLATTEN_SCALE_Y/*flatten_scale_y*/,
        ATTN_FLATTEN_SHAPE_X/*flatten_shape_x*/,
        ATTN_FLATTEN_SHAPE_Y/*flatten_shape_y*/,
        Q_ADDR/*Q_base_address*/,
        K_ADDR/*K_base_address*/,
        V_ADDR/*V_base_address*/,
        O_EADDR/*O_base_address*/,
        O_GADDR/*O_golden_base_address*/,
        ATTN_FLATTEN_ASYNC/*async_enable*/,
        0/*dump_enable*/);

    flex_global_barrier_xy();
    //check output (outside the timed region): every (head, row) of O, d elements each
    eoc_val = fp16_check_rows_strided_abs(O_EADDR, O_GADDR,
        ATTN_BATCH_SIZE * ATTN_NUM_HEAD_GROUP * ATTN_Q_SEQUENCE_LENGTH * ATTN_SPECULATIVE_LENGTH * (ATTN_NUM_HEAD / ATTN_NUM_HEAD_GROUP),
        ATTN_HEAD_DIMEMSION, ATTN_HEAD_DIMEMSION, 0, ATTN_CHECK_ABS_TOL, local(0));
    flex_global_barrier_xy();

    /**************************************/
    /*  Program Execution Region -- Stop  */
    /**************************************/
    flex_global_barrier_xy();
    flex_eoc(eoc_val);
    return 0;
}