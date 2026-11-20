// Copyright 2025 ETH Zurich and 
// University of Bologna

// Solderpad Hardware License
// Version 0.51, see LICENSE for details.

// SPDX-License-Identifier: SHL-0.51

// Author: Chi Zhang <chizhang@iis.ee.ethz.ch>, ETH Zurich
// Date: 1.Oct.2025

#include "flex_runtime.h"
#include "flex_dump.h"
#include "gemm.h"
#include "preload.h"
#include "SummaGEMM.h"
#include "../common/fp16_check.h"

int main()
{
    uint32_t eoc_val = 0;
    flex_barrier_xy_init();
    flex_global_barrier_xy();
    /**************************************/
    /*  Program Execution Region -- Start */
    /**************************************/

    SummaGEMMInfo info = SummaGEMMAnaylze(
        X_ADDR/*X_address*/,
        W_ADDR/*W_address*/,
        Z_EADDR/*Z_address*/,
        GEMM_M_SIZE/*M_size*/,
        GEMM_N_SIZE/*N_size*/,
        GEMM_K_SIZE/*K_size*/, /*shared dimension*/
        GEMM_M_TILE/*M_tile*/,
        GEMM_N_TILE/*N_tile*/,
        GEMM_K_TILE/*K_tile*/,
        GEMM_SUMMA_SCALE_X/*group_x*/,
        GEMM_SUMMA_SCALE_Y/*group_y*/,
        GEMM_SUMMA_GROUP_NUMBER/*num_group*/,
        GEMM_SUMMA_GROUP_REDUCE/*group_reduction*/,
        GEMM_SUMMA_GROUP_SPLITK/*group_splitK*/,
        GEMM_SUMMA_GROUP_SPLITN/*group_splitN*/,
        GEMM_SUMMA_GROUP_GAP_X/*X_address_group_gap*/,
        GEMM_SUMMA_GROUP_GAP_W/*W_address_group_gap*/,
        GEMM_SUMMA_GROUP_GAP_Z/*Z_address_group_gap*/);
    flex_global_barrier_xy();

    //execute SUMMA GEMM
    if (flex_get_core_id() == 0 && flex_get_cluster_id() == 0) flex_timer_start();
    flex_global_barrier_xy();
    SummaGEMMRun(&info);
    flex_global_barrier_xy();  // stop the timer when the slowest cluster is done, not cluster 0
    if (flex_get_core_id() == 0 && flex_get_cluster_id() == 0) flex_timer_end();
    flex_global_barrier_xy();

    // Output check after the timed region: unpadded m_valid x n_valid region of Z, row stride n_size.
#ifdef GEMM_CHECK_ABS_TOL
    // structural check (splitK): absolute tolerance only, see gemm_config.py
    eoc_val = fp16_check_rows_strided_abs(Z_EADDR, Z_GADDR, GEMM_M_VALID, GEMM_N_VALID, GEMM_N_SIZE,
                                          0, GEMM_CHECK_ABS_TOL, local(0));
#else
    eoc_val = fp16_check_rows_strided(Z_EADDR, Z_GADDR, GEMM_M_VALID, GEMM_N_VALID, GEMM_N_SIZE,
                                      GEMM_CHECK_TOL_ULP, local(0));
#endif
    flex_global_barrier_xy();

    /**************************************/
    /*  Program Execution Region -- Stop  */
    /**************************************/
    flex_global_barrier_xy();
    flex_eoc(eoc_val);
    return 0;
}