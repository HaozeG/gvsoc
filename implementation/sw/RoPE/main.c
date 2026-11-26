// RoPE driver: ported from upstream GVSoC soft_hier_je 4610405 (implementation/sw/RoPE/main.c, Chi Zhang, ETH
// Zurich); the dump is replaced by the on-chip output check our other kernels use, after the timed region.

#include "flex_runtime.h"
#include "flex_dump.h"
#include "rope.h"
#include "preload.h"
#include "RoPE.h"
#include "../common/fp16_check.h"

#ifndef ROPE_CHECK_TOL_ULP
#define ROPE_CHECK_TOL_ULP 0
#endif

int main()
{
    uint32_t eoc_val = 0;
    flex_barrier_xy_init();
    flex_global_barrier_xy();

    RoPEInfo info = RoPEAnaylze(
        ROPE_M_SIZE/*num_total_token*/,
        ROPE_N_SIZE/*token_embedded_length*/,
        I_ADDR/*input_address*/,
        O_EADDR/*output_address*/,
        C_ADDR/*costab_address*/,
        S_ADDR/*sintab_address*/,
        P_ADDR/*position_address*/);
    flex_global_barrier_xy();

    if (flex_get_core_id() == 0 && flex_get_cluster_id() == 0) flex_timer_start();
    flex_global_barrier_xy();
    RoPERun(&info);
    flex_global_barrier_xy();  // stop the timer when the slowest cluster is done
    if (flex_get_core_id() == 0 && flex_get_cluster_id() == 0) flex_timer_end();
    flex_global_barrier_xy();

    // output (M x N values, in whatever layout the preload wrote) against the fp16 replay golden
#if defined(ROPE_FP16)
    eoc_val = fp16_check_rows(O_EADDR, O_GADDR, ROPE_M_SIZE, ROPE_N_SIZE, ROPE_CHECK_TOL_ULP, info.L1_Area);
    flex_global_barrier_xy();
#endif

    flex_global_barrier_xy();
    flex_eoc(eoc_val);
    return 0;
}
