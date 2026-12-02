// Region of the cluster mesh a kernel runs on: R = (REGION_X0, REGION_Y0, REGION_RX, REGION_RY), the clusters
// REGION_X0 <= x < REGION_X0 + REGION_RX, REGION_Y0 <= y < REGION_Y0 + REGION_RY. Clusters outside R do no work
// (they still take part in the chip-wide flex_global_barrier_xy() calls, and cluster 0 keeps the timer).
//
// The defines come from the kernel configuration header (scripts/utils/kernel_configuration.py region_appendix);
// a missing one means the whole chip on that axis, so configurations without region fields build as before.
// Include this header after the kernel configuration header. The group helpers need flex_group_barrier.h, so
// include that first where groups are used (SummaGEMM, FlatAttention).
//
// Constraints (compile-time checked): sides are powers of two, the region lies inside the chip, and the origin is
// a multiple of the side on each axis. The last one keeps every power-of-two group inside R on an aligned
// coordinate block, which the FlooNoC multicast / reduction / wakeup bit masks need (floonoc_router.cpp
// check_target: a set mask bit means "same bit as the source").
// See implementation/REGION.md.

#ifndef _SHVLA_REGION_H_
#define _SHVLA_REGION_H_

#include "flex_runtime.h"

#ifndef REGION_X0
#define REGION_X0 0
#endif
#ifndef REGION_Y0
#define REGION_Y0 0
#endif
#ifndef REGION_RX
#define REGION_RX ARCH_NUM_CLUSTER_X
#endif
#ifndef REGION_RY
#define REGION_RY ARCH_NUM_CLUSTER_Y
#endif
#define REGION_NUM_CLUSTER (REGION_RX * REGION_RY)

#if (REGION_RX < 1) || (REGION_RY < 1) || ((REGION_RX & (REGION_RX - 1)) != 0) || ((REGION_RY & (REGION_RY - 1)) != 0)
#error "region sides REGION_RX, REGION_RY must be powers of two"
#endif
#if (REGION_X0 + REGION_RX > ARCH_NUM_CLUSTER_X) || (REGION_Y0 + REGION_RY > ARCH_NUM_CLUSTER_Y)
#error "region must lie inside the cluster mesh"
#endif
#if ((REGION_X0 % REGION_RX) != 0) || ((REGION_Y0 % REGION_RY) != 0)
#error "region origin must be a multiple of the region side on each axis (aligned bit-mask multicast)"
#endif

// 1 if the cluster at pos lies in R
static inline uint32_t region_contains(FlexPosition pos)
{
    return (pos.x >= REGION_X0) && (pos.x < REGION_X0 + REGION_RX) &&
           (pos.y >= REGION_Y0) && (pos.y < REGION_Y0 + REGION_RY);
}

// region-relative position (x - x0, y - y0); meaningful only inside R
static inline FlexPosition region_rel_pos(FlexPosition pos)
{
    FlexPosition rel;
    rel.x = pos.x - REGION_X0;
    rel.y = pos.y - REGION_Y0;
    return rel;
}

// 1 when R is the whole chip (the default): the helpers below then compile to the stage-1 code exactly, since the
// generated code (register allocation, code size and placement) moves the simulated time.
#define REGION_IS_CHIP ((REGION_X0 == 0) && (REGION_Y0 == 0) && (REGION_RX == ARCH_NUM_CLUSTER_X) && (REGION_RY == ARCH_NUM_CLUSTER_Y))

// Row kernels: this cluster's rank in the row order ((x' + y') % Rx) * Ry + y' on region-relative (x', y'); a
// cluster takes rows rank, rank + REGION_NUM_CLUSTER, ... Returns REGION_NUM_CLUSTER (no valid rank) outside R.
// At the default region this is the stage-1 rank ((x + y) % X) * Y + y.
static inline uint32_t region_row_rank(void)
{
    FlexPosition pos = get_pos(flex_get_cluster_id());
#if REGION_IS_CHIP
    return ((pos.x + pos.y) % ARCH_NUM_CLUSTER_X) * ARCH_NUM_CLUSTER_Y + pos.y;
#else
    if (!region_contains(pos)) return REGION_NUM_CLUSTER;
    FlexPosition rel = region_rel_pos(pos);
    return ((rel.x + rel.y) % REGION_RX) * REGION_RY + rel.y;
#endif
}

// First row (or first block of `mul` rows) of this cluster: rank * mul, or `none` (the row count: no work) outside
// R. At the default region every cluster has a rank, so no test is compiled.
#if REGION_IS_CHIP
#define REGION_ROW_START(rank, mul, none) ((rank) * (mul))
#else
#define REGION_ROW_START(rank, mul, none) (((rank) < REGION_NUM_CLUSTER) ? (rank) * (mul) : (none))
#endif

#ifdef _FLEX_GROUP_BARRIER_H_
// Group grid over R: the SDK grid (sync points, wakeup masks, group bounds: unchanged, since groups inside an
// aligned R sit on the same aligned blocks as on the whole chip), then group ids numbered row-major over R
// (grid_x_num = Rx / gx, grid_y_num = Ry / gy, id from the region-relative position). Clusters outside R get
// this_grid_id = 0xFFFFFFFF and *in_region = 0. A group larger than R gives valid_grid = 0.
// region_group_init(dst, gx, gy, &in_region) assigns the grid to dst (a GridSyncGroupInfo lvalue) and fixes it in
// place. No struct is returned or copied: a struct copy compiles into a vector (Spatz) copy on the stack, which
// Spatz cannot reach (the simulator crashes; see the LayerNorm / Eltwise notes on static initializers).
// At the default region this is `dst = grid_sync_group_init(gx, gy)` itself (same ids, same code).
#if REGION_IS_CHIP
#define region_group_init(dst, grid_x_dim, grid_y_dim, in_region) \
    ((dst) = grid_sync_group_init((grid_x_dim), (grid_y_dim)), *(in_region) = 1)
#else
#define region_group_init(dst, grid_x_dim, grid_y_dim, in_region) \
    ((dst) = grid_sync_group_init((grid_x_dim), (grid_y_dim)), region_group_fix(&(dst), (in_region)))
static inline void region_group_fix(GridSyncGroupInfo * info, uint32_t * in_region)
{
    uint32_t grid_x_dim = info->grid_x_dim;
    uint32_t grid_y_dim = info->grid_y_dim;
    FlexPosition pos = get_pos(flex_get_cluster_id());
    *in_region = region_contains(pos);
    if (info->valid_grid == 0) return;
    if (grid_x_dim > REGION_RX || grid_y_dim > REGION_RY)
    {
        info->valid_grid = 0;
        *in_region = 0;
        return;
    }
    info->grid_x_num = REGION_RX / grid_x_dim;
    info->grid_y_num = REGION_RY / grid_y_dim;
    if (*in_region)
    {
        FlexPosition rel = region_rel_pos(pos);
        info->this_grid_id_x = rel.x / grid_x_dim;
        info->this_grid_id_y = rel.y / grid_y_dim;
        info->this_grid_id   = info->grid_x_num * info->this_grid_id_y + info->this_grid_id_x;
    } else {
        info->this_grid_id_x = 0xFFFFFFFF;
        info->this_grid_id_y = 0xFFFFFFFF;
        info->this_grid_id   = 0xFFFFFFFF;
    }
}
#endif

// Bit masks (FlooNoC collective row / col masks) that select, for each cluster of group 0, the cluster at the
// same in-group position in every one of the first num_groups groups of R (row-major), and nothing else. Needs
// num_groups a power of two <= grid_x_num * grid_y_num: the active groups then form an aligned block of
// W x H clusters at the region origin. At the whole chip with every group active this is (gx - 1, gy - 1), i.e.
// the stage-1 masks ~wakeup_row_mask / ~wakeup_col_mask as the NoC sees them (8 bits).
static inline void region_group_reduction_masks(const GridSyncGroupInfo * info, uint32_t num_groups,
                                                uint16_t * row_mask, uint16_t * col_mask)
{
    uint32_t gxn = info->grid_x_num;
    uint32_t w   = (num_groups < gxn ? num_groups : gxn) * info->grid_x_dim;
    uint32_t h   = (num_groups > gxn ? num_groups / gxn : 1) * info->grid_y_dim;
    *row_mask = (uint16_t)((info->grid_x_dim - 1) | ((ARCH_NUM_CLUSTER_X - 1) & ~(w - 1)));
    *col_mask = (uint16_t)((info->grid_y_dim - 1) | ((ARCH_NUM_CLUSTER_Y - 1) & ~(h - 1)));
}
#endif

#endif // _SHVLA_REGION_H_
