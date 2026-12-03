# Kernels on a region of the cluster mesh

Branch `region-mapping` (from `upstream-deployment-plan` `3a24d2c`). A kernel can run on a rectangular region
`R = (x0, y0, Rx, Ry)` of the cluster mesh: clusters `x0 <= x < x0 + Rx`, `y0 <= y < y0 + Ry`. One operator
runs at a time; the clusters outside R are idle.

## Interface

| Where | What |
| --- | --- |
| kernel config class (`config/kernels/*.py`, any run config) | `region_x0`, `region_y0`, `region_rx`, `region_ry`; `None` or missing means the whole chip on that axis (origin 0, side `ARCH_NUM_CLUSTER_X` / `_Y`). The templates set the `None` defaults first, before `self.dtype`, so a run config may set the fields again just before `self.dtype` (R-TPL) |
| `scripts/kernels/*_config.py` via `utils/kernel_configuration.region_appendix()` | each field that is set becomes `#define REGION_X0 <v>` (also `_Y0`, `_RX`, `_RY`) in the kernel header. The fields are removed from the generic `uint64_t` dump. A config without them produces a byte-identical header. |
| `sw/common/region.h` | defaults the missing defines to the whole chip and checks at compile time that the sides are powers of two, R lies inside the mesh, and `x0 % Rx == 0` and `y0 % Ry == 0`. Helpers: `region_contains`, `region_rel_pos`, `region_row_rank` / `REGION_ROW_START` (row kernels), `region_group_init` (group grid over R), `region_group_reduction_masks` (splitK) |

`make sw` builds against the simulator tree's SDK headers (`$SOFTHIER_HOME/soft_hier/flex_cluster_sdk/runtime/include`
first, then the app's `include/`), not the SDK copy in this repo. So the region code lives in `sw/common/region.h`,
and the SDK stays unchanged.

Python checks in `gemm_config.py` (only when region fields are set): `gx | Rx`, `gy | Ry`, groups `<= (Rx/gx)(Ry/gy)`.
Whenever group reduction is on, the group number must be a power of two. `attn_config.py` checks `sx | Rx` and `sy | Ry`.

## Behaviour outside R

All kernels keep the chip-wide `flex_global_barrier_xy()` calls and the timer on cluster 0 (decision D1). Every
cluster takes part in every global barrier.

| Kernel | Inside R | Outside R |
| --- | --- | --- |
| SummaGEMM | groups numbered row-major over R; a cluster is active when its group id `< summa_group_number` | inactive. In a splitK run it executes the `M_iter * N_iter` per-step global barriers of the active clusters |
| FlatAttention | groups numbered row-major over R, `G = (Rx/sx)(Ry/sy)`; heads split over G | `work_group_enable = 0` |
| RMSNorm, LayerNorm, Activation, Eltwise, RoPE | row rank `((x'+y') % Rx) * Ry + y'` on region-relative `(x', y')`, stride `Rx*Ry` rows (LayerNorm: blocks of 4 rows) | no rows |
| output checks (`common/fp16_check.h`) | unchanged: all 64 clusters check the whole output after the timed region | |

## Fixes (wiki patch-log IDs)

The wiki patch log (`memories/patches/softhier-kernel-repo.md`) files these as F40-F53: R-IF F40, R-C1 F41, R-C4 F42, R-C4b F43, R-C5 F44, R-C5b F45, R-C6 F46, R-C9a F47, R-C9b F48, R-C11 F49, R-GI F50, R-L7 F51, R-L7b F52, R-TPL F53.

| ID | Fix | Commit |
| --- | --- | --- |
| R-C1 | SummaGEMM, FlatAttention: group ids, in-group ids, diagonal loaders and the GEMM store offset use region-relative positions; `grid_x_num = Rx / gx`; clusters outside R are inactive | `966f008`, `6ce92a6` |
| R-C3 | no change needed (verified in `pulp/floonoc/floonoc_router.cpp` `check_target`). A set mask bit means "same bit as the source", so the non-group-axis mask `X-1` / `Y-1` is an exact row/column match. In-group masks `~(g-1)` and the group wakeup stay in the group's aligned block, which lies inside an aligned R | n/a |
| R-C4 | SummaGEMM splitK reduction masks select only the active groups (G a power of two: an aligned W x H block at the origin). Before, they selected every group of the chip, so runs with fewer than 64 active clusters were wrong. The masks are unchanged for a full chip | `966f008` |
| R-C4b | SummaGEMM splitK: inactive clusters run the per-step global barriers too. Before, they skipped them and ran ahead into `main`'s timer and check barriers, so stage-1 splitK runs with fewer than 64 active clusters had misaligned barriers (their times are suspect) | `966f008` |
| R-C5 | SummaGEMM splitK with `M_iter * N_iter >= 3`: only group 0 cleared its Z buffers, so the other groups accumulated onto stale partial sums from the third step on. Non-storing groups now zero the next accumulation buffer after the end-of-step barrier (from the third step only) | `df8c107` |
| R-C5b | SummaGEMM splitK: each cluster waited for RedMulE only after the end-of-step global barrier, so group 0 could reduce a Z buffer whose last K tile was still being written. With R-C5 alone, 50x720x1440 x1y1g64 still had 2300 bad elements. The first core now waits before the barrier (reduction builds only). This costs time: over the 28 splitK picks of the stage-1 plans, +0.02 to +11.3 % (S2 regression; output unchanged, same max ulp) | `c4f8bcc` |
| R-GI | `region_group_init` fixes the grid in place. Returning the struct by value compiled to a Spatz vector copy on the stack, which crashed GVSoC in every region GEMM run | `b8aecc7` |
| R-C6 | SummaGEMM: X stepped along M by `summa_group_x`; now `summa_group_y`. Before, non-square groups with `M_iter > 1` were wrong | `7810f4e` |
| R-C9a | FlatAttention Spatz row helpers looped `num_rows/16` times with a 16-fold body, `num_rows = Br/sy/4`. At `Br/sy = 96` (24 rows per core) 8 rows were skipped. A remainder loop now runs, compiled only when `(Br/sy/4) % 16 != 0` | `3eb5bb0` |
| R-C9b | FlatAttention head coverage: `floor(B*H/G)` heads per group dropped the last `B*H % G` heads when `B*H > G`; now `ceil`, with the last groups taking fewer heads or none (compile-time `ATTN_HEADS_UNEVEN`) | `6ce92a6` |
| R-L7 | FlatAttention async, `O = O*e` of set A (`flatasync_run`, phase 4) passed `(d / spatz cores, Br_s)` instead of `(d, Br_s / spatz cores)`, so each Spatz core rescaled O with the wrong e entries. Every async run with more than one KV block per head (`Tc = kv / Bc > 1`) was wrong, on any region and at 8 x 8 (stage-1 limits L6, L7: the "sx < 8" pattern was only correlated, since the passing settings all had `Bc = kv`). Compiled only when `ATTN_KV_TILES > 1` | `bb971f7` |
| R-L7b | FlatAttention async with `sx = 1`: the four row Redmax/Redsum blocks are skipped, and with them the group barriers, which contain `flex_intra_cluster_sync`. The DM core's `m => mr` and `l => lr` copies then raced the Spatz rowmax/rowsum. An intra-cluster sync takes each skipped block's place; compiled only when `ATTN_FLATTEN_SCALE_X == 1` | `c731835` |
| R-TPL | config templates: the `self.region_* = None` lines came last and overrode region fields that a run config inserts before `self.dtype`, so those runs used the whole chip. The defaults now come before `self.dtype`. Headers without region fields are byte-identical | `cd8c7ed` |
| R-C11 | row kernels: rank and stride over R | `ae595a9` |
| R-IF | region interface: config fields, `REGION_*` defines, `sw/common/region.h` | `174acad` |

At the default region (no region fields) the kernels build to the stage-1 code:

* Binary-identical to `3a24d2c`: RMSNorm, LayerNorm, RoPE, FlatAttention (every configuration whose
  `(Br/sy/4) % 16 == 0` and whose head split is even, except the async builds below), and square-group SummaGEMM
  builds without group reduction.
* One add with swapped operands: Activation and Eltwise.
* Changed code: splitK builds (C4, C5, R-C5b) and non-square-group SummaGEMM (C6). For non-square splitN the
  change is only code placement (+0.5 to +0.9 %). For splitK, R-C5b adds real waiting (+0.02 to +11.3 % over 28 splitK picks).
  FlatAttention async with `Tc > 1` (R-L7) or `sx = 1` (R-L7b, any Tc): these were wrong before, so no stage-1
  time is valid for them. No stage-1 async run that passed had `Tc > 1` or `sx = 1`.

To keep the default-region code identical, several fixes are selected at compile time from the kernel
configuration: `REGION_IS_CHIP`, `GEMM_SUMMA_GROUP_REDUCE`, square groups, `ATTN_SPATZ_ROWS_REM`,
`ATTN_HEADS_UNEVEN`, `ATTN_KV_TILES > 1` (R-L7) and `ATTN_FLATTEN_SCALE_X == 1` (R-L7b). Async builds with `Tc = 1` and
`sx > 1` compile R-L7 and R-L7b out; checked on the 8 x 8 vision W1 pick `s8x4_b1024x1024` and 8 x 4
`s8x4_b1024x1024`, `s8x2_b512x1024` (debug-stripped ELF identical to `25594ea`, same ns). This matters because the simulated time depends on code placement: moving `main` by 16 bytes
changed RMSNorm 50x720 from 1594 ns to 1703 ns.

## Remaining limits (restrict region configuration or the opt functions)

| ID | Limit | Restricts |
| --- | --- | --- |
| L1 | region sides powers of two; origin a multiple of the side on each axis (`x0 % Rx == 0`, `y0 % Ry == 0`). The multicast, reduction and wakeup bit masks need aligned power-of-two blocks. Smoke-tested at origin (0, 0), plus one run each at (4, 4) (GEMM, attention) and at (2, 4) (RMSNorm) | region shapes and origins |
| L2 | group dims powers of two (SDK `grid_sync_group_init`), dividing the region sides | GEMM / attention group shapes |
| L3 | splitK (group reduction) needs a power-of-two group number, so that the active groups form one aligned block | GEMM splitK group counts |
| L4 | FlatAttention async mode processes heads in pairs (`hn = heads/2`): each group's head count must be even (with R-C9b, also the last group's) | attention async settings |
| L5 | FlatAttention `Br/sy` must be a multiple of 4 (whole rows per Spatz core) | attention row tiles |
