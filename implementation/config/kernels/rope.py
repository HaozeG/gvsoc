# RoPE kernel configuration (sw/RoPE, ported from upstream soft_hier_je 4610405 config/kernels/rope.py).
# Fields map to ROPE_* macros (scripts/kernels/rope_config.py).

class RoPE:

    def __init__(self):

        ## [Region]: clusters x0 <= x < x0 + rx, y0 <= y < y0 + ry of the mesh the kernel runs on (REGION.md);
        ##           sides powers of two, origin a multiple of the side; None: the whole chip on that axis
        ##           (defaults first: a run config may set the fields again before self.dtype)
        self.region_x0               = None
        self.region_y0               = None
        self.region_rx               = None
        self.region_ry               = None
        self.dtype                   = 'fp16'
        self.m_size                  = 256      # tokens (rows per head in view mode)
        self.n_size                  = 960      # values per token (heads x head dim in view mode)
        ## [View]: data head-major (n_size / view_n heads, m_size rows, view_n), as attention reads it
        self.view_enable             = 1
        self.view_n                  = 64       # head dimension
        self.check_tol_ulp           = 0        # golden replays the Spatz fp16 arithmetic
