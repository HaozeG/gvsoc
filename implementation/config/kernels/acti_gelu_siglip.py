#
# GELU (tanh form) at the SigLIP vision-encoder MLP shape used by SmolVLA:
# one 512 x 512 camera image = 1024 patch tokens, intermediate size 3072,
# hidden_act = gelu_pytorch_tanh (transformers SmolVLMVisionConfig defaults).
#
# Run: make acti-run acti=config/kernels/acti_gelu_siglip.py
#

class Activation:

    def __init__(self):

        ## [Region]: clusters x0 <= x < x0 + rx, y0 <= y < y0 + ry of the mesh the kernel runs on (REGION.md);
        ##           sides powers of two, origin a multiple of the side; None: the whole chip on that axis
        ##           (defaults first: a run config may set the fields again before self.dtype)
        self.region_x0               = None
        self.region_y0               = None
        self.region_rx               = None
        self.region_ry               = None
        self.dtype                   = 'fp16'
        self.algo                    = 'gelu'
        self.m_size                  = 1024
        self.n_size                  = 3072

        self.gate_enable             = 0
        self.bias_enable             = 0
