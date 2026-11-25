#
# Copyright (C) 2025 ETH Zurich and University of Bologna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Author: Chi Zhang <chizhang@ethz.ch>

import re
import os
import io
import sys
import math
import shutil
import argparse
import numpy as np
import importlib.util
from tqdm import tqdm
import preload as pld
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from hbm_layout import HbmLayout, OTHER  # shared placement rule and ELF64 writer (stage-1 spec §4.3)

def import_module_from_path(module_path):
    """
    Dynamically import a module from an absolute path and mimic `from module import *`.
    """
    module_name = os.path.splitext(os.path.basename(module_path))[0]  # Extract the file name without extension
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None:
        raise ImportError(f"Cannot find a module at path: {module_path}")
    
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    # Mimic `from module import *`
    globals().update(vars(module))
    return module

def gen_gemm_preload_numpy_arrays(gemm):
    """Real fp16 inputs on the padded shape and an fp16 golden.

    X (m_size x k_size) and W (k_size x n_size) hold uniform random values in the valid region
    (m_valid x k_valid, k_valid x n_valid) and zeros in the padding, so K padding adds nothing.
    W is scaled by 1/sqrt(k_valid) to keep Z near unit size. The golden is the fp32 product of the
    fp16 inputs, replaying the RedMulE model's rounding: each RedMulE call accumulates its K tile in fp32
    on top of the fp16 partial sum and rounds to fp16 once (light_redmule.cpp, matmul_fp16), so the golden
    rounds after every K tile, in ascending K order. Inside a tile the model adds the products one k at a
    time in fp32 (product rounded to fp32, then added); the golden does the same, so it is bit-exact.
    """
    assert gemm.dtype == "fp16", "output check implemented for fp16 only"
    for d in ("m", "n", "k"):
        if not hasattr(gemm, f"{d}_valid"):
            setattr(gemm, f"{d}_valid", getattr(gemm, f"{d}_size"))
    M, N, K = gemm.m_size, gemm.n_size, gemm.k_size
    m, n, k = gemm.m_valid, gemm.n_valid, gemm.k_valid
    rng = np.random.default_rng(0)
    X = np.zeros((M, K), dtype=np.float16)
    W = np.zeros((K, N), dtype=np.float16)
    X[:m, :k] = rng.uniform(-1.0, 1.0, (m, k)).astype(np.float16)
    W[:k, :n] = (rng.uniform(-1.0, 1.0, (k, n)) / np.sqrt(k)).astype(np.float16)
    Xf, Wf = X.astype(np.float32), W.astype(np.float32)
    Z_golden = np.zeros((M, N), dtype=np.float16)
    for k0 in range(0, K, gemm.k_tile):
        acc = Z_golden.astype(np.float32)
        for k in range(k0, min(k0 + gemm.k_tile, K)):
            acc += Xf[:, k:k + 1] * Wf[k:k + 1, :]   # fp32 product, then fp32 add, as in fp16_fma
        Z_golden = acc.astype(np.float16)
    # Reshaped storage (GEMM_RESHA_X_FROM / Z_TO, as upstream's gemm_preload.py:82-94): the golden is computed on
    # the logical X and Z above; X is stored the way its producer wrote it and Z the way its consumer reads it.
    # TALL: the K (N) dimension cut into chunks stacked vertically, chunk = M * K / resha_x_from_m
    # (M * N / resha_z_to_m); THIN: blocks of resha_*_m rows put side by side. With the chunk equal to the head
    # dimension, TALL is the head-major layout (heads, rows, d) FlatAttention reads and writes.
    if getattr(gemm, "resha_x_from_enable", 0):
        X = reshape_stored(X, gemm.resha_x_from_m)
    Z_empty = np.zeros((M, N), dtype=np.float16)
    if getattr(gemm, "resha_z_to_enable", 0):
        Z_golden = reshape_stored(Z_golden, gemm.resha_z_to_m)
        Z_empty = np.zeros(Z_golden.shape, dtype=np.float16)
    u16 = lambda a: np.ascontiguousarray(a).view(np.uint16)
    return u16(X), u16(W), u16(Z_empty), u16(Z_golden)


def reshape_stored(A, rows):
    """A (M x C) as stored with `rows` rows: TALL (rows > M) stacks the C / chunk column chunks vertically,
    THIN (rows < M) puts the M / rows row blocks side by side (SummaGEMM.h address mapping)."""
    M, C = A.shape
    assert (M * C) % rows == 0 and rows != M, (A.shape, rows)
    if rows > M:
        chunk = M * C // rows
        return np.concatenate(np.split(A, C // chunk, axis=1), axis=0)
    return np.concatenate(np.split(A, M // rows, axis=0), axis=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate C header files from a GEMM preload file and Dynamically import Python modules from absolute or relative paths.")
    parser.add_argument("elf_path", type=str, help="Path of preload elf file")
    parser.add_argument("header_path", type=str, help="Path to GEMM preload C header file")
    parser.add_argument(
        "module_paths",
        metavar="module_path",
        type=str,
        nargs="+",
        help="Paths to Python modules to import (absolute or relative)."
    )

    args = parser.parse_args()

    # Process each provided module path
    for module_path in args.module_paths:
        # Convert to absolute path
        absolute_path = os.path.abspath(module_path)

        if not os.path.isfile(absolute_path):
            print(f"Error: {absolute_path} is not a valid file.")
            continue

        try:
            # Import the module dynamically
            module = import_module_from_path(absolute_path)
            print(f"Successfully imported: {module.__name__} from {absolute_path}")
        except Exception as e:
            print(f"Failed to import {absolute_path}: {e}")

    # Instanciate arch and gemm configurations
    gemm = SummaGEMM()
    arch = FlexClusterArch()

    # Generate the preload
    X_np, W_np, Z_empty, Z_golden = gen_gemm_preload_numpy_arrays(gemm)
    # HBM placement (stage-1 spec §4.3 item 3, upstream's plan): X (space A) west, W (space B) south, Z on
    # the space of its tensor (default A: west; k/v projections set B); golden on the other edge
    L = HbmLayout(arch, globals().get("HBM_PLACE"))
    z = L.edge("Z_eaddr", "west")
    L.alloc("X_addr", X_np, "west")
    L.alloc("Z_eaddr", Z_empty, z)
    L.alloc("W_addr", W_np, "south")
    L.alloc("Z_gaddr", Z_golden, OTHER[z])
    L.write_elf(args.elf_path)
    L.write_header(args.header_path, '_GEMM_PRELOAD_H_')
    print(L.summary())
    print(f'Header file "{args.header_path}" generated successfully.')
