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

def rmsnorm_inputs(m, n, seed=0):
    """Rows with spread sigma in [0.3, 4] (log-spaced, cycled), mean 0. The kernel sums x^2 in fp16, so
    sigma^2 * n has to stay well below 65504 (n = 960: sigma 4 gives about 15,000)."""
    rng = np.random.default_rng(seed)
    sigma = np.geomspace(0.3, 4.0, 16)[np.arange(m) % 16]
    return (sigma[:, None] * rng.normal(size=(m, n))).astype(np.float16)


def gen_rmsnorm_preload_numpy_arrays(norm):
    """Structural check (stage-1 spec §4.3 item 6): golden = float64 x / rms(x), the kernel's formula (no weight,
    no eps), rounded to fp16. Not a replay of the kernel's fp16 arithmetic; the check tolerance (NORM_CHECK_TOL_ULP,
    main.c) covers fp16 summation and the Newton rsqrt, and catches missing or misplaced rows."""
    if norm.dtype != "fp16":
        raise ValueError("RMSNorm output check supports fp16 only")
    x = rmsnorm_inputs(norm.m_size, norm.n_size)
    xd = x.astype(np.float64)
    golden = (xd / np.sqrt((xd ** 2).mean(axis=1, keepdims=True))).astype(np.float16)
    return x.view(np.uint16), np.zeros(x.shape, dtype=np.uint16), golden.view(np.uint16)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate C header files from a RMSNorm preload file and Dynamically import Python modules from absolute or relative paths.")
    parser.add_argument("elf_path", type=str, help="Path of preload elf file")
    parser.add_argument("header_path", type=str, help="Path to RMSNorm preload C header file")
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

    # Instanciate arch and norm configurations
    norm = RMSNorm()
    arch = FlexClusterArch()

    # Generate the preload
    I_np, O_empty, O_golden = gen_rmsnorm_preload_numpy_arrays(norm)
    # HBM placement (stage-1 spec §4.3): input west; output south; golden west
    L = HbmLayout(arch, globals().get("HBM_PLACE"))
    o = L.edge("O_eaddr", "west")
    L.alloc("I_addr", I_np, "south")
    L.alloc("O_eaddr", O_empty, o)
    L.alloc("O_gaddr", O_golden, OTHER[o])
    L.write_elf(args.elf_path)
    L.write_header(args.header_path, '_NORM_PRELOAD_H_')
    print(L.summary())
    print(f'Header file "{args.header_path}" generated successfully.')
