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

def gen_attention_preload_numpy_arrays(b, h, d, sq, skv, dt, seed=0):
    """Real inputs and a golden of the same padded, unmasked computation (stage-1 spec §4.2): per KV head,
    O = softmax(Q K^T / sqrt(d)) V in float64, rounded to fp16. Q holds the query heads of one KV head stacked
    along the sequence (q_sequence_length * speculative_length * num_head / num_head_group rows), so every row
    attends to the same K and V. Layout (head, seq, d), K not transposed (the kernel transposes on chip)."""
    if dt != "fp16":
        raise ValueError("FlatAttention output check supports fp16 only")
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(b, h, sq, d)).astype(np.float16)
    K = rng.normal(size=(b, h, skv, d)).astype(np.float16)
    V = rng.normal(size=(b, h, skv, d)).astype(np.float16)
    scale = np.float64(np.float16(1.0 / np.sqrt(d)))       # the kernel's fp16 constant
    S = np.einsum("bhqd,bhkd->bhqk", Q.astype(np.float64), K.astype(np.float64)) * scale
    S -= S.max(axis=-1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=-1, keepdims=True)
    O = np.einsum("bhqk,bhkd->bhqd", P, V.astype(np.float64))
    print(f"[attn] golden: max |O| {np.abs(O).max():.3f}, mean |O| {np.abs(O).mean():.3f}")
    return Q.view(np.uint16), K.view(np.uint16), V.view(np.uint16),         np.zeros(O.shape, dtype=np.uint16), O.astype(np.float16).view(np.uint16)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate C header files from a ATTN preload file and Dynamically import Python modules from absolute or relative paths.")
    parser.add_argument("elf_path", type=str, help="Path of preload elf file")
    parser.add_argument("header_path", type=str, help="Path to ATTN preload C header file")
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

    #instanciate arch and attn configurations
    attn = FlatAttetion()
    arch = FlexClusterArch()

    #basic parameters
    dtype               = attn.dtype
    kv_sequence_length  = attn.kv_sequence_length
    q_sequence_length   = attn.q_sequence_length * attn.speculative_length * int(attn.num_head // attn.num_head_group)
    head_dimemsion      = attn.head_dimemsion
    effective_head      = attn.num_head_group
    batch_size          = attn.batch_size

    #generate numpy array
    Q_np, K_np, V_np, O_empty, O_golden = gen_attention_preload_numpy_arrays(batch_size, effective_head, head_dimemsion, q_sequence_length, kv_sequence_length, dtype)
    # HBM placement (stage-1 spec §4.3): Q and output O west, K, V and golden south
    L = HbmLayout(arch, globals().get("HBM_PLACE"))
    o = L.edge("O_eaddr", "west")
    L.alloc("Q_addr", Q_np, "west")
    L.alloc("O_eaddr", O_empty, o)
    L.alloc("K_addr", K_np, "south")
    L.alloc("V_addr", V_np, "south")
    L.alloc("O_gaddr", O_golden, OTHER[o])
    L.write_elf(args.elf_path)
    L.write_header(args.header_path, '_ATTN_PRELOAD_H_')
    print(L.summary())
    print(f'Header file "{args.header_path}" generated successfully.')

