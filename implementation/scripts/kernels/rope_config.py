"""RoPE configuration header (ported from upstream soft_hier_je 4610405 scripts/kernels/rope_config.py)."""
import os
import argparse
import importlib.util
import utils.kernel_configuration as kc

parser = argparse.ArgumentParser(description="Generate the C header from a RoPE configuration file.")
parser.add_argument("input_file", help="Path to RoPE configuration python file")
parser.add_argument("output_file", help="Path to RoPE configuration C header file")
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("rope_cfg", os.path.abspath(args.input_file))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rope = mod.RoPE()

head = rope.view_n if rope.view_enable else rope.n_size
assert rope.n_size % head == 0 and head % 2 == 0, "token = whole heads of even length"
assert rope.n_size % (2 * 4) == 0, "each of the 4 Spatz cores takes whole pairs"   # H1: 4 Spatz cores
region_lines, _ = kc.region_appendix(rope)  # REGION_* defines (sw/common/region.h); none set: whole chip
kc.generate_config_C_header("ROPE", rope, args.output_file, rope.dtype, 1, appendix=region_lines)
