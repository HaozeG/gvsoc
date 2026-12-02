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
import argparse

def generate_config_C_header(header_prefix, config, C_header_file, dtype, numerical_check, appendix=None):

    with open(C_header_file, 'w') as file:
        file.write(f'#ifndef _{header_prefix.upper()}_CONFIG_H_\n')
        file.write(f'#define _{header_prefix.upper()}_CONFIG_H_\n\n')
        
        for attr_name, attr_value in vars(config).items():
            # Convert attribute name to uppercase and prefix with 'ARCH_'
            define_name = f'{header_prefix.upper()}_{attr_name.upper()}'
            if define_name == f'{header_prefix.upper()}_DTYPE':
                continue
            if isinstance(attr_value, str):
                file.write(f'#define {define_name}_{attr_value.upper()}\n')
                continue
            if 'ENABLE' in define_name:
                file.write(f'#define {define_name} {attr_value}\n')
                continue
            file.write(f'#define {define_name} ((uint64_t){attr_value})\n')

        if dtype == 'fp16':
            file.write(f'#define {header_prefix.upper()}_FP16\n')
            file.write(f'#define DATA_TYPE_WIDTH             16\n')
            file.write(f'#define DATA_TYPE_BYTE              2\n')
            file.write(f'typedef uint16_t                    {header_prefix.lower()}_data_t;\n')
            if numerical_check == 1:
                file.write(f'#define REDMULE_COMPUTE_TYPE        REDMULE_FP_16\n')
                file.write(f'#define COLLECTIVE_REDSUM_TYPE      COLLECTIVE_REDADD_FP_16\n')
                file.write(f'#define COLLECTIVE_REDMAX_TYPE      COLLECTIVE_REDMAX_FP_16\n')
            else:
                file.write(f'#define REDMULE_COMPUTE_TYPE        REDMULE_NONE_16\n')
                file.write(f'#define COLLECTIVE_REDSUM_TYPE      COLLECTIVE_REDADD_NONE\n')
                file.write(f'#define COLLECTIVE_REDMAX_TYPE      COLLECTIVE_REDMAX_NONE\n')
        elif dtype == 'fp8':
            file.write(f'#define {header_prefix.upper()}_FP8\n')
            file.write(f'#define DATA_TYPE_WIDTH             8\n')
            file.write(f'#define DATA_TYPE_BYTE              1\n')
            file.write(f'typedef uint8_t                     {header_prefix.lower()}_data_t;\n')
            if numerical_check == 1:
                file.write(f'#define REDMULE_COMPUTE_TYPE        REDMULE_FP_8\n')
                file.write(f'#define COLLECTIVE_REDSUM_TYPE      COLLECTIVE_REDADD_FP_8\n')
                file.write(f'#define COLLECTIVE_REDMAX_TYPE      COLLECTIVE_REDMAX_FP_8\n')
            else:
                file.write(f'#define REDMULE_COMPUTE_TYPE        REDMULE_UINT_8\n')
                file.write(f'#define COLLECTIVE_REDSUM_TYPE      COLLECTIVE_REDADD_NONE\n')
                file.write(f'#define COLLECTIVE_REDMAX_TYPE      COLLECTIVE_REDMAX_NONE\n')

        if appendix is not None:
            for string in appendix:
                file.write(f'{string}\n')
                pass
            pass
        
        file.write('#define STR(x) #x\n')
        file.write('#define XSTR(x) STR(x)\n')
        file.write(f'\n#endif // _{header_prefix.upper()}_CONFIG_H_\n')
    # print(f'Header file "{C_header_file}" generated successfully.')
    pass


REGION_FIELDS = ("region_x0", "region_y0", "region_rx", "region_ry")


def region_appendix(config):
    """Remove the region fields from a kernel configuration object and return the header lines for them.

    Region R = (region_x0, region_y0, region_rx, region_ry) of the cluster mesh the kernel runs on (see
    sw/common/region.h, REGION.md). Each field that is set (not None) becomes `#define REGION_X0 <v>` etc.; a
    missing or None field is not written and sw/common/region.h falls back to the whole chip on that axis
    (origin 0, side ARCH_NUM_CLUSTER_X / _Y), so configurations without region fields give the same header as
    before. The fields are removed from the object so the generic writer does not emit them as uint64_t
    <PREFIX>_REGION_* (which would also make the row arithmetic 64-bit). Returns (lines, region) where region
    is a dict of the set fields. The chip bounds are checked in region.h (the arch is not known here).
    """
    attrs = vars(config)
    region = {f: attrs.pop(f) for f in REGION_FIELDS if f in attrs}
    region = {f: v for f, v in region.items() if v is not None}
    for f, v in region.items():
        assert isinstance(v, int) and v >= 0, f"{f} must be a non-negative int, got {v!r}"
    for side, origin in (("region_rx", "region_x0"), ("region_ry", "region_y0")):
        if side in region:
            n = region[side]
            assert n >= 1 and n & (n - 1) == 0, f"{side} must be a power of two, got {n}"
            assert region.get(origin, 0) % n == 0, f"{origin} must be a multiple of {side} (aligned multicast masks)"
    lines = [f"#define {f.upper()} {region[f]}" for f in REGION_FIELDS if f in region]
    return lines, region
