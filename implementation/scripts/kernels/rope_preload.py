"""RoPE preload: fp16 input, (cos, sin) tables, positions and an fp16 golden (sw/RoPE).

Token t (m_size of them) holds n_size values made of heads of `head` values (head = view_n in view mode, else
n_size). Pair j = (2j, 2j+1) of the token is rotated by angle pos(t) * theta_i, i = j mod (head / 2),
theta_i = 10000^(-2i / head) (interleaved pairs, as the kernel; SmolVLA's half-split pairs map to it by permuting
the W_q / W_k columns per head offline, stage1-spec §3.3). Positions are pos(t) = t; the tables have m_size rows of
n_size / 2 entries (entry j of row p = cos / sin of p * theta_{j mod head/2}).

View mode stores input and output head-major, (n_size / view_n, m_size, view_n), the layout the kernel gathers.

Golden: Spatz does each multiply and each add / sub in fp16 (one rounding each); the golden computes them in float64
(exact for fp16 operands) and rounds to fp16 after each, so it matches bit for bit.

    rope_preload.py <elf> <header> <arch.py> <rope_cfg.py>
"""
import os
import sys
import argparse
import importlib.util
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from hbm_layout import HbmLayout, OTHER  # shared placement rule and ELF64 writer (stage-1 spec §4.3)

H = np.float16


def rope_tables(m, n, head, theta=10000.0):
    i = np.arange(n // 2) % (head // 2)
    inv = theta ** (-2.0 * i / head)
    ang = np.arange(m, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang).astype(H), np.sin(ang).astype(H)


def rope_golden(x, c, s, pos):
    """x (m, n) fp16 logical rows; c, s (rows, n/2) fp16; pos (m,) -> (m, n) fp16."""
    a = x[:, 0::2].astype(np.float64)
    b = x[:, 1::2].astype(np.float64)
    cc = c[pos].astype(np.float64)
    ss = s[pos].astype(np.float64)
    r = lambda v: v.astype(H).astype(np.float64)
    ac, bc, as_, bs = r(a * cc), r(b * cc), r(a * ss), r(b * ss)
    out = np.empty(x.shape, dtype=H)
    out[:, 0::2] = (ac - bs).astype(H)
    out[:, 1::2] = (as_ + bc).astype(H)
    return out


def head_major(x, head):
    """(m, n) -> (n / head, m, head) flattened, the stored view-mode layout."""
    m, n = x.shape
    return np.ascontiguousarray(x.reshape(m, n // head, head).transpose(1, 0, 2))


def gen_rope_preload_numpy_arrays(rope):
    m, n = rope.m_size, rope.n_size
    head = rope.view_n if rope.view_enable else n
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 2.0, size=(m, n)).astype(H)
    c, s = rope_tables(m, n, head)
    pos = np.arange(m, dtype=np.uint32)
    o = rope_golden(x, c, s, pos)
    if rope.view_enable:
        x, o = head_major(x, head), head_major(o, head)
    u16 = lambda v: np.ascontiguousarray(v).view(np.uint16)
    return u16(x), u16(c), u16(s), pos, np.zeros(x.size, dtype=np.uint16), u16(o)


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    globals().update(vars(mod))     # FlexClusterArch, RoPE, HBM_PLACE (if the kernel config sets it)
    return mod


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("elf_path")
    ap.add_argument("header_path")
    ap.add_argument("module_paths", nargs="+")
    args = ap.parse_args()
    for p in args.module_paths:
        _load(p)
    rope = RoPE()               # noqa: F821 (from the kernel config)
    arch = FlexClusterArch()    # noqa: F821 (from the arch file)

    I_np, C_np, S_np, P_np, O_empty, O_golden = gen_rope_preload_numpy_arrays(rope)
    # HBM placement (upstream plan roles, stage-1 spec §4.3): data and positions west (space A), tables south
    L = HbmLayout(arch, globals().get("HBM_PLACE"))
    o = L.edge("O_eaddr", "west")
    L.alloc("I_addr", I_np, "west")
    L.alloc("C_addr", C_np, "south")
    L.alloc("S_addr", S_np, "south")
    L.alloc("P_addr", P_np, "west")
    L.alloc("O_eaddr", O_empty, o)
    L.alloc("O_gaddr", O_golden, OTHER[o])
    L.write_elf(args.elf_path)
    L.write_header(args.header_path, '_ROPE_PRELOAD_H_')
    print(L.summary())
    print(f'Header file "{args.header_path}" generated successfully.')
