#
# Shared HBM layout for kernel preloads: edge base addresses, per-edge allocation,
# and a 64-bit preload ELF writer.
#
# Why: the preload ELF built with riscv32 gcc/ld is 32-bit, so an address at or above
# 4 GiB (every edge except west) is truncated and lands on top of other arrays. GVSoC's
# loader also reads ELF64 (core/models/utils/loader/loader.cpp, load_elf64: PT_LOAD
# segments by p_paddr), so the arrays are written as ELF64 directly, with no toolchain.
#
# Address map (soft_hier/flex_cluster/flex_cluster.py): edges in order west, north,
# east, south; an edge has num_cluster_y (west, east) or num_cluster_x (north, south)
# nodes of hbm_node_addr_space bytes each. With hbm_node_aliase == num_node_per_ctrl
# == nodes per edge, one controller serves the whole edge and its address window starts
# at the edge base; the controller spreads a window over all channels of that edge.
#

import struct

import numpy as np

EDGES = ("west", "north", "east", "south")
# 64 KiB per tensor, as upstream's deployment plan aligns tensors (soft_hier_je normal_llm_plan.py align_addr)
ALIGN = 0x10000
OTHER = {"west": "south", "south": "west", "north": "east", "east": "north"}


def edge_base(arch, edge):
    """First HBM address of an edge (flex_cluster.py: hbm_edge_start_base per edge)."""
    X, Y, space = arch.num_cluster_x, arch.num_cluster_y, arch.hbm_node_addr_space
    offset_nodes = {"west": 0, "north": Y, "east": Y + X, "south": 2 * Y + X}[edge]
    return arch.hbm_start_base + offset_nodes * space


def edge_channels(arch, edge):
    return arch.hbm_chan_placement[EDGES.index(edge)]


class HbmLayout:
    """Places arrays edge by edge, each edge filled upward from its base, 64-byte aligned.

    alloc(name, array, edge) returns the address. All arrays stay inside the first
    hbm_node_addr_space bytes of the edge (the first controller window).

    place: {array name: edge} overriding the preload's default edge. A kernel config file sets it as the
    module-level HBM_PLACE (not a config field, so it never reaches the kernel header); the stage-1
    placement follows upstream's deployment plan (stage1-spec §4.3 item 3), where the edge of a tensor
    depends on the operator, so the run drivers set it per run.
    """

    def __init__(self, arch, place=None):
        self.arch = arch
        self.place = dict(place or {})
        self.next = {e: edge_base(arch, e) for e in EDGES}
        self.entries = []  # (name, edge, addr, array)

    def edge(self, name, default):
        """Edge of array `name`: the override if given, else the preload's default."""
        return self.place.get(name, default)

    def alloc(self, name, array, edge):
        edge = self.edge(name, edge)
        assert edge in EDGES, edge
        assert edge_channels(self.arch, edge) > 0, f"{name}: edge {edge} has no HBM channels"
        addr = (self.next[edge] + ALIGN - 1) & ~(ALIGN - 1)
        end = addr + array.nbytes
        assert end <= edge_base(self.arch, edge) + self.arch.hbm_node_addr_space, \
            f"{name}: does not fit the {edge} window"
        self.next[edge] = end
        self.entries.append((name, edge, addr, array))
        return addr

    def addr(self, name):
        return next(a for n, _, a, _ in self.entries if n == name)

    def write_elf(self, path):
        unused = set(self.place) - {n for n, *_ in self.entries}
        assert not unused, f"HBM_PLACE names arrays this preload does not allocate: {sorted(unused)}"
        write_preload_elf64(path, [a for *_, a in self.entries], [a for _, _, a, _ in self.entries])

    def write_header(self, path, guard):
        """C header with one #define <NAME> ((uint64_t)addr) per array, plus its edge as a comment."""
        with open(path, "w") as f:
            f.write(f"#ifndef {guard}\n#define {guard}\n\n")
            for name, edge, addr, array in self.entries:
                f.write(f"#define {name.upper():<10} ((uint64_t){addr:#x})  // {edge}, {array.nbytes} B\n")
            f.write(f"\n#endif // {guard}\n")

    def summary(self):
        return "\n".join(f"{n:<10} {e:<6} {a:#014x} {arr.nbytes:>10} B" for n, e, a, arr in self.entries)


def write_preload_elf64(path, arrays, addrs):
    """Minimal little-endian RISC-V ELF64 with one PT_LOAD segment per array (paddr = vaddr = addr)."""
    assert len(arrays) == len(addrs)
    EM_RISCV, PT_LOAD, PF_RW = 243, 1, 6
    ehsize, phentsize = 64, 56
    blobs = [np.ascontiguousarray(a).tobytes() for a in arrays]
    off = ehsize + phentsize * len(blobs)
    off = (off + 0xfff) & ~0xfff
    phdrs, offsets = [], []
    for b, addr in zip(blobs, addrs):
        offsets.append(off)
        phdrs.append(struct.pack("<IIQQQQQQ", PT_LOAD, PF_RW, off, addr, addr, len(b), len(b), 0x1000))
        off = (off + len(b) + 0xfff) & ~0xfff
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)  # ELFCLASS64, little-endian, version 1
    ehdr = ident + struct.pack("<HHIQQQIHHHHHH", 2, EM_RISCV, 1, addrs[0] if addrs else 0,
                               ehsize, 0, 0, ehsize, phentsize, len(blobs), 64, 0, 0)
    with open(path, "wb") as f:
        f.write(ehdr)
        for p in phdrs:
            f.write(p)
        for b, o in zip(blobs, offsets):
            f.seek(o)
            f.write(b)
