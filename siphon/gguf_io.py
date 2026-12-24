"""Fast multi-shard GGUF reader + 24-core OpenMP native dequantizer for Siphon.

Supports all 24 GGML quant codecs (F32, F16, BF16, Q4_0..Q8_0, Q2_K..Q6_K,
IQ1_S..IQ4_XS, MXFP4, NVFP4, Q2_0) via a tiny auto-compiled C++20 OpenMP bridge,
plus direct `os.pread` row slicing for 27-103 GiB SSD-resident PLE / Engram tables.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# (block_size_elements, block_size_bytes) per GGML qtype id
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
}


def ggml_row_bytes(qtype: int, n_cols: int) -> int:
    if qtype not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported GGML qtype={qtype}")
    blk_el, blk_b = GGML_TYPE_INFO[qtype]
    if n_cols % blk_el != 0:
        raise ValueError(f"n_cols={n_cols} not divisible by block size {blk_el} for qtype={qtype}")
    return (n_cols // blk_el) * blk_b


_DEQUANT_LIB: Optional[ctypes.CDLL] = None


def get_dequant_lib() -> ctypes.CDLL:
    """Compile (if needed) and load the 24-codec OpenMP C++ dequantizer shared library."""
    global _DEQUANT_LIB
    if _DEQUANT_LIB is not None:
        return _DEQUANT_LIB

    csrc_dir = Path(__file__).parent / "csrc"
    cpp_path = csrc_dir / "dequant_bridge.cpp"
    hdr_path = csrc_dir / "glimmer_host_dequant.hpp"
    sk_cpp_path = csrc_dir / "sk_codecs.cpp"
    so_path = csrc_dir / "libsiphon_dequant.so"

    need_build = (
        (not so_path.exists())
        or (cpp_path.stat().st_mtime > so_path.stat().st_mtime)
        or (hdr_path.exists() and hdr_path.stat().st_mtime > so_path.stat().st_mtime)
        or (sk_cpp_path.exists() and sk_cpp_path.stat().st_mtime > so_path.stat().st_mtime)
    )
    if need_build:
        cmd = [
            "g++", "-O3", "-std=c++20", "-shared", "-fPIC", "-fopenmp",
            f"-I{csrc_dir}",
            str(cpp_path),
        ]
        if sk_cpp_path.exists():
            cmd.append(str(sk_cpp_path))
        cmd.extend(["-o", str(so_path)])
        if os.uname().sysname == "Linux":
            cmd.insert(2, "-march=native")
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.siphon_dequant_rows_f32.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.siphon_dequant_rows_f32.restype = ctypes.c_int

    lib.siphon_dequant_rows_to_int8.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.siphon_dequant_rows_to_int8.restype = ctypes.c_int

    lib.siphon_dequant_rows_to_int4_g64.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.siphon_dequant_rows_to_int4_g64.restype = ctypes.c_int

    if hasattr(lib, "siphon_dequant_sk_rows_f32"):
        lib.siphon_dequant_sk_rows_f32.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.siphon_dequant_sk_rows_f32.restype = ctypes.c_int
        lib.siphon_dequant_sk_rows_to_int8.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.siphon_dequant_sk_rows_to_int8.restype = ctypes.c_int
        lib.siphon_dequant_sk_rows_to_int4_g64.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.siphon_dequant_sk_rows_to_int4_g64.restype = ctypes.c_int
        if hasattr(lib, "siphon_dequant_sk_rows_sxd_int4_g64"):
            lib.siphon_dequant_sk_rows_sxd_int4_g64.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.siphon_dequant_sk_rows_sxd_int4_g64.restype = ctypes.c_int

    _DEQUANT_LIB = lib
    return lib


def dequant_raw_to_f32(raw_u8: np.ndarray, qtype: int, n_rows: int, n_cols: int) -> np.ndarray:
    """Dequantize raw GGML bytes [n_rows * row_bytes] -> float32 [n_rows, n_cols]."""
    lib = get_dequant_lib()
    rb = ggml_row_bytes(qtype, n_cols)
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    dst = np.empty((n_rows, n_cols), dtype=np.float32)
    ok = lib.siphon_dequant_rows_f32(qtype, src.ctypes.data, rb, dst.ctypes.data, n_rows, n_cols)
    if not ok:
        raise RuntimeError(f"dequant_rows_f32 failed for qtype={qtype}, shape=({n_rows}, {n_cols})")
    return dst


def dequant_raw_to_int8(raw_u8: np.ndarray, qtype: int, n_rows: int, n_cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fused OpenMP dequant + rowwise INT8 quant: raw GGML -> (int8 [n_rows, n_cols], f32 [n_rows])."""
    lib = get_dequant_lib()
    rb = ggml_row_bytes(qtype, n_cols)
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    out_q = np.empty((n_rows, n_cols), dtype=np.int8)
    out_s = np.empty((n_rows,), dtype=np.float32)
    ok = lib.siphon_dequant_rows_to_int8(
        qtype, src.ctypes.data, rb, out_q.ctypes.data, out_s.ctypes.data, n_rows, n_cols
    )
    if not ok:
        raise RuntimeError(f"dequant_rows_to_int8 failed for qtype={qtype}, shape=({n_rows}, {n_cols})")
    return out_q, out_s


def dequant_raw_to_int4_g64(
    raw_u8: np.ndarray, qtype: int, n_rows: int, n_cols: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused OpenMP dequant + INT4-g64 quant: raw GGML -> (u8 [n_rows, n_cols//2], u16 [n_rows, n_cols//64])."""
    lib = get_dequant_lib()
    rb = ggml_row_bytes(qtype, n_cols)
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    out_p = np.empty((n_rows, n_cols // 2), dtype=np.uint8)
    out_s = np.empty((n_rows, n_cols // 64), dtype=np.uint16)
    ok = lib.siphon_dequant_rows_to_int4_g64(
        qtype, src.ctypes.data, rb, out_p.ctypes.data, out_s.ctypes.data, n_rows, n_cols
    )
    if not ok:
        raise RuntimeError(f"dequant_rows_to_int4_g64 failed for qtype={qtype}, shape=({n_rows}, {n_cols})")
    return out_p, out_s


# ---------------------------------------------------------------------------
# Minimal binary GGUF v2/v3 header parser (zero-copy, multi-shard, os.pread)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FMTS = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_gguf_string(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int, skip_large_arrays: bool = False) -> Any:
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, sz = _GGUF_SCALAR_FMTS[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    if vtype == 8:  # STRING
        return _read_gguf_string(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_SCALAR_FMTS:
            fmt, sz = _GGUF_SCALAR_FMTS[elem_type]
            raw = f.read(count * sz)
            if skip_large_arrays and count > 4096:
                return None
            dtype_map = {
                0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16,
                4: np.uint32, 5: np.int32, 6: np.float32, 7: np.bool_,
                10: np.uint64, 11: np.int64, 12: np.float64,
            }
            return np.frombuffer(raw, dtype=dtype_map[elem_type]).copy()
        if elem_type == 8:
            if skip_large_arrays and count > 4096:
                for _ in range(count):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, os.SEEK_CUR)
                return None
            return [_read_gguf_string(f) for _ in range(count)]
        return [_read_gguf_value(f, elem_type, skip_large_arrays) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type {vtype}")


@dataclass
class GgufTensorEntry:
    name: str
    path: Path
    fd: int
    dims: Tuple[int, ...]     # GGML order: dims[0] = innermost (n_cols), dims[1] = rows, dims[2] = experts
    qtype: int
    abs_offset: int
    nbytes: int

    @property
    def shape_row_major(self) -> Tuple[int, ...]:
        """Standard PyTorch/NumPy row-major shape (reversed from GGML ne[0], ne[1], ...)."""
        return tuple(reversed(self.dims))


class GgufModelReader:
    """Multi-shard GGUF reader with direct `os.pread` and 24-core OpenMP dequantization."""

    def __init__(self, paths: str | Path | Sequence[str | Path], load_tokenizer_meta: bool = True):
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            if p.is_dir():
                ggufs = sorted(
                    g for g in p.glob("*.gguf")
                    if "engram" not in g.name.lower() and "mmproj" not in g.name.lower() and "dspark" not in g.name.lower()
                )
                if not ggufs:
                    ggufs = sorted(p.glob("*.gguf"))
                if not ggufs:
                    raise FileNotFoundError(f"No .gguf files found in {p}")
                file_list = ggufs
            else:
                import re as _re
                m = _re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
                if m:
                    prefix, _, total_s = m.groups()
                    total = int(total_s)
                    cands = [p.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
                    file_list = [c for c in cands if c.exists()] or [p]
                else:
                    file_list = [p]
        else:
            file_list = [Path(x) for x in paths]

        self.files = file_list
        self.meta: Dict[str, Any] = {}
        self.tensors: Dict[str, GgufTensorEntry] = {}
        self._fds: Dict[str, int] = {}

        for idx, fpath in enumerate(self.files):
            fd = os.open(str(fpath), os.O_RDONLY)
            self._fds[str(fpath)] = fd
            with open(fpath, "rb") as f:
                magic = f.read(4)
                if magic != b"GGUF":
                    raise ValueError(f"Not a GGUF file: {fpath}")
                version = struct.unpack("<I", f.read(4))[0]
                if version not in (2, 3):
                    raise ValueError(f"Unsupported GGUF version {version} in {fpath}")
                n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

                alignment = 32
                for _ in range(n_kv):
                    k = _read_gguf_string(f)
                    vtype = struct.unpack("<I", f.read(4))[0]
                    # Only parse giant tokenizer arrays from the first shard
                    skip_big = (idx > 0) or (not load_tokenizer_meta and k.startswith("tokenizer."))
                    val = _read_gguf_value(f, vtype, skip_large_arrays=skip_big)
                    if k == "general.alignment" and isinstance(val, int):
                        alignment = val
                    if val is not None and k not in self.meta:
                        self.meta[k] = val

                raw_entries = []
                for _ in range(n_tensors):
                    name = _read_gguf_string(f)
                    nd = struct.unpack("<I", f.read(4))[0]
                    dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                    qtype = struct.unpack("<I", f.read(4))[0]
                    rel_off = struct.unpack("<Q", f.read(8))[0]
                    raw_entries.append((name, tuple(int(d) for d in dims), int(qtype), int(rel_off)))

                pos = f.tell()
                data_base = ((pos + alignment - 1) // alignment) * alignment

                for name, dims, qtype, rel_off in raw_entries:
                    n_cols = dims[0]
                    n_rows = 1
                    for d in dims[1:]:
                        n_rows *= d
                    rb = ggml_row_bytes(qtype, n_cols) if qtype in GGML_TYPE_INFO else 0
                    self.tensors[name] = GgufTensorEntry(
                        name=name,
                        path=fpath,
                        fd=fd,
                        dims=dims,
                        qtype=qtype,
                        abs_offset=data_base + rel_off,
                        nbytes=rb * n_rows,
                    )

    @property
    def arch(self) -> str:
        return str(self.meta.get("general.architecture", ""))

    def meta_int(self, key: str, default: int = 0) -> int:
        v = self.meta.get(key)
        return int(v) if v is not None else default

    def meta_float(self, key: str, default: float = 0.0) -> float:
        v = self.meta.get(key)
        return float(v) if v is not None else default

    def pack_experts_int4_g64(
        self, gate_name: str, up_name: str, down_name: str, layout: dict
    ) -> np.ndarray:
        """Pack 3D GGUF gate, up, down expert tensors directly into [E, slot_rows, 128] int32."""
        gp, gs = self.get_all_experts_int4_g64(gate_name)
        up, us = self.get_all_experts_int4_g64(up_name)
        dp, ds = self.get_all_experts_int4_g64(down_name)
        E = gp.shape[0]
        slot_rows, slot_cols = layout["slot_shape"]
        buf = np.zeros((E, slot_rows * slot_cols * 4), dtype=np.uint8)
        gu_p = np.concatenate([gp, up], axis=1)
        gu_s = np.concatenate([gs, us], axis=1)
        buf[:, layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = gu_p.reshape(E, -1)
        buf[:, layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = gu_s.view(np.uint8).reshape(E, -1)
        buf[:, layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dp.reshape(E, -1)
        buf[:, layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = ds.view(np.uint8).reshape(E, -1)
        return buf.view(np.int32).reshape(E, slot_rows, slot_cols)

    def pack_single_expert_int4_g64(
        self, gate_name: str, up_name: str, down_name: str, expert_idx: int, layout: dict
    ) -> np.ndarray:
        """Read & pack one expert from 3D GGUF tensors -> int32 [slot_rows, 128] (for on-demand SSD Tier 3)."""
        gp, gs = self.get_expert_slice_int4_g64(gate_name, expert_idx)
        up, us = self.get_expert_slice_int4_g64(up_name, expert_idx)
        dp, ds = self.get_expert_slice_int4_g64(down_name, expert_idx)
        slot_rows, slot_cols = layout["slot_shape"]
        buf = np.zeros(slot_rows * slot_cols * 4, dtype=np.uint8)
        gu_p = np.concatenate([gp, up], axis=0)
        gu_s = np.concatenate([gs, us], axis=0)
        buf[layout["gu_p_off"] : layout["gu_p_off"] + layout["gu_p_bytes"]] = gu_p.reshape(-1)
        buf[layout["gu_s_off"] : layout["gu_s_off"] + layout["gu_s_bytes"]] = gu_s.view(np.uint8).reshape(-1)
        buf[layout["dn_p_off"] : layout["dn_p_off"] + layout["dn_p_bytes"]] = dp.reshape(-1)
        buf[layout["dn_s_off"] : layout["dn_s_off"] + layout["dn_s_bytes"]] = ds.view(np.uint8).reshape(-1)
        return buf.view(np.int32).reshape(slot_rows, slot_cols)

    def get_int4_g64(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read and quantize a 2D GGUF tensor [cols, rows] to INT4-g64 ([rows, cols//2] u8, [rows, cols//64] u16)."""
        ent = self.tensors[name]
        assert len(ent.dims) == 2, f"Expected 2D tensor for INT4-g64, got {ent.dims}"
        n_cols, n_rows = ent.dims[0], ent.dims[1]
        raw = self.get_raw_bytes(name)
        return dequant_raw_to_int4_g64(raw, ent.qtype, n_rows, n_cols)

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def get_raw_bytes(self, name: str, byte_offset: int = 0, byte_len: Optional[int] = None) -> np.ndarray:
        ent = self.tensors[name]
        n = ent.nbytes - byte_offset if byte_len is None else byte_len
        raw = os.pread(ent.fd, n, ent.abs_offset + byte_offset)
        return np.frombuffer(raw, dtype=np.uint8)

    def get_f32(self, name: str) -> np.ndarray:
        ent = self.tensors[name]
        n_cols = ent.dims[0]
        n_rows = 1
        for d in ent.dims[1:]:
            n_rows *= d
        raw = self.get_raw_bytes(name)
        arr = dequant_raw_to_f32(raw, ent.qtype, n_rows, n_cols)
        return arr.reshape(ent.shape_row_major)

    def get_int8(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        ent = self.tensors[name]
        assert len(ent.dims) == 2, f"Expected 2D tensor for INT8, got {ent.dims}"
        n_cols, n_rows = ent.dims[0], ent.dims[1]
        raw = self.get_raw_bytes(name)
        return dequant_raw_to_int8(raw, ent.qtype, n_rows, n_cols)

    def get_expert_slice_int4_g64(
        self, name: str, expert_idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Read and quantize a single expert [rows, cols] from a 3D GGUF expert tensor [cols, rows, E]."""
        ent = self.tensors[name]
        assert len(ent.dims) == 3, f"Expected 3D expert tensor, got {ent.dims}"
        n_cols, n_rows, _ = ent.dims
        rb = ggml_row_bytes(ent.qtype, n_cols)
        exp_bytes = rb * n_rows
        raw = self.get_raw_bytes(name, expert_idx * exp_bytes, exp_bytes)
        return dequant_raw_to_int4_g64(raw, ent.qtype, n_rows, n_cols)

    def get_all_experts_int4_g64(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read and quantize all experts from 3D GGUF tensor [cols, rows, E] -> ([E, rows, cols//2], [E, rows, cols//64])."""
        ent = self.tensors[name]
        assert len(ent.dims) == 3, f"Expected 3D expert tensor, got {ent.dims}"
        n_cols, n_rows, n_exp = ent.dims
        raw = self.get_raw_bytes(name)
        p, s = dequant_raw_to_int4_g64(raw, ent.qtype, n_exp * n_rows, n_cols)
        return p.reshape(n_exp, n_rows, n_cols // 2), s.reshape(n_exp, n_rows, n_cols // 64)

    def read_row_f32(self, name: str, row_idx: int) -> np.ndarray:
        """Direct SSD `os.pread` of a single row from a 2D GGUF tensor (used for SSD PLE/Engram!)."""
        ent = self.tensors[name]
        n_cols = ent.dims[0]
        rb = ggml_row_bytes(ent.qtype, n_cols)
        raw = os.pread(ent.fd, rb, ent.abs_offset + row_idx * rb)
        return dequant_raw_to_f32(np.frombuffer(raw, dtype=np.uint8), ent.qtype, 1, n_cols)[0]

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def build_tokenizer_from_gguf(reader: GgufModelReader):
    """Build a HuggingFace `tokenizers` BPE tokenizer directly from embedded GGUF metadata.

    Uses standard HF JSON schema (`Tokenizer.from_str`) so it works identically on both
    `tokenizers < 1.0` and `tokenizers >= 1.0` (`.compile()`).
    """
    import json
    from tokenizers import Tokenizer

    tokens = reader.meta.get("tokenizer.ggml.tokens")
    merges = reader.meta.get("tokenizer.ggml.merges")
    if tokens is None:
        raise ValueError("GGUF file has no embedded tokenizer.ggml.tokens metadata")

    vocab = {str(tok): int(idx) for idx, tok in enumerate(tokens)}
    merge_list: List[str] = []
    if merges is not None:
        for m in merges:
            ms = str(m)
            if " " in ms:
                merge_list.append(ms)

    added_tokens = []
    ttypes = reader.meta.get("tokenizer.ggml.token_type")
    if ttypes is not None:
        for idx, tt in enumerate(ttypes):
            if int(tt) in (3, 4):
                added_tokens.append(
                    {
                        "id": int(idx),
                        "content": str(tokens[idx]),
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "special": True,
                    }
                )

    tok_model = str(reader.meta.get("tokenizer.ggml.model", "gpt2"))
    if tok_model == "gpt2":
        pre_tok = {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        }
        decoder = {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        }
    else:
        add_sp = reader.meta.get("tokenizer.ggml.add_space_prefix", True)
        scheme = "always" if bool(add_sp) else "never"
        pre_tok = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": scheme}
        decoder = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": scheme}

    tok_obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": pre_tok,
        "post_processor": None,
        "decoder": decoder,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merge_list,
        },
    }
    tok = Tokenizer.from_str(json.dumps(tok_obj))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    return tok
