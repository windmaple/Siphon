"""Native 6-section S_K container reader (4 KiB and 16 KiB layouts) with 24-core OpenMP dequantization.

Supports:
  - Ling 3.2 Air (16 KiB layout, S_K codecs + FWHT-128)
  - Tencent Hy4-Flash (4 KiB / 16 KiB layout + Engram-Q8 shard)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np

from siphon.gguf_io import get_dequant_lib
from siphon.quant import quantize_int8_rowwise_np
from siphon.safetensors_io import bf16_u16_to_f32

CONTAINER_MAGIC = bytes.fromhex("5354524154410001")
CONTAINER_NUM_SECTIONS = 6

SK_FMT_TO_CODE: Dict[str, int] = {
    "S1_25": 0,
    "S1_5": 1,
    "S2_K": 2,
    "S3_K": 3,
    "S4_K": 4,
    "S5_K": 5,
    "S6_K": 6,
    "S8_K": 8,
}

SK_SUPERBLOCK_BYTES: Dict[int, int] = {
    0: 48,
    1: 58,
    2: 70,
    3: 102,
    4: 134,
    5: 166,
    6: 198,
    8: 262,
}


@dataclass
class ContainerSection:
    file_offset: int
    byte_length: int
    section_id: int
    flags: int


@dataclass
class ContainerExpertEntry:
    expert_id: int
    gu_code_id: int
    dn_code_id: int
    cluster_id: int
    flags: int
    body_offset: int
    body_bytes: int
    dn_offset: int
    aux0: int
    aux1: int


@dataclass
class ContainerTensorInfo:
    name: str
    fmt: str
    shape: Tuple[int, ...]
    offset: int
    nbytes: int
    section_id: int = 1


def _decompress_zstd(raw: bytes) -> bytes:
    """Decompress a ZSTD Section 0 manifest (handles trailing skippable alignment frames)."""
    if raw[:4] != b"\x28\xb5\x2f\xfd":
        # Plain uncompressed JSON fallback
        return raw.rstrip(b"\x00")
    try:
        import zstandard as zstd  # type: ignore

        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(raw) as reader:
            return reader.read()
    except ImportError:
        proc = subprocess.run(
            ["zstd", "-dc", "--no-check"],
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return proc.stdout


def dequant_sk_to_f32(
    raw_u8: np.ndarray, sk_code: int, n_rows: int, n_cols: int, apply_fwht64: bool = False
) -> np.ndarray:
    lib = get_dequant_lib()
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    dst = np.empty((n_rows, n_cols), dtype=np.float32)
    ok = lib.siphon_dequant_sk_rows_f32(
        int(sk_code),
        src.ctypes.data,
        dst.ctypes.data,
        int(n_rows),
        int(n_cols),
        1 if apply_fwht64 else 0,
    )
    if not ok:
        raise RuntimeError(f"siphon_dequant_sk_rows_f32 failed (code={sk_code}, shape=({n_rows}, {n_cols}))")
    return dst


def dequant_sk_to_int8(
    raw_u8: np.ndarray, sk_code: int, n_rows: int, n_cols: int, apply_fwht64: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    lib = get_dequant_lib()
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    out_q = np.empty((n_rows, n_cols), dtype=np.int8)
    out_s = np.empty((n_rows,), dtype=np.float32)
    ok = lib.siphon_dequant_sk_rows_to_int8(
        int(sk_code),
        src.ctypes.data,
        out_q.ctypes.data,
        out_s.ctypes.data,
        int(n_rows),
        int(n_cols),
        1 if apply_fwht64 else 0,
    )
    if not ok:
        raise RuntimeError(f"siphon_dequant_sk_rows_to_int8 failed (code={sk_code}, shape=({n_rows}, {n_cols}))")
    return out_q, out_s


def dequant_sk_to_int4_g64(
    raw_u8: np.ndarray, sk_code: int, n_rows: int, n_cols: int, apply_fwht64: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    lib = get_dequant_lib()
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    out_p = np.empty((n_rows, n_cols // 2), dtype=np.uint8)
    out_s = np.empty((n_rows, n_cols // 64), dtype=np.uint16)
    ok = lib.siphon_dequant_sk_rows_to_int4_g64(
        int(sk_code),
        src.ctypes.data,
        out_p.ctypes.data,
        out_s.ctypes.data,
        int(n_rows),
        int(n_cols),
        1 if apply_fwht64 else 0,
    )
    if not ok:
        raise RuntimeError(f"siphon_dequant_sk_rows_to_int4_g64 failed (code={sk_code}, shape=({n_rows}, {n_cols}))")
    return out_p, out_s


def dequant_sk_sxd_to_int4_g64(
    raw_u8: np.ndarray,
    sk_code: int,
    n_rows: int,
    n_cols: int,
    inv_sxd: Optional[np.ndarray] = None,
    fwht_size: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused OpenMP S_K dequant + optional FWHT-64/128 + optional inv_sxd scale + INT4-g64 pack."""
    lib = get_dequant_lib()
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    out_p = np.empty((n_rows, n_cols // 2), dtype=np.uint8)
    out_s = np.empty((n_rows, n_cols // 64), dtype=np.uint16)
    sxd_ptr = 0
    sxd_arr = None
    if inv_sxd is not None:
        sxd_arr = np.ascontiguousarray(inv_sxd, dtype=np.float32)
        sxd_ptr = sxd_arr.ctypes.data
    ok = lib.siphon_dequant_sk_rows_sxd_int4_g64(
        int(sk_code),
        src.ctypes.data,
        sxd_ptr,
        out_p.ctypes.data,
        out_s.ctypes.data,
        int(n_rows),
        int(n_cols),
        int(fwht_size),
    )
    if not ok:
        raise RuntimeError(
            f"siphon_dequant_sk_rows_sxd_int4_g64 failed (code={sk_code}, shape=({n_rows}, {n_cols}))"
        )
    return out_p, out_s


class SkContainerReader:
    """Zero-copy `os.pread` reader for 6-section S_K model and Engram container shards.

    Supports both single container files and split `.part-aa` / `.part-ab` ... parts.
    """

    @staticmethod
    def is_container(path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with open(p, "rb") as f:
                return f.read(len(CONTAINER_MAGIC)) == CONTAINER_MAGIC
        except OSError:
            return False

    def __init__(self, path: str | Path):
        self.path = Path(path)
        part_paths = self._resolve_parts(self.path)
        self._fds: List[int] = [os.open(str(p), os.O_RDONLY) for p in part_paths]
        self._part_starts: List[int] = []
        self._part_sizes: List[int] = []
        cur = 0
        for fd in self._fds:
            sz = os.fstat(fd).st_size
            self._part_starts.append(cur)
            self._part_sizes.append(sz)
            cur += sz
        self.file_size = cur
        self.fd = self._fds[0]
        frame = self._pread(4096, 0)
        if len(frame) < 4096 or frame[:8] != CONTAINER_MAGIC:
            self.close()
            raise ValueError(f"Invalid S_K container magic in {self.path}")

        self.flags, self.profile, self.num_sections = struct.unpack_from("<IHH", frame, 8)
        if self.num_sections != CONTAINER_NUM_SECTIONS:
            self.close()
            raise ValueError(f"Unexpected S_K container num_sections={self.num_sections}")

        self.sections, self.page_size = self._parse_section_table(frame)

        # Section 0: ZSTD-compressed JSON manifest
        s0 = self.sections[0]
        raw_s0 = self._pread(s0.byte_length, s0.file_offset)
        manifest_bytes = _decompress_zstd(raw_s0)
        self.manifest: dict = json.loads(manifest_bytes.decode("utf-8"))

        # Index Section 1 trunk tensors and Section 2 auxiliary tensors
        self.trunk: Dict[str, ContainerTensorInfo] = {}
        self.sec2: Dict[str, ContainerTensorInfo] = {}
        for key in ("trunk", "trunk_tensors", "tensors"):
            arr = self.manifest.get(key)
            if isinstance(arr, list):
                for t in arr:
                    ti = ContainerTensorInfo(
                        name=str(t["name"]),
                        fmt=str(t.get("format", t.get("dtype", "F32"))),
                        shape=tuple(int(d) for d in t.get("shape", [])),
                        offset=int(t.get("offset", 0)),
                        nbytes=int(t.get("bytes", 0)),
                        section_id=1,
                    )
                    self.trunk[ti.name] = ti
        for key in ("sec2", "section2_tensors", "tiering_tensors"):
            arr = self.manifest.get(key)
            if isinstance(arr, list):
                for t in arr:
                    ti = ContainerTensorInfo(
                        name=str(t["name"]),
                        fmt=str(t.get("format", t.get("dtype", "F32"))),
                        shape=tuple(int(d) for d in t.get("shape", [])),
                        offset=int(t.get("offset", 0)),
                        nbytes=int(t.get("bytes", 0)),
                        section_id=2,
                    )
                    self.sec2[ti.name] = ti

        # Section 3: Expert directory (32 B entries + optional 2 B vram_load_order)
        self.experts: List[ContainerExpertEntry] = []
        s3 = self.sections[3]
        if s3.byte_length > 0:
            raw_s3 = self._pread(s3.byte_length, s3.file_offset)
            has_order = bool(s3.flags & 1)
            entry_sz = 34 if has_order else 32
            n_manifest = self._manifest_expert_count()
            if self.page_size == 16384 and n_manifest > 0:
                n_entries = n_manifest
            else:
                n_entries = s3.byte_length // entry_sz
            for i in range(n_entries):
                eid, gu_c, dn_c, cl, fl, boff, bbytes, doff, a0, a1 = struct.unpack_from(
                    "<HBBHHQIIII", raw_s3, i * 32
                )
                self.experts.append(
                    ContainerExpertEntry(eid, gu_c, dn_c, cl, fl, boff, bbytes, doff, a0, a1)
                )

    @staticmethod
    def _resolve_parts(p: Path) -> List[Path]:
        s = str(p)
        if ".part-" in s:
            prefix = s.rsplit(".part-", 1)[0] + ".part-"
            parent = p.parent
            parts = sorted(
                cand for cand in parent.iterdir()
                if cand.is_file() and str(cand).startswith(prefix)
            )
            if parts:
                return parts
        if not p.exists():
            prefix = s + ".part-"
            parent = p.parent
            if parent.is_dir():
                parts = sorted(
                    cand for cand in parent.iterdir()
                    if cand.is_file() and str(cand).startswith(prefix)
                )
                if parts:
                    return parts
        return [p]

    def _pread(self, nbytes: int, offset: int) -> bytes:
        if len(self._fds) == 1:
            return os.pread(self._fds[0], nbytes, offset)
        chunks: List[bytes] = []
        rem = nbytes
        pos = offset
        for fd, start, sz in zip(self._fds, self._part_starts, self._part_sizes):
            if rem <= 0:
                break
            end = start + sz
            if pos >= end:
                continue
            local_off = pos - start
            take = min(rem, end - pos)
            chunks.append(os.pread(fd, take, local_off))
            pos += take
            rem -= take
        return b"".join(chunks)

    def _manifest_expert_count(self) -> int:
        # Ling-3.2-Air or Hy4 or Inkling manifest expert counts
        for k1, k2 in (
            ("num_moe_layers", "num_experts_per_layer"),
            ("num_physical_layers", "num_experts_per_layer"),
            ("n_moe_layers", "n_experts"),
        ):
            if k1 in self.manifest and k2 in self.manifest:
                return int(self.manifest[k1]) * int(self.manifest[k2])
        cfg = self.manifest.get("config", {})
        tc = cfg.get("text_config", cfg)
        if "num_hidden_layers" in tc and ("num_experts" in tc or "n_routed_experts" in tc):
            nl = int(tc["num_hidden_layers"]) - int(tc.get("first_k_dense_replace", 0))
            ne = int(tc.get("num_experts", tc.get("n_routed_experts", 0)))
            return nl * ne
        return 0

    def _parse_section_table(self, frame: bytes) -> Tuple[List[ContainerSection], int]:
        def _probe(table_off: int, page: int) -> Tuple[bool, List[ContainerSection]]:
            secs = []
            ok = True
            any_sec = False
            for i in range(CONTAINER_NUM_SECTIONS):
                foff, blen, _sha, sid, sfl, _res = struct.unpack_from("<QQ32sIIQ", frame, table_off + i * 64)
                secs.append(ContainerSection(foff, blen, sid, sfl))
                if sid != i:
                    ok = False
                if blen > 0:
                    any_sec = True
                    if foff % page != 0 or foff < 4096 or foff + blen > self.file_size:
                        ok = False
            return ok and any_sec, secs

        ok16, s16 = _probe(0x20, 16384)
        if ok16:
            return s16, 16384
        ok4, s4 = _probe(0x10, 4096)
        if ok4:
            return s4, 4096
        raise ValueError(f"Invalid S_K container header section table in {self.path}")

    @property
    def arch(self) -> str:
        fam = next((v for k, v in self.manifest.items() if k.endswith("_family") and isinstance(v, str) and v), "")
        return str(
            self.manifest.get("arch")
            or fam
            or self.manifest.get("config", {}).get("model_type", "")
        )

    def has_trunk(self, name: str) -> bool:
        return name in self.trunk

    def read_raw(self, ti: ContainerTensorInfo) -> bytes:
        sec = self.sections[ti.section_id]
        return self._pread(ti.nbytes, sec.file_offset + ti.offset)

    def get_trunk_f32(self, name: str) -> np.ndarray:
        ti = self.trunk[name]
        raw = self.read_raw(ti)
        fmt = ti.fmt
        if fmt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif fmt == "BF16":
            arr = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16))
        elif fmt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif fmt in ("Q8_ROW", "Q8ROW"):
            rows = int(ti.shape[0])
            cols = int(np.prod(ti.shape[1:])) if len(ti.shape) > 1 else 1
            scales = np.frombuffer(raw[: rows * 4], dtype=np.float32)
            qs = np.frombuffer(raw[rows * 4 : rows * 4 + rows * cols], dtype=np.int8).reshape(rows, cols)
            arr = qs.astype(np.float32) * scales[:, None]
        elif fmt in SK_FMT_TO_CODE:
            rows = int(ti.shape[0]) if len(ti.shape) > 1 else 1
            cols = int(ti.shape[-1])
            arr = dequant_sk_to_f32(np.frombuffer(raw, dtype=np.uint8), SK_FMT_TO_CODE[fmt], rows, cols, False)
        else:
            raise ValueError(f"Unsupported S_K container tensor format '{fmt}' for {name}")
        return arr.reshape(ti.shape) if ti.shape else arr

    def get_trunk_int8(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        ti = self.trunk[name]
        fmt = ti.fmt
        rows = int(ti.shape[0])
        cols = int(np.prod(ti.shape[1:]))
        if fmt in SK_FMT_TO_CODE:
            raw = self.read_raw(ti)
            return dequant_sk_to_int8(np.frombuffer(raw, dtype=np.uint8), SK_FMT_TO_CODE[fmt], rows, cols, False)
        if fmt in ("Q8_ROW", "Q8ROW"):
            raw = self.read_raw(ti)
            scales = np.frombuffer(raw[: rows * 4], dtype=np.float32).copy()
            qs = np.frombuffer(raw[rows * 4 : rows * 4 + rows * cols], dtype=np.int8).reshape(rows, cols).copy()
            return qs, scales
        return quantize_int8_rowwise_np(self.get_trunk_f32(name).reshape(rows, cols))

    def read_expert_body(self, dir_idx: int) -> Tuple[ContainerExpertEntry, bytes]:
        ent = self.experts[dir_idx]
        s4 = self.sections[4]
        return ent, self._pread(ent.body_bytes, s4.file_offset + ent.body_offset)

    def close(self) -> None:
        for fd in getattr(self, "_fds", []):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._fds = []
        self.fd = -1
