"""Fast memory-mapped HuggingFace Safetensors reader for Siphon."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from safetensors import safe_open


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 bfloat16 buffer to float32 numpy array."""
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


class SafetensorsModelReader:
    """Unified reader for single-file or sharded HuggingFace safetensors checkpoints."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.config_path = self.model_dir / "config.json"
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        elif (self.model_dir / "params.json").exists():
            with open(self.model_dir / "params.json", "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            raise FileNotFoundError(f"config.json or params.json not found in {self.model_dir}")

        self.weight_map: Dict[str, str] = {}
        index_path = None
        for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
            cand = self.model_dir / idx_name
            if cand.exists():
                index_path = cand
                break
        if index_path is not None:
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            self.weight_map = dict(idx["weight_map"])
        else:
            # Single safetensors file
            candidates = [
                self.model_dir / "model-00001-of-00001.safetensors",
                self.model_dir / "model.safetensors",
            ]
            shard_files = [p for p in candidates if p.exists()]
            if not shard_files:
                shard_files = sorted(
                    p for p in self.model_dir.glob("*.safetensors") if p.name != "mtp.safetensors"
                )
            if not shard_files:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            for sf in shard_files:
                with safe_open(str(sf), framework="numpy") as f:
                    for k in f.keys():
                        self.weight_map[k] = sf.name

        self._handles: Dict[str, object] = {}

    def _open_shard(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="numpy"
            )
        return self._handles[shard_name]

    def close(self) -> None:
        self._handles.clear()

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def keys(self) -> List[str]:
        return list(self.weight_map.keys())

    def get_slice(self, name: str):
        """Return a lazy safetensors slice object (zero-copy until indexed)."""
        shard = self.weight_map[name]
        return self._open_shard(shard).get_slice(name)

    def get_raw_u8_or_np(self, name: str) -> np.ndarray:
        """Load tensor as numpy array (uint8 / float32 / int64 / etc.)."""
        shard = self.weight_map[name]
        handle = self._open_shard(shard)
        try:
            return handle.get_tensor(name)
        except (TypeError, AttributeError):
            # Safetensors numpy backend raises TypeError/AttributeError on BF16 / F8_E4M3!
            # Read raw bytes directly from the safetensors file header.
            return self._read_raw_tensor(self.model_dir / shard, name)

    def get_f32(self, name: str) -> np.ndarray:
        """Load any tensor (F32, BF16, F16) as float32 numpy array."""
        shard = self.weight_map[name]
        path = self.model_dir / shard
        dtype_str, shape, raw = self._read_raw_bytes(path, name)
        if dtype_str == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return bf16_u16_to_f32(u16)
        if dtype_str == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype_str in ("I64", "I32", "U8", "I8"):
            dt = {"I64": np.int64, "I32": np.int32, "U8": np.uint8, "I8": np.int8}[dtype_str]
            return np.frombuffer(raw, dtype=dt).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")

    def get_bf16_u16(self, name: str) -> np.ndarray:
        """Load BF16 tensor as raw uint16 (zero conversion overhead) or convert F32->bf16 u16."""
        shard = self.weight_map[name]
        path = self.model_dir / shard
        dtype_str, shape, raw = self._read_raw_bytes(path, name)
        if dtype_str == "BF16":
            return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        arr = self.get_f32(name)
        u32 = arr.view(np.uint32)
        return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)

    def get_u8_raw(self, name: str) -> Tuple[str, Tuple[int, ...], np.ndarray]:
        """Return (dtype_str, shape, raw uint8 numpy array) without dtype conversion (ideal for NVFP4/FP8)."""
        shard = self.weight_map[name]
        path = self.model_dir / shard
        dtype_str, shape, raw = self._read_raw_bytes(path, name)
        return dtype_str, shape, np.frombuffer(raw, dtype=np.uint8).copy()

    def get_tensor_header_info(self, name: str) -> Tuple[Path, str, Tuple[int, ...], int, int]:
        """Return (shard_path, dtype_str, shape, abs_data_offset, byte_len) for direct pread."""
        shard = self.weight_map[name]
        path = self.model_dir / shard
        header, data_base = self._get_parsed_header(path)
        info = header[name]
        start, end = info["data_offsets"]
        return path, info["dtype"], tuple(info["shape"]), data_base + start, end - start

    def _get_parsed_header(self, path: Path) -> Tuple[dict, int]:
        if not hasattr(self, "_headers"):
            self._headers: Dict[str, Tuple[dict, int]] = {}
        key = str(path)
        if key not in self._headers:
            with open(path, "rb") as f:
                hlen = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(hlen).decode("utf-8"))
                self._headers[key] = (header, 8 + hlen)
        return self._headers[key]

    def _read_raw_bytes(self, path: Path, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        header, data_base = self._get_parsed_header(path)
        info = header[name]
        start, end = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(data_base + start)
            raw = f.read(end - start)
        return info["dtype"], tuple(info["shape"]), raw

    def _read_raw_tensor(self, path: Path, name: str) -> np.ndarray:
        dtype_str, shape, raw = self._read_raw_bytes(path, name)
        if dtype_str == "BF16":
            return bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(shape))
        if dtype_str in ("F8_E4M3", "U8"):
            return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
        if dtype_str == "I8":
            return np.frombuffer(raw, dtype=np.int8).reshape(shape).copy()
        if dtype_str == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype_str == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
        if dtype_str == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(shape).copy()
        if dtype_str == "I32":
            return np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype_str} for {name}")
