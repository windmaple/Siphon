"""3-Tier TPU HBM <-> tpu-sync Host DRAM <-> SSD Expert & KV Pool for TorchTPU.

Architecture:
  - Tier 1 (TPU HBM): Fixed-capacity pool tensor `hbm_pool` of shape
    `(hbm_slots, slot_rows, 128)` dtype `torch.int32` on `device="tpu"`,
    managed by a unified cross-layer adaptive LRU hot-expert cache.
  - Tier 2 (Pinned Host DRAM via google/tpu-sync-torch): `KVCacheManager`
    allocates a page-locked, DMA-mapped POSIX `/dev/shm` host slab holding
    `host_slots` experts (`<= total_experts`). Packed experts are written
    zero-copy into the DMA-mapped slab at `offset=header_bytes` (4096 B),
    and HBM misses stream via coalesced zero-copy PJRT DMA (`mgr.h2d(...)`)
    at ~13-14 GB/s.
  - Tier 3 (SSD cold backing store on `~/data`, automatic when total experts
    exceed Tier 2 `/dev/shm` budget): A flat binary `.slab` file on SSD stores
    all `total_experts` packed slots. Tier 2 acts as an LRU warm cache in
    `/dev/shm`, and Tier 2 misses read directly from SSD via `os.pread` into
    a victim `/dev/shm` slot before triggering `tpu-sync` H2D DMA into HBM.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_FORCE_CPU = os.environ.get("SIPHON_FORCE_CPU", "").strip().lower() in ("1", "true", "yes")
# POSIX shared-memory mount required by google/tpu-sync-torch's RAIDEN SHM transport.
_POSIX_SHM_DIR = "/dev/shm"  # noqa: S108

if _FORCE_CPU:
    HAS_TORCH_TPU = False
    _TorchKVCacheManager = None
    HAS_TPU_SYNC = False
else:
    try:
        import torch_tpu  # noqa: F401
        HAS_TORCH_TPU = (
            hasattr(torch, "accelerator")
            and torch.accelerator.is_available()
            and torch.accelerator.current_accelerator().type == "tpu"
        )
        if HAS_TORCH_TPU:
            from siphon.kernels import configure_tpu_precision

            configure_tpu_precision(True)
    except Exception:
        HAS_TORCH_TPU = False

    try:
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager as _TorchKVCacheManager
        HAS_TPU_SYNC = True
    except Exception:
        _TorchKVCacheManager = None
        HAS_TPU_SYNC = False


def get_device(prefer_tpu: bool = True) -> torch.device:
    if prefer_tpu and HAS_TORCH_TPU:
        return torch.device("tpu")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "tpu" and HAS_TORCH_TPU:
        torch.accelerator.synchronize()


@dataclass
class PoolTelemetry:
    total_lookups: int = 0
    hbm_hits: int = 0
    hbm_misses: int = 0
    dma_bytes_h2d: int = 0
    dma_time_s: float = 0.0
    evictions: int = 0
    ssd_reads: int = 0
    ssd_bytes: int = 0
    ssd_time_s: float = 0.0

    @property
    def hit_rate(self) -> float:
        return (self.hbm_hits / self.total_lookups) if self.total_lookups > 0 else 0.0

    @property
    def h2d_gb_s(self) -> float:
        return (self.dma_bytes_h2d / 1e9 / self.dma_time_s) if self.dma_time_s > 0 else 0.0

    @property
    def ssd_gb_s(self) -> float:
        return (self.ssd_bytes / 1e9 / self.ssd_time_s) if self.ssd_time_s > 0 else 0.0

    def summary(self) -> str:
        s = (
            f"lookups={self.total_lookups} hit_rate={self.hit_rate*100:.1f}% "
            f"(hits={self.hbm_hits}, misses={self.hbm_misses}, evictions={self.evictions}) "
            f"h2d={self.dma_bytes_h2d/1e9:.2f}GB in {self.dma_time_s*1000:.1f}ms "
            f"({self.h2d_gb_s:.1f} GB/s)"
        )
        if self.ssd_reads > 0:
            s += (
                f" ssd={self.ssd_reads} ({self.ssd_bytes/1e9:.2f}GB in "
                f"{self.ssd_time_s*1000:.1f}ms, {self.ssd_gb_s:.2f} GB/s)"
            )
        return s


def _coalesce_spans(
    src_ids: Sequence[int], dst_ids: Sequence[int]
) -> Tuple[List[int], List[int], List[int]]:
    if not src_ids:
        return [], [], []
    pairs = sorted(zip(src_ids, dst_ids))
    s_out = [pairs[0][0]]
    d_out = [pairs[0][1]]
    sz_out = [1]
    for s, d in pairs[1:]:
        if s == s_out[-1] + sz_out[-1] and d == d_out[-1] + sz_out[-1]:
            sz_out[-1] += 1
        else:
            s_out.append(s)
            d_out.append(d)
            sz_out.append(1)
    return s_out, d_out, sz_out


class TpuSyncExpertPool:
    """Unified cross-layer 3-tier MoE expert cache for TorchTPU + google/tpu-sync.

    Tier 1: TPU HBM (`hbm_pool`, `device="tpu"`, LRU).
    Tier 2: `tpu-sync-torch` DMA-mapped POSIX `/dev/shm` slab (`host_slots`).
    Tier 3: Optional SSD cold slab file on `~/data` (`os.pread` when `total_experts > host_slots`).
    """

    def __init__(
        self,
        num_layers: int,
        num_experts_per_layer: int,
        slot_shape: Tuple[int, int],
        hbm_slots: int,
        *,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
        model_uid: Optional[str] = None,
        max_host_gb: float = 21.0,
        ssd_slab_path: Optional[str | Path] = None,
        on_demand_loader: Optional[Callable[[int], np.ndarray]] = None,
        ssd_loader_workers: int = 1,
        eviction_policy: str = "lru",
        pinned_slots: int = 0,
        device: Optional[torch.device] = None,
    ):
        self.num_layers = num_layers
        self.num_experts_per_layer = num_experts_per_layer
        self.total_experts = num_layers * num_experts_per_layer
        self.slot_shape = slot_shape
        self.slot_rows, self.slot_cols = slot_shape
        self.slot_bytes = self.slot_rows * self.slot_cols * 4
        self.hbm_slots = min(hbm_slots, self.total_experts)
        self.pinned_slots = max(0, min(int(pinned_slots), self.hbm_slots))
        self.device = device if device is not None else get_device(prefer_tpu=use_tpu_sync)
        self.is_tpu = self.device.type == "tpu"
        self.use_tpu_sync = bool(use_tpu_sync and HAS_TPU_SYNC and self.is_tpu)
        self.enable_shm = bool(enable_shm)
        self.eviction_policy = eviction_policy
        self.telemetry = PoolTelemetry()
        self._on_demand_loader = on_demand_loader
        self._io_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=int(ssd_loader_workers))
            if int(ssd_loader_workers) > 1
            else None
        )

        # Determine Tier 2 host slab capacity (capped to fit cleanly in /dev/shm)
        max_host_slots = max(self.hbm_slots, int((max_host_gb * (1024**3)) // self.slot_bytes))
        self.host_slots = min(self.total_experts, max_host_slots)
        self.uses_ssd_tier = (self.host_slots < self.total_experts) or (on_demand_loader is not None)

        # Tier 3 SSD cold store setup if total_experts > host_slots (unless on_demand_loader handles SSD reads)
        self._ssd_path: Optional[Path] = None
        self._ssd_fd: Optional[int] = None
        self._ssd_is_prepopulated = False
        if self.uses_ssd_tier and self._on_demand_loader is None:
            if ssd_slab_path is None:
                raise ValueError(
                    f"Model requires {self.total_experts * self.slot_bytes / (1024**3):.1f} GiB "
                    f"host expert storage (> max_host_gb={max_host_gb:.1f} GiB). "
                    f"Provide `ssd_slab_path` on ~/data for Tier-3 SSD cold overflow."
                )
            self._ssd_path = Path(ssd_slab_path)
            self._ssd_path.parent.mkdir(parents=True, exist_ok=True)
            expected_bytes = self.total_experts * self.slot_bytes
            if self._ssd_path.exists() and self._ssd_path.stat().st_size == expected_bytes:
                self._ssd_is_prepopulated = True
                self._ssd_fd = os.open(str(self._ssd_path), os.O_RDONLY)
            else:
                self._ssd_fd = os.open(str(self._ssd_path), os.O_RDWR | os.O_CREAT, 0o644)
                os.ftruncate(self._ssd_fd, expected_bytes)

        # Tier 2 backing: tpu-sync-torch zero-copy /dev/shm DMA slab OR CPU fallback array
        self._mgr = None
        self._shm_memmap: Optional[np.memmap] = None
        self._shm_paths_to_unlink: List[str] = []
        self._host_fallback: Optional[np.ndarray] = None
        self.warm_booted = False

        try:
            # Tier 1: Allocate tile-aligned HBM pool tensor on TorchTPU (or CPU)
            self.hbm_pool = torch.zeros(
                (self.hbm_slots, self.slot_rows, self.slot_cols),
                dtype=torch.int32,
                device=self.device,
            )

            # Tier 1 LRU state: global_id -> hbm_slot
            self._lru: OrderedDict[int, int] = OrderedDict()
            self._free_slots: List[int] = list(range(self.hbm_slots - 1, -1, -1))

            # Tier 2 LRU state (only active when uses_ssd_tier=True): global_id -> host_slot
            self._host_lru: OrderedDict[int, int] = OrderedDict()
            self._free_host_slots: List[int] = list(range(self.host_slots - 1, -1, -1))

            if self.use_tpu_sync:
                self._init_tpu_sync_slab(model_uid)
            else:
                self._host_fallback = np.zeros(
                    (self.host_slots, self.slot_rows, self.slot_cols), dtype=np.int32
                )
        except Exception:
            self.close()
            raise

        if self._ssd_is_prepopulated:
            self.warm_booted = True

    def _init_tpu_sync_slab(self, model_uid: Optional[str]) -> None:
        assert _TorchKVCacheManager is not None
        # Reap any orphaned ephemeral SHM files left behind by previously SIGKILLed runs
        if os.path.isdir(_POSIX_SHM_DIR):
            for fname in os.listdir(_POSIX_SHM_DIR):
                if not fname.startswith("siphon_ephem_"):
                    continue
                parts = fname.split("_")
                if len(parts) >= 3 and parts[2].isdigit():
                    pid = int(parts[2])
                    if pid != os.getpid() and not os.path.exists(f"/proc/{pid}"):
                        try:
                            os.unlink(os.path.join(_POSIX_SHM_DIR, fname))
                        except OSError:
                            pass
        if self.enable_shm and model_uid and not self.uses_ssd_tier:
            shm_key = f"siphon_{model_uid}"
            srv_name = "warm0"
        else:
            shm_key = f"siphon_ephem_{os.getpid()}_{id(self)}"
            srv_name = "e0"

        shm_file = os.path.join(_POSIX_SHM_DIR, f"{shm_key}_{srv_name}_dev_0")
        shm_lock = f"{shm_file}.lock"
        existed_before = os.path.exists(shm_file)

        old_key = os.environ.get("RAIDEN_SHM_KEY")
        old_srv = os.environ.get("RAIDEN_SHM_SERVER_NAME")
        os.environ["RAIDEN_SHM_KEY"] = shm_key
        os.environ["RAIDEN_SHM_SERVER_NAME"] = srv_name
        try:
            self._mgr = _TorchKVCacheManager(
                kv_caches=[[self.hbm_pool]],
                local_control_port=0,
                host_blocks_to_allocate=self.host_slots,
                unsafe_skip_buffer_lock=True,
                parallelism=1,
                enable_shm=True,
            )
        finally:
            if old_key is None:
                os.environ.pop("RAIDEN_SHM_KEY", None)
            else:
                os.environ["RAIDEN_SHM_KEY"] = old_key
            if old_srv is None:
                os.environ.pop("RAIDEN_SHM_SERVER_NAME", None)
            else:
                os.environ["RAIDEN_SHM_SERVER_NAME"] = old_srv

        expected_data_bytes = self.host_slots * self.slot_bytes
        fsize = os.path.getsize(shm_file)
        header_bytes = fsize - expected_data_bytes
        if header_bytes < 0 or header_bytes % 4096 != 0:
            raise RuntimeError(
                f"Unexpected tpu-sync SHM slab layout: file={fsize} B, "
                f"expected_data={expected_data_bytes} B, header={header_bytes} B"
            )

        self._shm_memmap = np.memmap(
            shm_file,
            dtype=np.int32,
            mode="r+",
            offset=header_bytes,
            shape=(self.host_slots, self.slot_rows, self.slot_cols),
        )
        self.warm_booted = bool(self.enable_shm and model_uid and existed_before and not self.uses_ssd_tier)

        if not (self.enable_shm and model_uid and not self.uses_ssd_tier):
            self._shm_paths_to_unlink = [shm_file, shm_lock]
            atexit.register(self._cleanup_shm)

    def _cleanup_shm(self) -> None:
        self._shm_memmap = None
        for p in self._shm_paths_to_unlink:
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._shm_paths_to_unlink = []

    def reset_telemetry(self) -> None:
        self.telemetry = PoolTelemetry()

    def close(self) -> None:
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        if self._ssd_fd is not None:
            try:
                os.close(self._ssd_fd)
            except OSError:
                pass
            self._ssd_fd = None
        self._mgr = None
        self._cleanup_shm()
        self.hbm_pool = None
        self._host_fallback = None

    @property
    def backend_name(self) -> str:
        if self._mgr is not None:
            return "tpu_sync_dma+ssd" if self.uses_ssd_tier else "tpu_sync_dma"
        return "torch_fallback+ssd" if self.uses_ssd_tier else "torch_fallback"

    def global_id(self, layer_idx: int, expert_id: int) -> int:
        return layer_idx * self.num_experts_per_layer + expert_id

    def _host_view(self) -> np.ndarray:
        if self._shm_memmap is not None:
            return self._shm_memmap
        assert self._host_fallback is not None
        return self._host_fallback

    def _maybe_tile_for_dma(self, arr: np.ndarray) -> np.ndarray:
        """Pre-tile `(..., R, C)` into TPU v5e `(8, 128)` HBM physical tile order when `C > 128`.

        `tpu-sync-torch` DMAs raw host slab bytes directly into TPU HBM bypassing XLA layout
        conversion. For `C == 128`, row-major is already `(8, 128)` tile-order; for `C > 128`
        (e.g. col-major `(504, 2304)` Inkling-2-Mini slabs), pre-tiling `(R//8, C//128, 8, 128)`
        at load time makes raw H2D DMA land in bit-exact XLA layout with zero runtime cost.
        """
        if self._mgr is None or self.slot_cols <= 128:
            return arr
        R, C = self.slot_rows, self.slot_cols
        assert R % 8 == 0 and C % 128 == 0, f"TPU DMA pre-tiling requires (R%8==0, C%128==0), got ({R}, {C})"
        if arr.ndim == 2:
            return np.ascontiguousarray(
                arr.reshape(R // 8, 8, C // 128, 128).transpose(0, 2, 1, 3)
            ).reshape(R, C)
        n = arr.shape[0]
        return np.ascontiguousarray(
            arr.reshape(n, R // 8, 8, C // 128, 128).transpose(0, 1, 3, 2, 4)
        ).reshape(n, R, C)

    def populate_expert(self, global_id: int, packed_int32: np.ndarray) -> None:
        """Write one packed expert [slot_rows, slot_cols] int32 into Tier 3 SSD and/or Tier 2 Host."""
        arr = self._maybe_tile_for_dma(np.ascontiguousarray(packed_int32, dtype=np.int32))
        if self.uses_ssd_tier:
            assert self._ssd_fd is not None
            os.pwrite(self._ssd_fd, arr.tobytes(), global_id * self.slot_bytes)
            if self._free_host_slots:
                h_slot = self._free_host_slots.pop()
                self._host_view()[h_slot] = arr
                self._host_lru[global_id] = h_slot
        else:
            self._host_view()[global_id] = arr

    def populate_batch(self, global_ids: Sequence[int], packed_batch: np.ndarray) -> None:
        """Write a batch [N, slot_rows, slot_cols] int32 into Tier 3 SSD and/or Tier 2 Host."""
        arr = self._maybe_tile_for_dma(np.ascontiguousarray(packed_batch, dtype=np.int32))
        if self.uses_ssd_tier:
            assert self._ssd_fd is not None
            # Check if global_ids are contiguous for a single fast pwrite!
            n = len(global_ids)
            if n > 0 and all(global_ids[i] == global_ids[0] + i for i in range(n)):
                os.pwrite(self._ssd_fd, arr.tobytes(), global_ids[0] * self.slot_bytes)
            else:
                for i, gid in enumerate(global_ids):
                    os.pwrite(self._ssd_fd, arr[i].tobytes(), gid * self.slot_bytes)
            # Opportunistically fill Tier 2 host slab while free slots remain
            host_v = self._host_view()
            for i, gid in enumerate(global_ids):
                if not self._free_host_slots:
                    break
                h_slot = self._free_host_slots.pop()
                host_v[h_slot] = arr[i]
                self._host_lru[int(gid)] = h_slot
        else:
            host_v = self._host_view()
            n = len(global_ids)
            if n > 0 and all(global_ids[i] == global_ids[0] + i for i in range(n)):
                g0 = int(global_ids[0])
                host_v[g0 : g0 + n] = arr
            else:
                for i, gid in enumerate(global_ids):
                    host_v[int(gid)] = arr[i]

    def finalize_loading(self, warm_priority_ids: Optional[Sequence[int]] = None) -> None:
        """Warm-fill TPU HBM pool from Tier 2 Host DRAM via tpu-sync H2D DMA."""
        if self.uses_ssd_tier and self._ssd_is_prepopulated and not self._host_lru:
            # Pre-fill Tier 2 host slab from pre-existing SSD slab
            n_pre = min(self.host_slots, self.total_experts)
            gids_pre = (
                list(warm_priority_ids[:n_pre])
                if warm_priority_ids is not None
                else list(range(n_pre))
            )
            self._ensure_in_host_tier(gids_pre, record_telemetry=False)

        if warm_priority_ids is None:
            init_gids = [] if self._on_demand_loader is not None else list(range(self.hbm_slots))
        else:
            seen = set()
            init_gids = []
            # Pinned prefix (gid 0..pinned_slots-1) always occupies fixed HBM slots 0..pinned_slots-1
            for g in range(self.pinned_slots):
                seen.add(g)
                init_gids.append(g)
            for g in warm_priority_ids:
                ig = int(g)
                if ig not in seen:
                    seen.add(ig)
                    init_gids.append(ig)
                if len(init_gids) >= self.hbm_slots:
                    break
            if self._on_demand_loader is None:
                for g in range(self.total_experts):
                    if len(init_gids) >= self.hbm_slots:
                        break
                    if g not in seen:
                        seen.add(g)
                        init_gids.append(g)

        if not init_gids:
            return

        host_slots_for_init = self._ensure_in_host_tier(init_gids, record_telemetry=False)

        dst_slots = []
        for g in init_gids:
            slot = self._free_slots.pop()
            if g < self.pinned_slots:
                assert slot == g, f"Pinned gid {g} must map to fixed HBM slot {g}, got {slot}"
            else:
                self._lru[g] = slot
            dst_slots.append(slot)

        if self._mgr is not None:
            src_offs, dst_offs, sizes = _coalesce_spans(host_slots_for_init, dst_slots)
            fut = self._mgr.h2d(src_offs, dst_offs, sizes)
            if hasattr(fut, "Await"):
                fut.Await()
        else:
            host_v = self._host_view()
            idx_t = torch.tensor(dst_slots, dtype=torch.long, device=self.device)
            vals_t = torch.from_numpy(np.ascontiguousarray(host_v[host_slots_for_init])).to(self.device)
            self.hbm_pool.index_copy_(0, idx_t, vals_t)
            sync_device(self.device)

    def _ensure_in_host_tier(
        self, global_ids: Sequence[int], record_telemetry: bool = True
    ) -> List[int]:
        """Ensure all `global_ids` reside in Tier 2 Host DRAM, reading from Tier 3 SSD on misses."""
        if not self.uses_ssd_tier:
            return [int(g) for g in global_ids]

        assert self._ssd_fd is not None or self._on_demand_loader is not None
        host_v = self._host_view()
        pinned = set(int(g) for g in global_ids)
        miss_pairs: List[Tuple[int, int]] = []  # (gid, host_slot)

        for g in global_ids:
            ig = int(g)
            if ig in self._host_lru:
                self._host_lru.move_to_end(ig)
            else:
                if self._free_host_slots:
                    h_slot = self._free_host_slots.pop()
                else:
                    victim_gid = None
                    for cand in self._host_lru:
                        if cand not in pinned:
                            victim_gid = cand
                            break
                    if victim_gid is None:
                        raise RuntimeError(
                            f"Host DRAM slab ({self.host_slots} slots) too small for "
                            f"{len(pinned)} active experts!"
                        )
                    h_slot = self._host_lru.pop(victim_gid)
                self._host_lru[ig] = h_slot
                miss_pairs.append((ig, h_slot))

        if miss_pairs:
            t0 = time.perf_counter()
            if self._on_demand_loader is not None:
                if self._io_pool is not None and len(miss_pairs) >= 2:
                    loader = self._on_demand_loader

                    def _load_one(pair: Tuple[int, int]) -> None:
                        ig, h_slot = pair
                        arr = np.ascontiguousarray(loader(ig), dtype=np.int32).reshape(self.slot_rows, self.slot_cols)
                        host_v[h_slot] = self._maybe_tile_for_dma(arr)

                    list(self._io_pool.map(_load_one, miss_pairs))
                else:
                    for ig, h_slot in miss_pairs:
                        arr = np.ascontiguousarray(self._on_demand_loader(ig), dtype=np.int32).reshape(self.slot_rows, self.slot_cols)
                        host_v[h_slot] = self._maybe_tile_for_dma(arr)
            else:
                assert self._ssd_fd is not None
                for ig, h_slot in miss_pairs:
                    raw = os.pread(self._ssd_fd, self.slot_bytes, ig * self.slot_bytes)
                    host_v[h_slot] = np.frombuffer(raw, dtype=np.int32).reshape(
                        self.slot_rows, self.slot_cols
                    )
            dt = time.perf_counter() - t0
            if record_telemetry:
                self.telemetry.ssd_reads += len(miss_pairs)
                self.telemetry.ssd_bytes += len(miss_pairs) * self.slot_bytes
                self.telemetry.ssd_time_s += dt

        return [self._host_lru[int(g)] for g in global_ids]

    def record_pinned_hits(self, n: int) -> None:
        """Record zero-sync HBM hits for permanently pinned prefix slots."""
        self.telemetry.total_lookups += n
        self.telemetry.hbm_hits += n

    def ensure_resident_batch(self, global_ids: Sequence[int]) -> List[int]:
        """Ensure all `global_ids` are resident in TPU HBM and return their HBM slot indices."""
        unique_ids: List[int] = []
        seen = set()
        for g in global_ids:
            ig = int(g)
            if ig not in seen:
                seen.add(ig)
                unique_ids.append(ig)

        pinned = set(unique_ids)
        miss_gids: List[int] = []
        miss_hbm_slots: List[int] = []

        for gid in unique_ids:
            self.telemetry.total_lookups += 1
            if gid < self.pinned_slots:
                self.telemetry.hbm_hits += 1
            elif gid in self._lru:
                self.telemetry.hbm_hits += 1
                self._lru.move_to_end(gid)
            else:
                self.telemetry.hbm_misses += 1
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    victim_gid = None
                    it_cands = reversed(self._lru) if self.eviction_policy == "mru" else iter(self._lru)
                    for cand_gid in it_cands:
                        if cand_gid not in pinned:
                            victim_gid = cand_gid
                            break
                    if victim_gid is None:
                        raise RuntimeError(
                            f"HBM expert cache ({self.hbm_slots} slots) too small for "
                            f"{len(unique_ids)} simultaneously active experts!"
                        )
                    slot = self._lru.pop(victim_gid)
                    self.telemetry.evictions += 1
                self._lru[gid] = slot
                miss_gids.append(gid)
                miss_hbm_slots.append(slot)

        if miss_gids:
            # First ensure missed experts are in Tier 2 Host DRAM (auto-reads Tier 3 SSD if needed)
            miss_host_slots = self._ensure_in_host_tier(miss_gids, record_telemetry=True)

            t0 = time.perf_counter()
            if self._mgr is not None:
                src_offs, dst_offs, sizes = _coalesce_spans(miss_host_slots, miss_hbm_slots)
                fut = self._mgr.h2d(src_offs, dst_offs, sizes)
                if hasattr(fut, "Await"):
                    fut.Await()
            else:
                host_v = self._host_view()
                idx_t = torch.tensor(miss_hbm_slots, dtype=torch.long, device=self.device)
                vals_t = torch.from_numpy(np.ascontiguousarray(host_v[miss_host_slots])).to(
                    self.device
                )
                self.hbm_pool.index_copy_(0, idx_t, vals_t)
                sync_device(self.device)
            dt = time.perf_counter() - t0
            self.telemetry.dma_time_s += dt
            self.telemetry.dma_bytes_h2d += len(miss_gids) * self.slot_bytes

        return [int(g) if int(g) < self.pinned_slots else self._lru[int(g)] for g in global_ids]

    def prefetch_async(
        self, global_ids: Sequence[int], pinned_gids: Optional[Sequence[int]] = None
    ) -> Optional[Tuple[object, int, float]]:
        """Launch non-blocking `tpu-sync` H2D DMA for upcoming slots (overlaps with TPU compute).

        Returns a handle to pass to `await_prefetch()`, or None if all slots are already
        resident or async `tpu-sync` DMA is unavailable.
        """
        if self._mgr is None:
            return None
        unique_ids: List[int] = []
        seen = set()
        for g in global_ids:
            ig = int(g)
            if ig not in seen:
                seen.add(ig)
                unique_ids.append(ig)

        pinned = set(unique_ids)
        if pinned_gids is not None:
            for g in pinned_gids:
                pinned.add(int(g))

        miss_gids: List[int] = []
        miss_hbm_slots: List[int] = []

        for gid in unique_ids:
            if gid in self._lru:
                self._lru.move_to_end(gid)
            else:
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    victim_gid = None
                    it_cands = reversed(self._lru) if self.eviction_policy == "mru" else iter(self._lru)
                    for cand_gid in it_cands:
                        if cand_gid not in pinned:
                            victim_gid = cand_gid
                            break
                    if victim_gid is None:
                        # Not enough unpinned HBM slots to double-buffer; skip prefetch safely.
                        return None
                    slot = self._lru.pop(victim_gid)
                    self.telemetry.evictions += 1
                self._lru[gid] = slot
                miss_gids.append(gid)
                miss_hbm_slots.append(slot)

        if not miss_gids:
            return None

        self.telemetry.hbm_misses += len(miss_gids)
        # Note: total_lookups will be counted when ensure_resident_batch runs; subtract
        # prefetched misses from future hbm_hits to keep telemetry accurate.
        self.telemetry.hbm_hits -= len(miss_gids)
        miss_host_slots = self._ensure_in_host_tier(miss_gids, record_telemetry=True)
        src_offs, dst_offs, sizes = _coalesce_spans(miss_host_slots, miss_hbm_slots)
        fut = self._mgr.h2d(src_offs, dst_offs, sizes)
        return (fut, len(miss_gids))

    def await_prefetch(self, handle: Optional[Tuple[object, int]]) -> None:
        """Wait for an in-flight `prefetch_async()` H2D DMA future to complete."""
        if handle is None:
            return
        fut, n_misses = handle
        t0 = time.perf_counter()
        if hasattr(fut, "Await"):
            fut.Await()
        dt = time.perf_counter() - t0
        self.telemetry.dma_time_s += dt
        self.telemetry.dma_bytes_h2d += n_misses * self.slot_bytes

    def prefetch_direct_async(
        self, global_ids: Sequence[int], dst_hbm_slots: Sequence[int]
    ) -> Optional[Tuple[object, int]]:
        """Direct zero-LRU-overhead H2D DMA from `global_ids` into explicit `dst_hbm_slots`.

        Used by interleaved static ping-pong dense-slab schedules (e.g. Gemma-4) where
        pinned layers occupy fixed HBM slots and evenly spaced streaming layers alternate
        between two dedicated scratch buffers.
        """
        n = len(global_ids)
        if n == 0:
            return None
        self.telemetry.total_lookups += n
        self.telemetry.hbm_misses += n
        self.telemetry.evictions += n
        host_slots = self._ensure_in_host_tier(global_ids, record_telemetry=True)
        if self._mgr is not None:
            src_offs, dst_offs, sizes = _coalesce_spans(host_slots, dst_hbm_slots)
            fut = self._mgr.h2d(src_offs, dst_offs, sizes)
            return (fut, n)
        t0 = time.perf_counter()
        host_v = self._host_view()
        idx_t = torch.tensor(list(dst_hbm_slots), dtype=torch.long, device=self.device)
        vals_t = torch.from_numpy(np.ascontiguousarray(host_v[host_slots])).to(self.device)
        self.hbm_pool.index_copy_(0, idx_t, vals_t)
        sync_device(self.device)
        self.telemetry.dma_time_s += time.perf_counter() - t0
        self.telemetry.dma_bytes_h2d += n * self.slot_bytes
        return None


def build_interleaved_slab_schedule(
    num_layers: int,
    ffn_slices: int,
    hbm_slots: int,
    device: torch.device,
    ring_size: int = 3,
) -> Optional[Dict[str, object]]:
    """Build a deterministic minimum-scratch ring-buffered slab-granularity HBM schedule.

    When `hbm_slots >= num_layers * ffn_slices`, 100% of slabs are permanently pinned
    in HBM (zero H2D DMA). Otherwise, selects the minimum ring buffer width `buf_k`
    in `1..ffn_slices` with `ring_size` (`R=3` default, falling back to `R=2`) scratch
    slots (`R * buf_k` total at the end of `hbm_pool`). With `R >= 3`, decode runs
    lock-free without per-layer `sync_device()` stalls because each ring slot is not
    overwritten until `R - 1 >= 2` full DMA await cycles later.
    """
    total_slots = num_layers * ffn_slices
    if hbm_slots >= total_slots:
        warm_ids = list(range(total_slots))
        layer_slots = [list(range(il * ffn_slices, (il + 1) * ffn_slices)) for il in range(num_layers)]
        layer_slots_t = [
            torch.arange(il * ffn_slices, (il + 1) * ffn_slices, dtype=torch.int32, device=device)
            for il in range(num_layers)
        ]
        return {
            "all_pinned": True,
            "buf_k": 0,
            "ring_size": 0,
            "total_stream_slabs": 0,
            "warm_priority_ids": warm_ids,
            "stream_layers": [],
            "stream_pos": {},
            "stream_gids": {},
            "stream_dst_slots": {},
            "pinned_per_layer": [ffn_slices] * num_layers,
            "layer_slots": layer_slots,
            "layer_slots_t": layer_slots_t,
        }

    # Find minimal ring width buf_k in 1..ffn_slices with R=ring_size (fallback R=2):
    #   n_missing = total_slots - (hbm_slots - R * buf_k) <= num_layers * buf_k
    buf_k = 0
    chosen_r = 0
    for r_cand in (ring_size, 2) if ring_size > 2 else (2,):
        for cand in range(1, ffn_slices + 1):
            scratch = r_cand * cand
            if hbm_slots > scratch and (total_slots - (hbm_slots - scratch)) <= num_layers * cand:
                buf_k = cand
                chosen_r = r_cand
                break
        if buf_k > 0:
            break
    if buf_k == 0:
        return None

    scratch = chosen_r * buf_k
    n_pinned = hbm_slots - scratch
    n_missing = total_slots - n_pinned
    bufs = [
        list(range(hbm_slots - scratch + r * buf_k, hbm_slots - scratch + (r + 1) * buf_k))
        for r in range(chosen_r)
    ]

    n_stream_layers = (n_missing + buf_k - 1) // buf_k
    stream_set: set[int] = set()
    for k in range(n_stream_layers):
        idx = int(round((k + 0.5) * num_layers / n_stream_layers))
        idx = max(0, min(num_layers - 1, idx))
        while idx in stream_set:
            idx = (idx + 1) % num_layers
        stream_set.add(idx)
    stream_layers = sorted(stream_set)
    stream_pos = {il: k for k, il in enumerate(stream_layers)}

    base_m = n_missing // n_stream_layers
    extra_m = n_missing % n_stream_layers
    stream_counts: Dict[int, int] = {
        il: base_m + (1 if k < extra_m else 0) for k, il in enumerate(stream_layers)
    }

    warm_ids: List[int] = []
    layer_slots: List[List[int]] = [[] for _ in range(num_layers)]
    layer_slots_t: List[torch.Tensor] = []
    stream_gids: Dict[int, List[int]] = {}
    stream_dst_slots: Dict[int, List[int]] = {}
    pinned_per_layer: List[int] = [ffn_slices] * num_layers

    next_pin_slot = 0
    for il in range(num_layers):
        m = stream_counts.get(il, 0)
        p_cnt = ffn_slices - m
        pinned_per_layer[il] = p_cnt
        s_list: List[int] = []
        for s in range(p_cnt):
            warm_ids.append(il * ffn_slices + s)
            s_list.append(next_pin_slot)
            next_pin_slot += 1
        if m > 0:
            k = stream_pos[il]
            dst = bufs[k % chosen_r][:m]
            s_gids = [il * ffn_slices + s for s in range(p_cnt, ffn_slices)]
            stream_gids[il] = s_gids
            stream_dst_slots[il] = dst
            s_list.extend(dst)
        layer_slots[il] = s_list
        layer_slots_t.append(torch.tensor(s_list, dtype=torch.int32, device=device))

    assert next_pin_slot == n_pinned, f"pinned slot mismatch: {next_pin_slot} != {n_pinned}"

    return {
        "all_pinned": False,
        "buf_k": buf_k,
        "ring_size": chosen_r,
        "total_stream_slabs": n_missing,
        "warm_priority_ids": warm_ids,
        "stream_layers": stream_layers,
        "stream_pos": stream_pos,
        "stream_gids": stream_gids,
        "stream_dst_slots": stream_dst_slots,
        "pinned_per_layer": pinned_per_layer,
        "layer_slots": layer_slots,
        "layer_slots_t": layer_slots_t,
    }


class TpuSyncKVOffloader:
    """Paged KV Cache Host Offloader powered by google/tpu-sync-torch KVCacheManager."""

    def __init__(
        self,
        kv_tensors: List[torch.Tensor],
        host_blocks: int,
        *,
        use_tpu_sync: bool = True,
        enable_shm: bool = False,
    ):
        self.kv_tensors = kv_tensors
        self.host_blocks = host_blocks
        self.device = kv_tensors[0].device
        self.use_tpu_sync = bool(use_tpu_sync and HAS_TPU_SYNC and self.device.type == "tpu")
        self._mgr = None
        self._fallback: Optional[List[np.ndarray]] = None

        if self.use_tpu_sync:
            assert _TorchKVCacheManager is not None
            self._mgr = _TorchKVCacheManager(
                kv_caches=[kv_tensors],
                local_control_port=0,
                host_blocks_to_allocate=host_blocks,
                unsafe_skip_buffer_lock=True,
                parallelism=1,
                enable_shm=enable_shm,
            )
        else:
            self._fallback = [
                np.zeros((host_blocks,) + tuple(t.shape[1:]), dtype=np.float32)
                for t in kv_tensors
            ]

    def offload_d2h(self, device_blocks: Sequence[int], host_blocks: Sequence[int]) -> float:
        t0 = time.perf_counter()
        if self._mgr is not None:
            src_offs, dst_offs, sizes = _coalesce_spans(device_blocks, host_blocks)
            fut = self._mgr.d2h(src_offs, dst_offs, sizes)
            if hasattr(fut, "Await"):
                fut.Await()
        else:
            assert self._fallback is not None
            for i, arr in enumerate(self.kv_tensors):
                host_np = arr.detach().to(torch.float32).cpu().numpy()
                for d_idx, h_idx in zip(device_blocks, host_blocks):
                    self._fallback[i][h_idx] = host_np[d_idx]
        return time.perf_counter() - t0

    def restore_h2d(self, host_blocks: Sequence[int], device_blocks: Sequence[int]) -> float:
        t0 = time.perf_counter()
        if self._mgr is not None:
            src_offs, dst_offs, sizes = _coalesce_spans(host_blocks, device_blocks)
            fut = self._mgr.h2d(src_offs, dst_offs, sizes)
            if hasattr(fut, "Await"):
                fut.Await()
        else:
            assert self._fallback is not None
            for i, arr in enumerate(self.kv_tensors):
                for h_idx, d_idx in zip(host_blocks, device_blocks):
                    arr[d_idx] = torch.from_numpy(self._fallback[i][h_idx]).to(
                        device=self.device, dtype=arr.dtype
                    )
            sync_device(self.device)
        return time.perf_counter() - t0
