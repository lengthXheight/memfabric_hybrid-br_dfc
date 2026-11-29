import logging
from typing import Tuple

import torch


def _align8(value: int) -> int:
    return (value + 7) // 8 * 8


def _w2_pool_slab_bytes(weight2: torch.Tensor, scale2: torch.Tensor, nle: int, ffn_dim: int, hidden: int,
                        rank: int) -> Tuple[int, int]:
    """Validate the GMM2 slab layout against the kernel strides.

    w2 contracts over ffn/2 and produces hidden, so its slab is
    (ffn/2)*hidden bytes in both the int8 zN and the MX fp8 ND layouts.
    scale2 is one u64 per hidden column (int8) or 8-byte-packed e8m0 rows
    (MX), matching W2SlabBytes / S2SlabBytes on the device.
    """
    per_w2 = weight2[0].numel() * weight2.element_size()
    expect_w2 = (ffn_dim // 2) * hidden
    if per_w2 != expect_w2:
        raise RuntimeError(
            f"prepare_host_w2: w2 slab {per_w2}B/expert != kernel stride {expect_w2}B "
            f"(rankId={rank}, ffn={ffn_dim // 2}, hidden={hidden})"
        )
    total_s2 = scale2.numel() * scale2.element_size()
    if total_s2 % nle != 0:
        raise RuntimeError(
            f"prepare_host_w2: scale2 bytes ({total_s2}) not divisible by numLocalExperts ({nle}), rankId={rank}"
        )
    per_s2 = total_s2 // nle
    fp8 = weight2.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    expect_s2 = hidden * _align8((ffn_dim // 2 + 31) // 32) if fp8 else hidden * 8
    if per_s2 != expect_s2:
        raise RuntimeError(
            f"prepare_host_w2: scale2 slab {per_s2}B/expert != kernel stride {expect_s2}B "
            f"(rankId={rank}, ffn={ffn_dim // 2}, hidden={hidden}, fp8={fp8})"
        )
    return per_w2, per_s2


class HostW2Pool:
    """Own one collective acc_offload pool and its Buffer registration."""

    def __init__(self, rank: int, group_size: int, device: torch.device):
        self.rank = rank
        self.group_size = group_size
        self.device = device
        self.ratio = None
        self._module = None
        self._ptr = 0
        self._initialized = False
        self._pending_upload = None
        self._busy = False

    def prepare(self, runtime, weight2: torch.Tensor, packed_s2: torch.Tensor) -> None:
        self._busy = True
        try:
            self._upload(runtime, weight2, packed_s2)
        except BaseException:
            try:
                self._release()
            except Exception:
                logging.exception("Failed to clean up DFC W2 pool after prepare, rankId=%s", self.rank)
            raise
        finally:
            self._busy = False

    def _upload(self, runtime, weight2: torch.Tensor, packed_s2: torch.Tensor) -> None:
        nle = weight2.shape[0]
        fp8 = weight2.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        hidden = weight2.shape[1] if fp8 else weight2.shape[2]
        ffn_dim = (weight2.shape[2] if fp8 else weight2.shape[1]) * 2
        per_w2, per_s2 = _w2_pool_slab_bytes(weight2, packed_s2, nle, ffn_dim, hidden, self.rank)
        self._allocate(nle * (per_w2 + per_s2))
        s2_gva = self._ptr + nle * per_w2
        self._copy_pair(weight2, packed_s2, s2_gva, nle * per_w2, nle * per_s2)
        self.weight_dtype = weight2.dtype
        self.scale_dtype = packed_s2.dtype
        self.ratio = runtime._register_dfc_w2_pool(self._ptr, s2_gva)

    def _allocate(self, region_bytes: int) -> None:
        try:
            from memfabric_hybrid.mf_acc_offload import offload
        except ImportError as exc:
            raise RuntimeError("prepare_host_w2 requires the memfabric_hybrid wheel (mf_acc_offload)") from exc

        reserve = (region_bytes + (1 << 30) - 1) >> 30 << 30
        cfg = offload.OffloadConfig()
        cfg.scene = offload.Scene.SHARED
        cfg.world_size = self.group_size
        cfg.rank_id = self.rank
        cfg.device_id = self.rank  # single machine, contiguous device IDs
        cfg.local_world_size = 0
        cfg.alloc_size = reserve
        cfg.reserve_size = reserve
        ret = offload.initialize(cfg)
        if ret != 0:
            raise RuntimeError(
                f"prepare_host_w2: initialize failed, rankId={self.rank}, worldSize={self.group_size}, "
                f"allocSize={reserve}, ret={ret}"
            )
        self._module = offload
        self._initialized = True
        self._ptr = offload.malloc(region_bytes)
        if not self._ptr:
            raise RuntimeError(f"prepare_host_w2: malloc failed, rankId={self.rank}, bytes={region_bytes}")

    def _copy_pair(self, weight2, scale2, s2_gva, w2_bytes, s2_bytes) -> None:
        src = torch.tensor([weight2.data_ptr(), scale2.data_ptr()], dtype=torch.int64, device=self.device)
        dst = torch.tensor([self._ptr, s2_gva], dtype=torch.int64, device=self.device)
        lengths = torch.tensor([w2_bytes, s2_bytes], dtype=torch.int32, device=self.device)
        count = torch.tensor([2], dtype=torch.int32, device=self.device)
        self._pending_upload = (weight2, scale2, src, dst, lengths, count)
        ret = self._module.sparse_copy(src, dst, lengths, count, self.device)
        self._wait_for_upload()
        if ret != 0:
            raise RuntimeError(f"prepare_host_w2: sparse_copy failed, rankId={self.rank}, ret={ret}")

    def inputs(self, weight2, scale2, device):
        if self._busy or self.ratio is None:
            raise RuntimeError(f"DFC W2 pool is not ready, rankId={self.rank}")
        if device != self.device:
            raise RuntimeError(f"DFC W2 pool is on {self.device}, got {device}, rankId={self.rank}")
        if self.ratio == 100:
            return (
                torch.empty(1, dtype=self.weight_dtype, device=device),
                torch.empty(1, dtype=self.scale_dtype, device=device),
            )
        if weight2 is None or scale2 is None:
            raise RuntimeError(
                f"DFC W2 ratio={self.ratio} requires resident weight2/scale2, rankId={self.rank}"
            )
        return weight2, scale2

    def close(self, runtime) -> None:
        if self._busy:
            raise RuntimeError(f"DFC W2 pool setup or teardown in progress, rankId={self.rank}")
        self._busy = True
        try:
            if self.ratio is not None:
                torch.npu.synchronize(self.device)
                runtime._clear_dfc_w2_pool()
                self.ratio = None
            self._release()
        finally:
            self._busy = False

    def _wait_for_upload(self) -> None:
        if self._pending_upload is not None:
            torch.npu.synchronize(self.device)
            self._pending_upload = None

    def _release(self) -> None:
        self._wait_for_upload()
        if self._ptr:
            self._module.free(self._ptr, 0)
            self._ptr = 0
        if self._initialized:
            self._module.uninitialize()
            self._initialized = False

    @property
    def needs_cleanup(self) -> bool:
        return self._initialized
