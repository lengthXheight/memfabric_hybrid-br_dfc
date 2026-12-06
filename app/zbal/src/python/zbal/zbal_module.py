import ctypes
import logging
from pathlib import Path
import os
from typing import Optional
import torch
import torch_npu
import torch.distributed as dist
from torch.distributed import ReduceOp
from zbal.zbal import ZBALBootstrapType, ZBALBootstrapOption
from zbal.zbal import zbal_version, zbal_bootstrap, zbal_unbootstrap, zbal_comm_destroy_all
from zbal.zbal import zbal_set_static_pool_mode
from zbal.zbal.allocator import get_heap_stats, get_heap_peak
from zbal.zbal.allocator import static_pool_tensor as _static_pool_tensor
from zbal.zbal.allocator import static_pool_contains
from zbal import backend_lib_path

# path of the loaded chip-variant backend .so, used by the pluggable allocator and ctypes symbol lookup
ZBAL_LIB = Path(backend_lib_path)
ZBAL_ENABLE_GRAPH = int(os.environ.get("ZBAL_ENABLE_GRAPH", 0)) == 1

__version__ = zbal_version()

# Allocator mode of this process: None = uninitialized, "takeover" = zbal_init,
# "pool" = zbal_init_static_pool. One process picks exactly one.
_init_mode = None

# Cached (pluggable allocator, MemPool) pair for pool mode, built on first use.
_pool_allocator = None
_static_pool = None

# Name create_world_comm() gives the comm it creates; the deepep adaptor reuses comms by name.
WORLD_COMM_NAME = "zbal_world"

_POOL_ALIGN_BYTES = 2 * 1024 * 1024


def _align_up_pool(bytes_: int) -> int:
    return (bytes_ + _POOL_ALIGN_BYTES - 1) // _POOL_ALIGN_BYTES * _POOL_ALIGN_BYTES


def _reject_mix_alloc_conf():
    # Mix-alloc may hand out dma-heap pointers, while every pool tensor must land in the
    # symmetric window (peers address it by published GVA), so pool mode rejects the mix.
    conf = os.environ.get("ZBAL_NPU_ALLOC_CONF", "")
    if "use_vmm_for_static_memory:True" in conf.replace(" ", ""):
        raise RuntimeError("zbal pool mode is incompatible with ZBAL_NPU_ALLOC_CONF=use_vmm_for_static_memory:True")


def _zbal_init_common(
    world_size: int,
    device_id: int,
    rank_id: int,
    device_mem_size: int,
    take_over_allocator: bool,
    bootstrap_type: ZBALBootstrapType,
    start_config_server: bool,
    data_op_type: int,
    comm_meta_space_size: int,
    comm_group_cap: int,
    flags: int,
    ip_port: str,
    sync_group: Optional[dist.ProcessGroup] = None,
) -> bool:
    '''
    Shared bootstrap for allocator take-over and static-pool mode.
    '''

    if device_id == 0:
        print(f"ZBAL version = {__version__}")

    # get env of MemFabric home
    mem_fabric_lib_path = os.environ.get("MEMFABRIC_HYBRID_LIBRARY_PATH")
    if mem_fabric_lib_path is None:
        # try to import memfabric from python package
        import memfabric_hybrid as mf

        mem_fabric_lib_path = mf.get_lib_path()
        if mem_fabric_lib_path is not None:
            os.environ["MEMFABRIC_HYBRID_LIBRARY_PATH"] = mem_fabric_lib_path
            print(f"Set env MEMFABRIC_HYBRID_LIBRARY_PATH = {mem_fabric_lib_path} on rank {rank_id}")
        else:
            print(f"Can't find MEMFABRIC_HYBRID_LIBRARY_PATH env")

    # take over the torch allocator before set_device (takeover mode only; pool mode keeps the native one)
    if take_over_allocator and torch.npu.memory.get_allocator_backend() == 'native':
        switch_to_allocator()
    torch.npu.set_device(device_id)
    # set ip_port by torch_run parameters master_addr and master_port
    if ip_port == "":
        bootstrap_svr_ip = "127.0.0.1"
        bootstrap_svr_port = "6789"
        if os.environ.get("MASTER_ADDR") is not None:
            bootstrap_svr_ip = os.environ.get("MASTER_ADDR")
        master_port_str = os.environ.get("MASTER_PORT")
        if master_port_str is not None:
            try:
                master_port = int(master_port_str)
                bootstrap_svr_port = str(master_port - 20)
            except ValueError:
                print(f"Get bootstrap_svr_port {master_port_str} failed, set default value 6789")
                bootstrap_svr_port = "6789"
        ip_port = "tcp://" + bootstrap_svr_ip + ":" + bootstrap_svr_port
        print(f"Set bootstrap ip:port to {ip_port} based on the setting of MASTER_ADDR and MASTER_PORT")

    # bootstrap
    opt = ZBALBootstrapOption()
    opt.flags = flags
    opt.btType = bootstrap_type
    opt.ipPort = ip_port
    opt.worldSize = world_size
    opt.rankId = rank_id
    opt.deviceId = device_id
    opt.startConfigServer = start_config_server
    opt.deviceMemorySize = device_mem_size
    opt.dataOperationType = data_op_type
    opt.commMetaSpaceSize = comm_meta_space_size
    opt.commGroupCap = comm_group_cap
    ret = zbal_bootstrap(opt)
    if sync_group is None:
        # The default ZBAL process group initializes its world metadata at the barrier.
        sync_group = dist.group.WORLD
    if sync_group is not None:
        dist.barrier(group=sync_group)

    return ret == 0


def _assert_init_mode(expected: str, entering: str):
    global _init_mode
    if _init_mode is not None and _init_mode != expected:
        raise RuntimeError(
            f"zbal already initialized in '{_init_mode}' mode; a process supports exactly one "
            f"allocator mode (zbal_init vs zbal_init_static_pool are mutually exclusive)"
        )
    _init_mode = entering


def zbal_init(
    world_size: int,
    device_id: int,
    rank_id: int,
    device_mem_size: int,
    bootstrap_type: ZBALBootstrapType = ZBALBootstrapType.BOOT_BY_MEMFABRIC,
    start_config_server: bool = False,
    data_op_type: int = 0,
    comm_meta_space_size: int = 1024,
    comm_group_cap: int = 64,
    flags: int = 0,
    ip_port: str = "",
):
    '''
    Initialize zbal library (torch allocator take-over mode; unchanged behavior)

    :param world_size: size of ranks to init zbal
    :param device_id: current device id
    :param rank_id: current rank id
    :param device_mem_size: used device mem per device
    :param bootstrap_type: under memory bootstrap type, memfabric support only
    :param start_config_server: whether to start config server
    :param data_op_type: data operator type
    :param comm_meta_space_size: collective communication meta space size, unit is KB
    :param comm_group_cap: number of collective communication
    :param flags: reserve flags
    :param ip_port: bootstrap used ip port
    :return: 0 if success else error code
    '''
    _assert_init_mode("takeover", "takeover")
    return _zbal_init_common(
        world_size,
        device_id,
        rank_id,
        device_mem_size,
        take_over_allocator=True,
        bootstrap_type=bootstrap_type,
        start_config_server=start_config_server,
        data_op_type=data_op_type,
        comm_meta_space_size=comm_meta_space_size,
        comm_group_cap=comm_group_cap,
        flags=flags,
        ip_port=ip_port,
    )


def zbal_init_static_pool(
    world_size: int,
    device_id: int,
    rank_id: int,
    pool_bytes: int,
    bootstrap_type: ZBALBootstrapType = ZBALBootstrapType.BOOT_BY_MEMFABRIC,
    start_config_server: bool = False,
    data_op_type: int = 0,
    comm_meta_space_size: int = 1024,
    comm_group_cap: int = 64,
    flags: int = 0,
    ip_port: str = "",
    *,
    sync_group: Optional[dist.ProcessGroup] = None,
) -> bool:
    '''
    Initialize zbal in pool-only mode: create the symmetric HBM pool WITHOUT
    replacing the torch NPU allocator. The pool is meant for the dispatch_ffn_combine
    workspace and (when balance is on) the MoE weights; everything else keeps using
    the native allocator. Allocate inside the pool via zbal.get_static_pool()
    scopes or Buffer.malloc_dfc_workspace().

    The window is committed eagerly at bootstrap, so pool_bytes must be an upper
    bound (weights + workspace + slack); it cannot grow later. Allocations are handed
    out by the symmetric heap directly (no block cache, no size-class padding), which
    is sound here because every pool tensor is allocated once and freed at load end or
    teardown.

    :param world_size: size of ranks to init zbal
    :param device_id: current device id
    :param rank_id: current rank id
    :param pool_bytes: usable symmetric pool bytes (rounded up to 2 MiB); the
        bootstrap deviceMemorySize adds comm meta on top, i.e.
        comm_meta_space_size * 1024 * comm_group_cap + align2MiB(pool_bytes)
    :param bootstrap_type: under memory bootstrap type, memfabric support only
    :param start_config_server: whether to start config server
    :param data_op_type: data operator type
    :param comm_meta_space_size: collective communication meta space size, unit is KB
    :param comm_group_cap: number of collective communication
    :param flags: reserve flag
    :param ip_port: bootstrap used ip port
    :param sync_group: torch group for post-bootstrap synchronization, defaults to WORLD
    :return: True if success
    '''
    _reject_mix_alloc_conf()
    if pool_bytes <= 0:
        raise ValueError(f"zbal_init_static_pool: pool_bytes must be positive, got {pool_bytes}")
    _assert_init_mode("pool", "pool")
    device_mem_size = comm_meta_space_size * 1024 * comm_group_cap + _align_up_pool(pool_bytes)
    ok = _zbal_init_common(
        world_size,
        device_id,
        rank_id,
        device_mem_size,
        take_over_allocator=False,
        bootstrap_type=bootstrap_type,
        start_config_server=start_config_server,
        data_op_type=data_op_type,
        comm_meta_space_size=comm_meta_space_size,
        comm_group_cap=comm_group_cap,
        flags=flags,
        ip_port=ip_port,
        sync_group=sync_group,
    )
    if not ok:
        # Let a later retry re-enter; bootstrap failed without side effects on torch.
        global _init_mode
        _init_mode = None
        return ok
    # Pool tensors are allocated once and freed at load end or teardown, so the pool allocator skips the
    # block cache: one aligned slice per request, no size-class padding, release merges back at once.
    zbal_set_static_pool_mode(True)
    # The world comm is not created here: a torch zbal process group creates it on its own
    # (world group), and zbal_comm_create refuses a second one. create_world_comm() covers
    # the callers that never build a process group.
    return ok


def create_world_comm(world_size: int, rank_id: int) -> None:
    """Create the global world comm that the deepep adaptor reuses by name.

    Idempotent: returns immediately when this process already owns a world comm.
    """
    import zbal as _zbal

    backend = getattr(_zbal, "backend", None)
    if backend is None or not hasattr(backend, "zbal_create_world_comm"):
        logging.warning("zbal_create_world_comm unavailable; skip world comm creation")
        return
    if backend.zbal_comm_get_global():
        return
    ret, comm = backend.zbal_create_world_comm(WORLD_COMM_NAME, int(world_size), int(rank_id))
    if ret != 0 or not comm:
        raise RuntimeError(f"zbal world comm create failed: ret={ret}, rank={rank_id}, size={world_size}")


def zbal_uninit(flags: int = 0):
    '''
    Un-initialize zbal library
    :return:
    '''

    # un-init comm
    zbal_comm_destroy_all(flags)

    # allocator un-init: not implemented (zbal_sma_uninit is a no-op TODO)

    # un-init bootstrap
    zbal_unbootstrap(flags)

    return True


def switch_to_allocator():
    if _init_mode == "pool":
        raise RuntimeError(
            "switch_to_allocator() refused: zbal runs in pool-only mode and must not replace the "
            "torch allocator (allocations inside the pool go through get_static_pool() scopes)"
        )
    new_alloc = torch_npu.npu.memory.NPUPluggableAllocator(ZBAL_LIB, "zbal_pluggable_malloc", "zbal_pluggable_free")
    # Swap the current allocator
    torch_npu.npu.memory.change_current_allocator(new_alloc)
    zbal_allocator = ctypes.CDLL(ZBAL_LIB)

    # load the CANN runtime before the pluggable allocator is used
    zbal_allocator.zbal_load_library()

    init_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_init"), ctypes.c_void_p).value
    empty_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_empty_cache"), ctypes.c_void_p).value
    record_stream_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_record_stream"), ctypes.c_void_p).value
    erase_stream_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_erase_stream"), ctypes.c_void_p).value
    get_device_stats_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_get_device_stats"), ctypes.c_void_p).value

    new_alloc.allocator().set_init_fn(init_fn)
    new_alloc.allocator().set_reset_fn(empty_fn)
    new_alloc.allocator().set_record_stream_fn(record_stream_fn)
    new_alloc.allocator().set_erase_stream_fn(erase_stream_fn)
    new_alloc.allocator().set_get_device_stats_fn(get_device_stats_fn)

    if ZBAL_ENABLE_GRAPH:
        begin_allocate_to_pool_fn = ctypes.cast(
            getattr(zbal_allocator, "zbal_pluggable_begin_allocate_to_pool"), ctypes.c_void_p
        ).value
        end_allocate_to_pool_fn = ctypes.cast(
            getattr(zbal_allocator, "zbal_pluggable_end_allocate_to_pool"), ctypes.c_void_p
        ).value
        release_pool_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_release_pool"), ctypes.c_void_p).value

        new_alloc.allocator().set_begin_allocate_to_pool(begin_allocate_to_pool_fn)
        new_alloc.allocator().set_end_allocate_to_pool_fn(end_allocate_to_pool_fn)
        new_alloc.allocator().set_release_pool(release_pool_fn)


def zbal_get_symm_base_addr():
    print("zbal_get_symm_base_addr is deprecated, using zbal_init instead")
    zbal_allocator = ctypes.CDLL(ZBAL_LIB)
    zbal_allocator.zbal_get_symm_base_addr.restype = ctypes.c_void_p
    return zbal_allocator.zbal_get_symm_base_addr()


def mem_get_info():
    # backs torch.npu.mem_get_info while sma owns the device memory
    return get_heap_stats()[1] - get_heap_stats()[0], get_heap_stats()[1]


def get_static_pool():
    '''
    torch.npu.MemPool backed by the zbal symmetric pool (pool-only mode only).

    Use as `with torch.npu.use_mem_pool(zbal.get_static_pool()):` so scoped
    torch allocations (torch.empty / .contiguous() / npu_format_cast) land inside
    the symmetric window; allocations outside the scope keep the native allocator.
    Slices are handed out at 512 B granularity with no block cache or size-class
    padding (pool_bytes itself is rounded up to 2 MiB at init).
    The pool object is process-wide and cached; the context manager is not
    reentrant, so take a fresh use_mem_pool(...) per `with`.
    NOTE: with PYTORCH_NPU_ALLOC_CONF=expandable_segments set, the native allocator
    silently ignores this scope, so prefer static_pool_tensor() for tensors that
    must be pool-resident.
    '''
    global _pool_allocator, _static_pool
    if _init_mode != "pool":
        raise RuntimeError(
            f"get_static_pool() requires pool-only mode (zbal_init_static_pool); current mode: {_init_mode!r}"
        )
    if _static_pool is None:
        _pool_allocator = torch_npu.npu.memory.NPUPluggableAllocator(
            ZBAL_LIB, "zbal_pluggable_malloc", "zbal_pluggable_free"
        )
        zbal_allocator = ctypes.CDLL(ZBAL_LIB)
        init_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_init"), ctypes.c_void_p).value
        empty_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_empty_cache"), ctypes.c_void_p).value
        record_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_record_stream"), ctypes.c_void_p).value
        erase_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_erase_stream"), ctypes.c_void_p).value
        stats_fn = ctypes.cast(getattr(zbal_allocator, "zbal_pluggable_get_device_stats"), ctypes.c_void_p).value
        inner = _pool_allocator.allocator()
        inner.set_init_fn(init_fn)
        inner.set_reset_fn(empty_fn)
        inner.set_record_stream_fn(record_fn)
        inner.set_erase_stream_fn(erase_fn)
        inner.set_get_device_stats_fn(stats_fn)
        # MemPool only accepts the inner _npu_NPUAllocator, not the Python wrapper.
        _static_pool = torch.npu.MemPool(inner)
    return _static_pool


def static_pool_stats() -> tuple:
    '''
    Symmetric pool occupancy: (used_bytes, total_bytes). Pool allocations are
    invisible to torch.npu.memory_allocated/mem_get_info, so size the KV cache
    from these numbers in pool-only mode.
    '''
    return get_heap_stats(-1)


def static_pool_peak() -> int:
    '''
    Peak symmetric-pool occupancy since init, in bytes.

    Pool allocations bypass torch's accounting, so a load-time budget check compares
    this against the reservation (``static_pool_stats()[1]``) instead of any device stat.
    '''
    return get_heap_peak(-1)


def static_pool_tensor(shape, dtype, device=None, zero=False):
    '''
    Tensor backed by one static-pool slice (pool-only mode only).

    Pool tensors are addressed by peers through the symmetric window's GVA, so they have to be
    handed out by the pool allocator itself. torch's MemPool scope (``use_mem_pool``) is not used
    here: it stops routing - silently - once ``PYTORCH_NPU_ALLOC_CONF=expandable_segments`` is
    set, and a tensor that misses the pool is invisible to peer prefetch.

    :param shape: tensor shape, one int or a tuple of ints
    :param dtype: torch dtype of the tensor
    :param device: device index, default = current NPU device
    :param zero: zero-fill the slice in place after mapping it
    '''
    if _init_mode != "pool":
        raise RuntimeError(
            f"static_pool_tensor() requires pool-only mode (zbal_init_static_pool); current mode: {_init_mode!r}"
        )
    sizes = (int(shape),) if isinstance(shape, int) else tuple(int(dim) for dim in shape)
    if not sizes or any(dim <= 0 for dim in sizes):
        raise ValueError(f"static_pool_tensor: invalid shape {sizes}")
    numel = 1
    for dim in sizes:
        numel *= dim
    nbytes = numel * int(dtype.itemsize)
    if device is None:
        dev = int(torch.npu.current_device())
    elif isinstance(device, torch.device):
        if device.index is None:
            raise ValueError(f"static_pool_tensor: device {device} has no index")
        dev = int(device.index)
    else:
        dev = int(device)
    tensor = _static_pool_tensor(sizes, dtype, nbytes, dev)
    # Self-check: a pool tensor is only useful when peers can address it by GVA.
    if not static_pool_contains(tensor.data_ptr()):
        raise RuntimeError(f"static_pool_tensor: {tensor.data_ptr():#x} is outside the symmetric window")
    if zero:
        tensor.zero_()
    return tensor


def static_pool_alloc(num_bytes: int):
    '''
    One-off buffer (uint8, `num_bytes` bytes) allocated from the static pool.

    This is a plain pooled allocation, not the dispatch_ffn_combine workspace: that one is
    resident per Buffer and requested via Buffer.malloc_dfc_workspace().
    '''
    if num_bytes <= 0:
        raise ValueError(f"static_pool_alloc: num_bytes must be positive, got {num_bytes}")
    return static_pool_tensor((num_bytes,), torch.uint8)
