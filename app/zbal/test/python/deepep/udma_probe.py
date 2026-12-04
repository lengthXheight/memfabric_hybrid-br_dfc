#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# ZBAL is licensed under Mulan PSL v2.
"""UDMA capability probe for the DFC combine path (host side only, no zbal build needed).

Answers three questions before any kernel work:
  1. can this process create its own HCCL comm (a second one, next to torch's)?
  2. does HcclCommMemReg accept a plain aclrtMalloc'd device window?
  3. do HcclRankGraphGetLinks + HcclChannelAcquire(COMM_ENGINE_AIV) hand out per-peer channels?

Run (single node, 8 ranks):
  torchrun --nproc_per_node 8 udma_probe.py
Every step prints "WPROBE <step>=<ret>" so the RC summary shows them without the full log.
"""

import ctypes
import os
import sys

HCCL_ROOT_INFO_BYTES = 4108
COMM_ENGINE_AIV = 4
COMM_PROTOCOL_UB_MEM = 6
COMM_PROTOCOL_RESERVED = -1
COMM_MEM_TYPE_DEVICE = 0
HCCL_CHANNEL_MAGIC_WORD = 0x0F0F0F0F
HCCL_CHANNEL_VERSION = 1
WINDOW_BYTES = 2 * 1024 * 1024


class CommAbiHeader(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("magicWord", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class CommAddr(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("raws", ctypes.c_uint8 * 36)]


class EndpointLoc(ctypes.Structure):
    _fields_ = [("locType", ctypes.c_int32), ("raws", ctypes.c_uint8 * 60)]


class EndpointDesc(ctypes.Structure):
    _fields_ = [
        ("protocol", ctypes.c_int32),
        ("commAddr", CommAddr),
        ("loc", EndpointLoc),
        ("raws", ctypes.c_uint8 * 52),
    ]


class CommLinkAttr(ctypes.Structure):
    _fields_ = [("linkProtocol", ctypes.c_int32), ("hop", ctypes.c_uint8)]


class CommLinkAttrUnion(ctypes.Union):
    _fields_ = [("raws", ctypes.c_uint8 * 128), ("attr", CommLinkAttr)]


class CommLink(ctypes.Structure):
    _fields_ = [
        ("header", CommAbiHeader),
        ("srcEndpointDesc", EndpointDesc),
        ("dstEndpointDesc", EndpointDesc),
        ("linkAttr", CommLinkAttrUnion),
    ]


class HcclChannelDesc(ctypes.Structure):
    _fields_ = [
        ("header", CommAbiHeader),
        ("remoteRank", ctypes.c_uint32),
        ("channelProtocol", ctypes.c_int32),
        ("localEndpoint", EndpointDesc),
        ("remoteEndpoint", EndpointDesc),
        ("notifyNum", ctypes.c_uint32),
        ("memHandles", ctypes.POINTER(ctypes.c_void_p)),
        ("memHandleNum", ctypes.c_uint32),
        ("raws", ctypes.c_uint8 * 128),
    ]


class CommMem(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("addr", ctypes.c_void_p), ("size", ctypes.c_uint64)]


def say(step, value):
    print(f"WPROBE {step}={value}", flush=True)


def load_hccl():
    for name in ("libhccl.so", "libhccl.so.1"):
        try:
            lib = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            say("dlopen", name)
            return lib
        except OSError as exc:
            say("dlopen_fail", f"{name}:{exc}")
    return None


def bind(lib):
    lib.HcclGetRootInfo.argtypes = [ctypes.c_void_p]
    lib.HcclGetRootInfo.restype = ctypes.c_int32
    lib.HcclCommInitRootInfo.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.HcclCommInitRootInfo.restype = ctypes.c_int32
    lib.HcclCommMemReg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(CommMem),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.HcclCommMemReg.restype = ctypes.c_int32
    lib.HcclRankGraphGetLinks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(CommLink)),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.HcclRankGraphGetLinks.restype = ctypes.c_int32
    lib.HcclChannelAcquire.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(HcclChannelDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.HcclChannelAcquire.restype = ctypes.c_int32
    lib.HcclChannelGetHcclBuffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.HcclChannelGetHcclBuffer.restype = ctypes.c_int32
    lib.HcclChannelGetRemoteMems.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.POINTER(CommMem)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)),
    ]
    lib.HcclChannelGetRemoteMems.restype = ctypes.c_int32


def make_channel_desc(peer, link, handle_ptr):
    desc = HcclChannelDesc()
    ctypes.memset(ctypes.byref(desc), 0xFF, ctypes.sizeof(desc))
    desc.header.version = HCCL_CHANNEL_VERSION
    desc.header.magicWord = HCCL_CHANNEL_MAGIC_WORD
    desc.header.size = ctypes.sizeof(desc)
    desc.header.reserved = 0
    desc.remoteRank = peer
    desc.channelProtocol = COMM_PROTOCOL_UB_MEM
    desc.localEndpoint = link.srcEndpointDesc
    desc.remoteEndpoint = link.dstEndpointDesc
    desc.notifyNum = 1
    desc.memHandles = handle_ptr
    desc.memHandleNum = 1
    return desc


def main():
    import torch  # noqa: F401  (loads torch_npu below)
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    say("sizeof_channel_desc", ctypes.sizeof(HcclChannelDesc))
    say("sizeof_comm_link", ctypes.sizeof(CommLink))

    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local)
    say("dist", f"rank={rank} world={world} local={local}")

    lib = load_hccl()
    if lib is None:
        return 1
    bind(lib)

    # 1) root info on rank 0, broadcast through torch's already-initialised comm.
    root_dev = torch.zeros(HCCL_ROOT_INFO_BYTES, dtype=torch.uint8, device="npu")
    if rank == 0:
        root = ctypes.create_string_buffer(HCCL_ROOT_INFO_BYTES)
        ret = lib.HcclGetRootInfo(root)
        say("get_root_info", ret)
        if ret != 0:
            return 1
        root_dev.copy_(torch.frombuffer(bytearray(root.raw), dtype=torch.uint8).npu())
    dist.broadcast(root_dev, src=0)
    root_bytes = bytes(root_dev.cpu().numpy().tobytes())
    root = ctypes.create_string_buffer(root_bytes, HCCL_ROOT_INFO_BYTES)

    # 2) our own comm next to torch's.
    comm = ctypes.c_void_p()
    ret = lib.HcclCommInitRootInfo(world, root, rank, ctypes.byref(comm))
    say("comm_init", f"{ret} comm={comm.value}")
    if ret != 0 or not comm.value:
        return 1

    # 3) register a plain device window as a comm memory window.
    buf = torch.empty(WINDOW_BYTES, dtype=torch.uint8, device="npu")
    mem = CommMem(COMM_MEM_TYPE_DEVICE, ctypes.c_void_p(buf.data_ptr()), WINDOW_BYTES)
    handle = ctypes.c_void_p()
    ret = lib.HcclCommMemReg(comm, b"dfc_udma_probe", ctypes.byref(mem), ctypes.byref(handle))
    say("mem_reg", f"{ret} addr=0x{buf.data_ptr():x} handle={handle.value}")
    if ret != 0 or not handle.value:
        return 1

    # 4) per-peer link lookup + AIV channel.
    handle_arr = (ctypes.c_void_p * 1)(handle)
    got = 0
    for peer in range(world):
        if peer == rank:
            continue
        links = ctypes.POINTER(CommLink)()
        link_num = ctypes.c_uint32(0)
        layer_used = -1
        for layer in range(4):
            link_num = ctypes.c_uint32(0)
            links = ctypes.POINTER(CommLink)()
            ret = lib.HcclRankGraphGetLinks(comm, layer, rank, peer, ctypes.byref(links), ctypes.byref(link_num))
            if ret == 0 and link_num.value > 0:
                layer_used = layer
                break
        if layer_used < 0:
            say("links_fail", f"peer={peer} ret={ret} num={link_num.value}")
            continue
        pick = None
        for i in range(link_num.value):
            if links[i].linkAttr.attr.linkProtocol == COMM_PROTOCOL_UB_MEM:
                pick = links[i]
                break
        if pick is None:
            say("links_no_ubmem", f"peer={peer} num={link_num.value} first={links[0].linkAttr.attr.linkProtocol}")
            continue
        desc = make_channel_desc(peer, pick, handle_arr)
        channel = ctypes.c_uint64(0)
        ret = lib.HcclChannelAcquire(comm, COMM_ENGINE_AIV, ctypes.byref(desc), 1, ctypes.byref(channel))
        remote = ctypes.c_void_p()
        size = ctypes.c_uint64(0)
        gret = -1
        mem_num = ctypes.c_uint32(0)
        mems = ctypes.POINTER(CommMem)()
        tags = ctypes.POINTER(ctypes.c_char_p)()
        uret = -1
        peer_win = 0
        peer_win_sz = 0
        if ret == 0 and channel.value:
            gret = lib.HcclChannelGetHcclBuffer(comm, channel.value, ctypes.byref(remote), ctypes.byref(size))
            uret = lib.HcclChannelGetRemoteMems(
                comm, channel.value, ctypes.byref(mem_num), ctypes.byref(mems), ctypes.byref(tags)
            )
            if uret == 0:
                for i in range(mem_num.value):
                    tag = tags[i].decode(errors="replace") if tags[i] else ""
                    if tag == "dfc_udma_probe":
                        peer_win = mems[i].addr or 0
                        peer_win_sz = mems[i].size
            got += 1
        say(
            "channel",
            f"peer={peer} layer={layer_used} acq={ret} ch={channel.value} "
            f"buf_ret={gret} remote=0x{(remote.value or 0):x} size={size.value} "
            f"rmem={uret} memNum={mem_num.value} win=0x{peer_win:x} winSz={peer_win_sz}",
        )
    say("channels_ok", f"{got}/{world - 1}")
    dist.barrier()
    say("done", got == world - 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
