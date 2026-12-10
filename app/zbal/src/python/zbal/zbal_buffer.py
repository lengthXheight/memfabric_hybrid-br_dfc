import os
from typing import Callable, List, Optional, Tuple, Union
import torch
import torch_npu
import torch.distributed as dist

from zbal.zbal import deepep_adaptor
from zbal.zbal.deepep_adaptor import Config, EventHandle
from .zbal_dfc_w2_pool import HostW2Pool
from .zbal_utils import EventOverlap, _pack_scale


def _world_comm_name(world_size: int, world_rank: int) -> str:
    """World comm name: created with the torch zbal group, rebuilt if missing; deepep looks it up by name."""
    import zbal as _zbal

    comm = _zbal.backend.zbal_comm_get_global()
    if not comm:
        _zbal.create_world_comm(world_size, world_rank)
        comm = _zbal.backend.zbal_comm_get_global()
    if not comm:
        return ""
    return _zbal.backend.zbal_comm_get_property(comm).name


class Buffer:
    """
    The core expert-parallel (EP) communication buffers for Mixture of Experts (MoE) model, which supports:
        - high-throughput intranode all-to-all (dispatch and combine, using HCCS)

    Attributes:
        num_sms: the SMs used in high-throughput kernels.(not used)
        rank: the local rank number.
        group_size: the number of ranks in the group.
        group: the communication group.
        num_nvl_bytes: the buffer size for intranode HCCS communication.
        num_rdma_bytes: the buffer size for internode (also for intranode with low-latency mode) RDMA communication.
        runtime: the C++ runtime.
    """

    num_sms: int = 20

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_nvl_bytes: int = 0,
        num_rdma_bytes: int = 0,
        low_latency_mode: bool = False,
        num_qps_per_rank: int = 12,
        allow_nvlink_for_low_latency_mode: bool = True,
        allow_mnnvl: bool = False,
        *,
        world_group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        """
        Initialize the communication buffer.

        Arguments:
            group: the communication group.
            num_nvl_bytes: the buffer size for intranode HCCS communication. Use this name
                to ensure compatibility with DeepEP.
            num_rdma_bytes: the buffer size for internode
            (also for intranode with low-latency mode) RDMA communication.
            low_latency_mode: whether to enable low-latency mode.
            num_qps_per_rank: the number of QPs for RDMA, the low-latency mode requires that this number equals
                to the number of local experts.
            allow_nvlink_for_low_latency_mode:
            This parameter is deprecated and retained to ensure compatibility with DeepEP.
            allow_mnnvl: This parameter is deprecated and retained to ensure compatibility with DeepEP.
            world_group: Torch group covering the ZBAL bootstrap ranks, defaults to WORLD.
        """

        all_ranks = dist.get_process_group_ranks(group)
        use_local_synchronization = world_group is not None
        if world_group is None:
            world_group = dist.group.WORLD
        world_ranks = dist.get_process_group_ranks(world_group)
        if not set(all_ranks).issubset(world_ranks):
            raise ValueError(f"ZBAL group ranks {all_ranks} must belong to bootstrap ranks {world_ranks}")

        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.low_latency_mode = low_latency_mode
        if all_ranks == world_ranks:
            self.rank = dist.get_rank(world_group)
            self.group_size = len(world_ranks)
            moe_all_to_all_group_name = _world_comm_name(self.group_size, self.rank)
        else:
            # Isolate DeepEP metadata and let each stage create its own EP groups.
            cloned_group = dist.new_group(
                all_ranks, backend="zbal", use_local_synchronization=use_local_synchronization
            )
            self.rank = cloned_group.rank()
            self.group_size = cloned_group.size()
            backend = cloned_group._get_backend(torch.device("npu", torch.npu.current_device()))
            moe_all_to_all_group_name = backend.get_zbal_comm_name()
            ret = backend.init_zbal_comm_meta()
            if ret != 0:
                raise RuntimeError(
                    f"ZBAL subgroup {moe_all_to_all_group_name} init failed, ret={ret}, "
                    f"rank={self.rank}, size={self.group_size}"
                )
        self._host_w2 = None
        self.runtime = deepep_adaptor.Buffer(
            self.rank,
            self.group_size,
            num_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode,
            moe_all_to_all_group_name,
        )

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        """
        Get a recommended dispatch config.
        Argument:
            num_ranks: the number of ranks.
        Returns:
            config: the recommended config.
        """

        config_map = {
            2: Config(Buffer.num_sms, 24, 256, 6, 128),
            4: Config(Buffer.num_sms, 6, 256, 6, 128),
            8: Config(Buffer.num_sms, 6, 256, 6, 128),
            16: Config(Buffer.num_sms, 36, 288, 20, 128),
            24: Config(Buffer.num_sms, 8, 288, 32, 128),
            32: Config(Buffer.num_sms, 32, 288, 32, 128),
            64: Config(Buffer.num_sms, 20, 288, 28, 128),
            128: Config(Buffer.num_sms, 20, 560, 32, 128),
            144: Config(Buffer.num_sms, 32, 720, 12, 128),
            160: Config(Buffer.num_sms, 28, 720, 12, 128),
        }
        return config_map[num_ranks]

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        """
        Get a recommended combine config.
        Argument:
            num_ranks: the number of ranks.
        Returns:
            config: the recommended config.
        """

        config_map = {
            2: Config(Buffer.num_sms, 10, 256, 6, 128),
            4: Config(Buffer.num_sms, 9, 256, 6, 128),
            8: Config(Buffer.num_sms, 4, 256, 6, 128),
            16: Config(Buffer.num_sms, 4, 288, 12, 128),
            24: Config(Buffer.num_sms, 1, 288, 8, 128),
            32: Config(Buffer.num_sms, 1, 288, 8, 128),
            64: Config(Buffer.num_sms, 1, 288, 20, 128),
            128: Config(Buffer.num_sms, 1, 560, 12, 128),
            144: Config(Buffer.num_sms, 2, 720, 8, 128),
            160: Config(Buffer.num_sms, 2, 720, 8, 128),
        }

        return config_map[num_ranks]

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """
        Set the number of SMs to use in high-throughput kernels.
        Arguments:
            new_num_sms: the new number to be set.
        """
        if not new_num_sms % 2 == 0:
            raise ValueError("The SM count must be even")
        Buffer.num_sms = new_num_sms

    @staticmethod
    def capture() -> EventOverlap:
        """
        Capture a NPU event on the current stream, i.e. `torch_npu.npu.current_stream()`.
        Returns:
            event: the captured event.
        """
        return EventOverlap(EventHandle())

    @staticmethod
    def get_low_latency_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        return deepep_adaptor.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    @staticmethod
    def get_dfc_workspace_size(
        bs: int,
        h: int,
        ffn_dim: int,
        num_local_experts: int,
        ep_rank_size: int,
        topk: int,
        max_output_size: Optional[int] = None,
        mode: str = "prefill",
        quant_mode: int = 1,
        w2_offload: bool = False,
    ) -> int:
        """
        Workspace bytes a dispatch_ffn_combine launch on this shape needs, rounded up to 2 MiB.

        Mirrors the allocation the launch performs, so the result can be used to budget
        the op's HBM slice instead of measuring the printed workspace line.

        Arguments:
            bs: number of input tokens, x.shape[0].
            h: hidden size, x.shape[1] and the GMM2 output width.
            ffn_dim: GMM1 output width (N), i.e. the ffn dim of the weights.
            num_local_experts: weight1.shape[0] == num_experts // ep_rank_size.
            ep_rank_size: number of ranks in the expert-parallel group.
            topk: number of experts per token, topk_idx.shape[1].
            max_output_size: with balance on (prefill, ZBAL_DFC_BALANCE non-zero),
                the group-wide row budget (bs * topk * ep_rank_size); the workspace
                reserves ceil(1.5 * budget / ep_rank_size) rows per rank. With balance
                off (decode), reserved max output rows per rank. None (or a negative
                value) means bs * topk * ep_rank_size with balance on, bs * topk off.
            mode: scenario selection, "prefill" (default) or "decode" — same meaning
                as in dispatch_ffn_combine. Balance is prefill-only, and it changes
                both the row capacity and the prefetch slot budget.
            quant_mode: route whose payload widths size the row and slot buffers,
                1 (default, int8/fp8 = 8 bit) or 6 (MXFP4 W4A8 = 4-bit weights).
            w2_offload: True sizes the per-group GMM2 host-offload slots and sync
                tail used by dispatch_ffn_combine with a registered W2 pool.

        Returns:
            workspace bytes, a multiple of 2 MiB.
        """
        if mode not in ("prefill", "decode"):
            raise ValueError(f"get_dfc_workspace_size: mode must be 'prefill' or 'decode', got {mode!r}")
        if max_output_size is None:
            max_output_size = -1
        return deepep_adaptor.get_dfc_workspace_size(
            bs,
            h,
            ffn_dim,
            num_local_experts,
            ep_rank_size,
            topk,
            max_output_size,
            1 if mode == "decode" else 0,
            quant_mode,
            1 if w2_offload else 0,
        )

    def get_send_token_idx(self) -> torch.Tensor:
        return self.runtime.get_send_token_idx()

    def malloc_dfc_workspace(self, bytes_: int) -> None:
        """
        Allocate the resident dispatch_ffn_combine workspace; the first call fixes the size.

        The workspace mapping is symmetric HBM (GB-scale); mapping and destroying it
        per launch is far too slow, so the runtime keeps one resident buffer instead.
        Call this before the KV cache split with
        Buffer.get_dfc_workspace_size(...) so the HBM is accounted
        for. A later launch needing more raises instead of resizing, so pass the
        largest shape the Buffer will ever see.
        """
        self.runtime.malloc_dfc_workspace(bytes_)

    @property
    def dfc_workspace_bytes(self) -> int:
        """Resident dfc workspace capacity in bytes (0 = not allocated yet)."""
        return self.runtime.dfc_workspace_bytes()

    def get_dispatch_layout(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, EventOverlap]:
        """
        Calculate the layout required for later communication.

        Arguments:
            topk_idx: `[num_tokens, num_topk]`, dtype must be `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            num_experts: the number of experts.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream:
                control whether all the allocated tensors' ownership to be on the communication stream.

        Returns:
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.int`, whether a token be sent to a rank.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """

        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            event,
        ) = self.runtime.get_dispatch_layout(
            topk_idx,
            num_experts,
            getattr(previous_event, "event", None),
            async_finish,
            allocate_on_comm_stream,
        )
        return (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            EventOverlap(event),
        )

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[Tuple] = None,
        num_tokens_per_rank: Optional[torch.Tensor] = None,
        num_tokens_per_rdma_rank: Optional[torch.Tensor] = None,
        is_token_in_rank: Optional[torch.Tensor] = None,
        num_tokens_per_expert: Optional[torch.Tensor] = None,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        expert_alignment: int = 1,
        num_worst_tokens: int = 0,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        dispatch_wait_recv_cost_stats: Optional[torch.Tensor] = None,
        use_fp8: bool = False,
        use_mxfp8: bool = False,
        quant_mode: Optional[str] = None,
        **kwargs,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        List[int],
        Tuple,
        EventOverlap,
    ]:
        """
        Dispatch tokens to different ranks, both intranode and internode settings are supported.
        Intranode kernels require all the ranks should be visible via HCCS.
        Internode kernels require the ranks in a node should be visible via HCCS, while the ranks with the same GPU
            index should be visible via RDMA.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`, for the first type, the shape must be `[num_tokens, hidden]`,
                and type must be `torch.bfloat16`; for the second type, the first element of the tuple must be shaped as
                `[num_tokens, hidden]` with type `torch.float8_e4m3fn`, the second must be `[num_tokens, hidden // 128]`
                 (requiring divisible) with type `torch.float`.
            handle: an optional communication handle,
                if set, the CPU will reuse the layout information to save some time.
            num_tokens_per_rank: `[num_ranks]` with `torch.int`, the number of tokens to be sent to each rank.
            num_tokens_per_rdma_rank: `[num_rdma_ranks]` with `torch.int`, the number of tokens to be sent to each RDMA
                rank (with the same GPU index), return `None` for intranode settings.
            is_token_in_rank: `[num_tokens, num_ranks]` with `torch.bool`, whether a token be sent to a rank.
            num_tokens_per_expert: `[num_experts]` with `torch.int`, the number of tokens to be sent to each expert.
            topk_idx: `[num_tokens, num_topk]` with `torch.int64`, the expert indices selected by each token,
                `-1` means no selections.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            expert_alignment: align the number of tokens received by each local expert to this variable.
            num_worst_tokens: the worst number of tokens to receive, if specified, there will be no CPU sync, and it
                will be NPU-graph compatible. Please also notice that this flag is for intranode only.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream:
                control whether all the allocated tensors' ownership to be on the communication stream.
            dispatch_wait_recv_cost_stats:
                `[num_ranks]` with `torch.int`, record the time it takes for the dispatch phase
                to receive all tokens from each slave rank in the current rank.
            use_fp8: whether to enable FP8 casting, resolved to `int8` on all devices.
            use_mxfp8: whether to enable MXFP8 casting, only supported on A5 (Ascend950*) devices,
                resolved to `mx_fp8_e4m3`. Takes priority over `use_fp8`.

        Returns:
            recv_x: received tokens, the first element is a `torch.Tensor` shaped as `[received_token_count, hidden]`
                with `torch.int8`, the second tensor is the corresponding scales for the first element
                with shape `[received_token_count]` with `torch.float`.
            recv_topk_idx: received expert indices.
            recv_topk_weights: received expert weights.
            num_recv_tokens_per_expert_list: Python list shaped `[num_local_experts]`, the received token count by
                each local expert, aligned to the input `expert_alignment`. If `num_worst_tokens` is specified,
                the list will be empty. The list format is controlled by the environment variable
                `MOE_EXPERT_TOKEN_NUMS_TYPE`: `1` (default) = per-expert token count;
                `0` = prefix sum of the token count received by each local expert.
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Default config
        config = self.get_dispatch_config(self.group_size) if config is None else config

        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            raise NotImplementedError("Not support internode")

        # Launch the kernel with cached or non-cached mode
        _tuple = isinstance(x, tuple)
        if _tuple:
            x, x_scales = x
        is_fp8 = (
            _tuple
            and x_scales is not None
            and x_scales.numel() != 0
            and getattr(x, "dtype", None) in (torch.float8_e4m3fn, torch.float8_e5m2)
        )
        if not is_fp8:
            x_scales = None
        use_quant_env = os.getenv("DEEP_NORMAL_MODE_USE_INT8_QUANT") == "1"

        # Determine quant_type: explicit parameter takes priority, then infer from input.
        # Supported: "none", "int8", "mx_fp8_e4m3", "mx_fp8_e5m2"
        if quant_mode:
            quant_type = quant_mode
        elif use_mxfp8:
            quant_type = "mx_fp8_e4m3"
        elif use_fp8:
            quant_type = "int8"
        else:
            quant_type = "int8" if use_quant_env else "none"
        use_quant = quant_type != "none"

        if handle is not None:
            raise NotImplementedError("Optional communication handle is not supported yet.")
        else:
            if not (
                num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None
            ):
                raise ValueError("num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert must be valid")
            (
                recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                put_offset,
                balance_matrix,
                event,
            ) = self.runtime.intranode_dispatch(
                x,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                is_token_in_rank,
                num_tokens_per_expert,
                num_worst_tokens,
                config,
                getattr(previous_event, "event", None),
                async_finish,
                allocate_on_comm_stream,
                use_quant,
                quant_type,
            )
            handle = (
                is_token_in_rank,
                topk_idx,
                topk_weights,
                put_offset,
                balance_matrix,
            )
            if is_fp8:
                recv_x_return = (recv_x, recv_x_scales)
            elif _tuple:
                recv_x_return = (recv_x, None)
            elif use_quant:
                recv_x_return = (recv_x, recv_x_scales)
            else:
                recv_x_return = recv_x

            return (
                recv_x_return,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                handle,
                EventOverlap(event),
            )

    def combine(
        self,
        x: torch.Tensor,
        handle: Tuple,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        combine_send_cost_stats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap]:
        """
        Combine (reduce) tokens (addition **without** weights) from different ranks, both intranode and internode
            settings are supported.
        Intranode kernels require all the ranks should be visible via HCCS.
        Internode kernels require the ranks in a node should be visible via HCCS, while the ranks with the same NPU
            index should be visible via RDMA.

        Arguments:
            x: `[num_tokens, hidden]` with `torch.bfloat16`, the tokens to send for reducing to its original ranks.
            handle: a must-set communication handle, you can obtain this from the dispatch function.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`,
                the tokens' top-k weights for reducing to its original ranks.
            config: the performance tuning config.
            previous_event: the event to wait before actually executing the kernel.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership
                to be on the communication stream.
            combine_send_cost_stats: `[num_ranks]`: record the time when the current rank sends all tokens
                to other ranks in the combine phase.

        Returns:
            recv_x: the reduced token from its dispatched ranks.
            recv_topk_weights: the reduced top-k weights from its dispatch ranks.
            event: the event after executing the kernel (valid only if `async_finish` is set).
        """
        # Internode
        if self.runtime.get_num_rdma_ranks() > 1:
            raise NotImplementedError("Not support internode")

        # NOTES: the second `_` is for the sending side, so we should use the third one
        (
            is_token_in_rank,
            topk_idx,
            topk_weights_ori,
            put_offset,
            balance_matrix,
        ) = handle

        # Launch the kernel
        recv_x, recv_topk_weights, event = self.runtime.intranode_combine(
            x,
            topk_idx,
            topk_weights_ori,
            put_offset,
            balance_matrix,
            getattr(previous_event, 'event', None),
            async_finish,
            allocate_on_comm_stream,
        )
        return recv_x, recv_topk_weights, EventOverlap(event)

    def clean_low_latency_buffer(self, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int) -> None:
        """
        As low-latency kernels require part of the buffer to be zero-initialized, so it is vital to clean the buffer
            if the buffer is dirty at some time.
        For example, after running the normal dispatch/combine, you must run this function before executing any
            low-latency kernel.

        Arguments:
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch,
                all the ranks must hold the same value.
            hidden: the hidden dimension of each token.
            num_experts: the number of all experts.
        """
        self.runtime.clean_low_latency_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts)

    def low_latency_dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        use_fp8: bool = True,
        round_scale: bool = False,
        use_ue8m0: bool = False,
        use_mxfp8: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        topk_weights: Optional[torch.Tensor] = None,
        quant_mode: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple, EventOverlap, Callable]:
        """
        A low-latency implementation for dispatch.

        Arguments:
            x: `torch.Tensor` with `torch.bfloat16`, shaped as `[num_tokens, hidden]`, only several hidden shapes are
                supported. The number of tokens to be dispatched must be less than `num_max_dispatch_tokens_per_rank`.
            topk_idx: `torch.Tensor` with `torch.int64`, shaped as `[num_tokens, num_topk]`, only several top-k shapes
                are supported. `-1` indices (not selecting any expert) are supported.
            num_max_dispatch_tokens_per_rank: the maximum number of tokens to dispatch,
                all the ranks must hold the same value.
            num_experts: the number of all experts.
            cumulative_local_expert_recv_stats: a cumulative expert count tensor for statistics, which should have shape
                `[num_local_experts]` and be typed as `torch.int`. This is useful for online service EP load balance
                monitoring.
            use_fp8: whether to enable FP8 casting, with this, the received data will be
                a tuple of FP8 tensor and scaling factors.
            round_scale: whether round the scaling factors into power of 2.
            use_ue8m0: whether use UE8M0 as scaling factor format (available only with `round_scale=True`).
            use_mxfp8: whether to enable MXFP8 (block-wise e8m0 scales) casting, only supported on A5
                (Ascend950*) devices. When set, `use_fp8`/`use_ue8m0` are ignored.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to
                make sure the data's arrival. If you do not set this flag, the kernel will ensure the data's arrival.
            topk_weights: `torch.Tensor` with `torch.float`, shaped as `[num_tokens, num_topk]`, the expert weights
                selected. Currently, this is only used for compatible with DeepEP.

        Returns:
            recv_x: a tensor or tuple with received tokens for each expert.
                With `use_fp8=True`: the first element is a `torch.Tensor` shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.float8_e4m3fn`.
                The second tensor is the corresponding scales for the first element with shape
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 128]` with `torch.float`,
                if `use_ue8m0=False`. With `use_ue8m0=True`, the second one is packed and shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden // 512]`
                with type `torch.int`. Notice that, the last-two-dimension of the scaling tensors are in column-major
                for TMA compatibility. With `use_fp8=False`, the result would be a tensor shaped as
                `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`.
                Moreover, not all tokens are valid, only some of the `num_max_dispatch_tokens_per_rank * num_ranks` are,
                as we do not synchronize CPU received count with GPU (also not incompatible with CUDA graph if synced).
            recv_count: a tensor shaped `[num_local_experts]` with type `torch.int`, indicating how many tokens each
                expert receives. As mentioned before, not all tokens are valid in `recv_x`. The tensor format is
                controlled by the environment variable `MOE_EXPERT_TOKEN_NUMS_TYPE`: `1` (default) = per-expert
                token count; `0` = prefix sum of the token count received by each local expert.
            handle: the communication handle to be used in the `low_latency_combine` function.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        topk_ids = topk_idx.int()
        # Determine quant_mode_name: explicit parameter takes priority, then infer from bool flags.
        # Supported: "none", "int8", "mx_fp8_e4m3", "mx_fp8_e5m2"
        if quant_mode is not None:
            quant_mode_name = quant_mode
        elif use_mxfp8:
            quant_mode_name = "mx_fp8_e4m3"
        elif use_fp8:
            quant_mode_name = "mx_fp8_e4m3" if use_ue8m0 else "int8"
        else:
            quant_mode_name = "none"
        # The LL kernel supports "none"/"int8"/"mx_fp8_e4m3"/"mx_fp8_e5m2" natively;
        # unsupported modes raise in the C++ layer instead of being silently downgraded.
        # The result is a (fp8 data, scales) tuple whenever quantization is enabled, so
        # derive the return format from quant_mode_name instead of the legacy bool flags.
        use_fp8 = quant_mode_name != "none"
        (
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
            event,
            hook,
        ) = self.runtime.low_latency_dispatch(
            x,
            topk_ids,
            cumulative_local_expert_recv_stats,
            num_max_dispatch_tokens_per_rank,
            num_experts,
            async_finish,
            return_recv_hook,
            quant_mode_name,
        )
        handle = (
            packed_recv_src_info,
            packed_recv_layout_range,
            num_max_dispatch_tokens_per_rank,
            x.size(1),
            num_experts,
            packed_recv_count,
        )
        tensors_to_record = (
            x,
            topk_idx,
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
            cumulative_local_expert_recv_stats,
        )
        return (
            (packed_recv_x, packed_recv_x_scales) if use_fp8 else packed_recv_x,
            packed_recv_count,
            handle,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def low_latency_combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: tuple,
        zero_copy: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap, Callable]:
        """
        A low-latency implementation for combine.

        Arguments:
            x: `[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]` with `torch.bfloat16`,
                the local calculated tokens to be sent to this original rank and reduced.
            topk_idx: `[num_combined_tokens, num_topk]` with `torch.int64`, the expert indices selected
                by the dispatched tokens. `-1` indices (not selecting any expert) are supported.
                Note that, `num_combined_tokens` equals to the number of dispatched tokens.
            topk_weights: `[num_combined_tokens, num_topk]` with `torch.float`,
                the expert weights selected by the dispatched
                tokens. The received tokens will be reduced with the weights in this tensor.
            handle: the communication handle given by the `dispatch` function.
            zero_copy: whether the tensor is already copied into the RDMA buffer, should be cooperative
                with `get_next_low_latency_combine_buffer`.
            async_finish: the current stream will not wait for the communication kernels to be finished if set.
            return_recv_hook: return a receiving hook if set. If set, the kernel will just do the RDMA request issues,
                but **without actually receiving the data**. You must call the received hook to make sure
                the data's arrival. If you do not set this flag, the kernel will ensure the data's arrival.
            out: the in-place output tensor, if set, the kernel will write the result to this tensor
                and return it directly.

        Returns:
            combined_x: the reduced token tensor, with shape `[num_combined_tokens, hidden]` and type `torch.bfloat16`.
            event: the event after executing the kernel (valid only if `async_finish` is set).
            hook: the receiving hook function (valid only if `return_recv_hook` is set).
        """
        topk_ids = topk_idx.int()
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
            packed_recv_count,
        ) = handle
        combined_x, event, hook = self.runtime.low_latency_combine(
            x,
            topk_ids,
            topk_weights,
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            num_experts,
            packed_recv_count,
            zero_copy,
            async_finish,
            return_recv_hook,
            out,
        )
        tensors_to_record = (
            x,
            topk_idx,
            topk_weights,
            src_info,
            layout_range,
            combined_x,
        )
        return (
            combined_x,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def dispatch_ffn_combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        weight1: torch.Tensor,
        scale1: torch.Tensor,
        weight2: Optional[torch.Tensor],
        scale2: Optional[torch.Tensor],
        topk_weights: torch.Tensor,
        max_output_size: int,
        num_experts: int,
        quant_mode: int = 1,
        swiglu_limit: float = 0.0,
        mode: str = "prefill",
        shared_weight1: Optional[torch.Tensor] = None,
        shared_scale1: Optional[torch.Tensor] = None,
        shared_weight2: Optional[torch.Tensor] = None,
        shared_scale2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fused dispatch + GMM1 + SwiGLU + GMM2 + combine MoE operation with zbal pull-style EP.

        Arguments:
            x: input tokens.
            topk_idx: top-K expert IDs.
            weight1: GMM1 expert weight (INT8 zN, MXFP8 ND, or packed E2M1 for W4A8).
            scale1: GMM1 weight scale (float32, int64-packed, or e8m0 bytes).
            weight2: GMM2 expert weight, same flavor as weight1. May be None with full W2 offload.
            scale2: GMM2 weight scale. May be None with full W2 offload.
            topk_weights: per-token expert weights.
            max_output_size: with balance on (prefill), the group-wide row budget
                (bs * topk * ep_rank_size); the launch reserves 1.5x its per-rank mean
                rounded up to whole rows. Routed rows still above that capacity
                after migration contribute zero to the output. With balance off,
                this is the reserved maximum row count per rank.
            num_experts: total number of MoE experts.
            quant_mode: 1 = INT8 (default), 6 = W4A8; FP8 is selected by weight dtype.
            swiglu_limit: W4A8-only SwiGLU clamp, 0 disables it.
            mode: scenario selection, "prefill" (default) or "decode".
            shared_weight1: optional shared-expert w1, one routed expert slice of weight1.
            shared_scale1: optional shared-expert w1 per-channel scales.
            shared_weight2: optional shared-expert w2, one routed expert slice of weight2.
            shared_scale2: optional shared-expert w2 per-channel scales; give all four or none (prefill and
                decode; INT8 on A3, MX fp8 on A5).

        Returns:
            output: combined output tokens, same shape and dtype as x.
            expert_token_nums: token count per local expert, dtype int32.
        """
        # W4A8 weight/scale dtype checks live in the C++ route validation (ValidateW4A8).
        topk_idx = topk_idx.int()

        if self._host_w2 is not None:
            weight2, scale2 = self._host_w2.inputs(weight2, scale2, x.device)
        elif weight2 is None or scale2 is None:
            raise ValueError("dispatch_ffn_combine requires weight2 and scale2 without a registered W2 pool")

        scale1 = _pack_scale(scale1)
        scale2 = _pack_scale(scale2)
        # Shared scales use the same packing.
        if shared_scale1 is not None:
            shared_scale1 = _pack_scale(shared_scale1)
        if shared_scale2 is not None:
            shared_scale2 = _pack_scale(shared_scale2)

        # Scenario mode is caller-declared - never inferred from shapes - and
        # selects a launch symbol (a TU compiled against its ScenarioPolicy).
        if mode not in ("prefill", "decode"):
            raise ValueError(f"dispatch_ffn_combine: mode must be 'prefill' or 'decode', got {mode!r}")
        scenario_mode = 1 if mode == "decode" else 0
        if self._host_w2 is not None and scenario_mode != 0:
            raise ValueError("DFC W2 offload requires prefill")

        if scenario_mode == 1 and scale1.dtype == torch.int8 and weight1.dtype == torch.uint8:
            raise ValueError("dispatch_ffn_combine: decode mode with fp8 weights is not available until P1")

        output, expert_token_nums = self.runtime.dispatch_ffn_combine(
            x,
            topk_idx,
            weight1,
            scale1,
            weight2,
            scale2,
            topk_weights,
            max_output_size,
            num_experts,
            quant_mode,
            swiglu_limit,
            scenario_mode,
            shared_weight1,
            shared_scale1,
            shared_weight2,
            shared_scale2,
        )

        return output, expert_token_nums

    def prepare_host_w2(self, weight2: torch.Tensor, scale2: torch.Tensor) -> None:
        """Collectively upload one W2/scale2 pair and enable offload on this Buffer."""
        if self._host_w2 is not None:
            raise RuntimeError(f"prepare_host_w2: call uninit_host_w2 first, rankId={self.rank}")
        if weight2.device.type != "npu" or weight2.device != scale2.device:
            raise RuntimeError(
                f"prepare_host_w2: expected both tensors on the same NPU, "
                f"got {weight2.device}/{scale2.device}, rankId={self.rank}"
            )
        if weight2.ndim != 3 or weight2.numel() == 0 or not weight2.is_contiguous() or not scale2.is_contiguous():
            raise RuntimeError(
                f"prepare_host_w2: expected nonempty 3D contiguous W2 and contiguous scale2, rankId={self.rank}"
            )
        packed_s2 = _pack_scale(scale2)
        pool = HostW2Pool(self.rank, self.group_size, weight2.device)
        self._host_w2 = pool
        try:
            pool.prepare(self.runtime, weight2, packed_s2)
        except BaseException:
            if not pool.needs_cleanup:
                self._host_w2 = None
            raise

    def uninit_host_w2(self) -> None:
        """Collectively synchronize and release this Buffer's W2 pool."""
        if self._host_w2 is not None:
            self._host_w2.close(self.runtime)
            self._host_w2 = None
