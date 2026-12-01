from typing import Optional, Tuple

import torch
import torch_npu
from zbal.zbal.deepep_adaptor import Config, EventHandle


def _pack_scale(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        # MXFP8 e8m0 scale bytes (pre-packed layout) reach the kernel
        # verbatim — converting them to float here would destroy the
        # byte layout the MX GEMMs read. The runtime dtype map has no
        # uint8, so alias through int8 (same bytes).
        return scale.view(torch.int8)
    if scale.dtype in (torch.int64, torch.int8):
        return scale
    if scale.dtype != torch.float32:
        scale = scale.float()
    import numpy as np
    packed = torch.from_numpy(
        np.frombuffer(scale.cpu().numpy().tobytes(), dtype=np.int32).astype(np.int64)
    ).to(scale.device)
    return packed


class EventOverlap:
    def __init__(
        self,
        event: Optional[EventHandle] = None,
        extra_tensors: Optional[Tuple[torch.Tensor]] = None,
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the NPU event captured.
            extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with NPU graph.
        """
        self.event = event

        # NOTES: we use extra tensors to achieve stream recording, otherwise,
        # stream recording will be incompatible with NPU graph.
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        """
        The current stream waits for the event to be finished.
        """
        pass
