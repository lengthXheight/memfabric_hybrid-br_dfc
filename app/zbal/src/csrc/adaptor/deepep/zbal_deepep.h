/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * ZBAL is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#ifndef ZBAL_DEEPEP_H_
#define ZBAL_DEEPEP_H_

#include <optional>
#include <tuple>
#include <vector>

#include <ATen/Tensor.h>
#include <torch/python.h>
#include <torch/types.h>

#include "aclnn/opdev/platform.h"
#include "dl_cann_api.h"

#include "zbal_def.h"
#include "zbal_env_helper.h"
#include "zbal_deepep_config.h"
#include "zbal_deep_event.h"

namespace zbal {
namespace adaptor {
namespace deep_ep {

struct Buffer {
public:
    Buffer(int rank, int num_ranks, int64_t num_nvl_bytes, int64_t num_rdma_bytes, bool low_latency_mode,
           std::string moe_group_name);

    ~Buffer() noexcept(false);

    bool is_available() const;

    bool is_internode_available() const;

    int get_num_rdma_ranks() const;

    int get_rdma_rank() const;

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts);

    at::Tensor get_send_token_idx() const;

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>>
    get_dispatch_layout(const torch::Tensor &topk_idx, int num_experts, std::optional<EventHandle> &previous_event,
                        bool async, bool allocate_on_comm_stream);

    std::tuple<at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
               std::vector<int>, at::Tensor, at::Tensor, std::optional<EventHandle>>
    intranode_dispatch(const at::Tensor &x, const std::optional<at::Tensor> &x_scales,
                       const std::optional<at::Tensor> &topk_idx, const std::optional<at::Tensor> &topk_weights,
                       const std::optional<at::Tensor> &num_tokens_per_rank, const at::Tensor &is_token_in_rank,
                       const std::optional<at::Tensor> &num_tokens_per_expert, int num_worst_tokens,
                       const Config &config, std::optional<EventHandle> &previous_event, bool async,
                       bool allocate_on_comm_stream, bool use_quant, const std::string &quant_type);

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>>
    intranode_combine(const torch::Tensor &x, const torch::Tensor &topk_idx,
                      const std::optional<torch::Tensor> &topk_weights, const torch::Tensor &put_offset,
                      const torch::Tensor &balance_matrix, std::optional<EventHandle> &previous_event, bool async,
                      bool allocate_on_comm_stream);

    std::tuple<at::Tensor, std::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, std::optional<EventHandle>,
               std::optional<std::function<void()>>>
    low_latency_dispatch(const at::Tensor &x, const at::Tensor &topk_idx,
                         const std::optional<at::Tensor> &cumulative_local_expert_recv_stats,
                         int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts, bool async,
                         bool return_recv_hook, const std::string &quant_mode_name);

    std::tuple<at::Tensor, std::optional<EventHandle>, std::optional<std::function<void()>>>
    low_latency_combine(const at::Tensor &x, const at::Tensor &topk_idx, const at::Tensor &topk_weights,
                        const at::Tensor &src_info, const at::Tensor &layout_range,
                        int64_t num_max_dispatch_tokens_per_rank, int64_t num_experts,
                        const at::Tensor &packed_recv_count, bool zero_copy, bool async, bool return_recv_hook,
                        const std::optional<at::Tensor> &out);

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
    std::tuple<at::Tensor, at::Tensor>
    dispatch_ffn_combine(const at::Tensor &x, const at::Tensor &expert_ids, const at::Tensor &weight1,
                         const at::Tensor &scale1, const at::Tensor &weight2, const at::Tensor &scale2,
                         const at::Tensor &expert_scales, int64_t max_output_size, int64_t num_experts,
                         int64_t quant_mode, float swiglu_limit, int64_t scenario_mode,
                         const std::optional<at::Tensor> &shared_weight1 = std::nullopt,
                         const std::optional<at::Tensor> &shared_scale1 = std::nullopt,
                         const std::optional<at::Tensor> &shared_weight2 = std::nullopt,
                         const std::optional<at::Tensor> &shared_scale2 = std::nullopt) const;

    uint32_t RegisterDfcW2Pool(uint64_t w2Gva, uint64_t s2Gva);
    void ClearDfcW2Pool() noexcept;

    // Resident dfc workspace: the first call fixes the size; malloc_dfc_workspace() and launches share it.
    at::Tensor &EnsureDfcWorkspace(int64_t bytes) const;

    // Current resident workspace capacity in bytes (0 = not allocated yet).
    int64_t DfcWorkspaceBytes() const noexcept;
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED

private:
    int device_id;
    int rank, rdma_rank, nvl_rank;
    int num_ranks, num_rdma_ranks, num_nvl_ranks;
    op::SocVersion soc_version;
    int num_max_hccs_peers;
    int num_aiv_cores_{0};

    int64_t num_nvl_bytes;
    int64_t num_rdma_bytes;

    bool low_latency_mode = false;

    std::string moe_group_name;
    zbal_comm_t comm_{nullptr};
    aclrtStream comm_stream_;

    bool available = false;
    bool is_padding = false;
    int padding_cnt = 0;

    at::Tensor send_token_idx;
    at::Tensor new_topk_idx;
    at::Tensor ori_x;
    at::Tensor new_scales;

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
    // Resident dfc workspace: allocated once and never resized; mutable because launches are const.
    mutable at::Tensor dfcWorkspace_;
    mutable int64_t dfcWorkspaceBytes_ = 0;
    std::optional<DfcW2OffloadConfig> dfcW2Offload_;
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED
};

#if defined(ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED)
// Workspace bytes for one dispatch_ffn_combine launch, rounded to 2 MiB. With balance on, maxOutputSize is the
// group row budget (< 0 = bs*topk*EP) and the rows are 1.5x its per-rank mean; off, it is per-rank rows
// (< 0 = bs*topk). scenarioMode 0/1 = prefill/decode; quantMode sets the payload width; throws on bad shapes.
int64_t GetDfcWorkspaceSize(int64_t bs, int64_t h, int64_t ffnDim, int64_t numLocalExperts, int64_t epRankSize,
                            int64_t topk, int64_t maxOutputSize, int64_t scenarioMode,
                            int64_t quantMode = QUANT_BF16_2_INT8, int64_t w2Offload = 0);
#endif // ZBAL_OP_DISPATCH_FFN_COMBINE_ENABLED
} // namespace deep_ep
} // namespace adaptor
} // namespace zbal

#endif // ZBAL_DEEPEP_H_
