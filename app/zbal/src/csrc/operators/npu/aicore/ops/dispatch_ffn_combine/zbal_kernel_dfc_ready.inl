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

// Private members of DispatchFFNCombineKernel. The coordinator owns both queue cursors.
// Each mailbox, acknowledgement, round broadcast and completion slot occupies its own cache line.
using ReadyTask = zbal::dfc::ReadyTask;
using ReadyGroup = zbal::dfc::ReadyGroup;
using ReadySignal = zbal::dfc::ReadySignal;
using PullCursor = zbal::dfc::PullCursor;
zbal::dfc::ReadyLayout readyLayout_{};
zbal::dfc::ReadyQueues readyQueues_{};

template <class T>
CATLASS_DEVICE __gm__ T *ReadyTable(uint64_t offset) const
{
    return reinterpret_cast<__gm__ T *>(workspaceInfo.ptrReadySchedule + offset);
}

CATLASS_DEVICE __gm__ uint32_t *ReadyFlag(uint64_t offset, uint32_t index = 0) const
{
    return &ReadyTable<ReadySignal>(offset)[index].value;
}

CATLASS_DEVICE void BindReadySchedule(Params const &params)
{
    readyLayout_ = zbal::dfc::MakeReadyLayout(params.expertPerRank + params.balanceSlots, params.EP, params.aivNum);
    readyQueues_.groups = ReadyTable<ReadyGroup>(readyLayout_.groups);
    readyQueues_.segments = ReadyTable<zbal::dfc::ReadySegment>(readyLayout_.segments);
    readyQueues_.ranks = params.EP;
    readyQueues_.expertsPerRank = params.expertPerRank;
    readyQueues_.rowsPerTask = zbal::dfc::PullRows(params.problemShape.k() + ALIGN_512);
    BalanceSlotStrides(params, readyQueues_.slabBytes);
}

CATLASS_DEVICE void DescribeReadyGroup(Params const &params, uint32_t g, uint32_t base)
{
    auto &group = readyQueues_.groups[g];
    group.rowBase = base;
    group.rows = Gmm2GroupRows(params, g, base);
    group.expert = PlanExpert(params, g);
    group.slot = PlanSlot(params, g);
    group.remaining = 0;
    uint64_t maxBytes = 0;
    uint32_t dst = base;
    const uint32_t stride = params.problemShape.k() + ALIGN_512;
    for (uint32_t r = 0; r < readyQueues_.ranks; ++r) {
        const uint64_t i = static_cast<uint64_t>(g) * readyQueues_.ranks + r;
        auto &seg = readyQueues_.segments[i];
        const auto srcIndex = r * params.expertPerRank + g;
        int32_t count;
        if (BalanceEnabled(params)) {
            seg.srcRow = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcOff)[i];
            count = reinterpret_cast<__gm__ int32_t *>(workspaceInfo.ptrPlanEntrySrcCnt)[i];
        } else {
            seg.srcRow = eprCumsum(srcIndex);
            count = tokenPerExpert(tokenPerExpertLayout(r, params.rank, g));
        }
        const uint32_t rows = count > 0 ? static_cast<uint32_t>(count) : 0;
        const uint32_t available = group.rows - (dst - base);
        seg.rows = rows < available ? rows : available;
        seg.dstRow = dst;
        dst += seg.rows;
        group.remaining += zbal::dfc::FragmentCount(seg.rows, readyQueues_.rowsPerTask);
        uint64_t bytes = static_cast<uint64_t>(seg.rows) * stride;
        if (group.rows && group.slot >= 0 && r == group.expert / readyQueues_.expertsPerRank) {
            for (uint32_t k = 0; k < zbal::dfc::kWeightKinds; ++k) {
                bytes += readyQueues_.slabBytes[k];
                group.remaining += zbal::dfc::FragmentCount(readyQueues_.slabBytes[k], zbal::dfc::kPullBytes);
            }
        }
        maxBytes = bytes > maxBytes ? bytes : maxBytes;
    }
    group.cost = maxBytes / ResolvePullSlices(params);
    group.hot = group.cost >= zbal::dfc::kHotBytes;
}

CATLASS_DEVICE void InitReadySchedule(Params const &params)
{
    const uint32_t groups = PlanGroupCount(params);
    DcciPlanTable(workspaceInfo.ptrEprCumsum, params.EP * params.expertPerRank * sizeof(int32_t));
    DcciPlanTable(workspaceInfo.ptrcumsumMM, params.EP * params.expertPerRank * sizeof(int32_t));
    uint32_t active = 0;
    uint32_t base = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        if (BalanceEnabled(params)) {
            base = PlanEntries()[g * DFC_PLAN_ENTRY_WORDS + 1];
        }
        DescribeReadyGroup(params, g, base);
        auto &group = readyQueues_.groups[g];
        if (group.rows) {
            readyQueues_.Insert(g, active++);
        }
        base += group.rows;
        ZbalStateFlagSet(ReadyFlag(readyLayout_.done, g), group.rows == 0);
        ZbalStateFlagSet(ReadyFlag(readyLayout_.pulled, g), group.rows == 0);
        ZbalStateFlagSet(ReadyFlag(readyLayout_.rounds, g), 0);
    }
    for (uint32_t lane = 0; lane < coreNum; ++lane) {
        auto &mail = ReadyTable<ReadyTask>(readyLayout_.mail)[lane];
        mail.kind = 0;
        ZbalStateFlagSet(&mail.sequence, 0);
        ZbalStateFlagSet(ReadyFlag(readyLayout_.ack, lane), 0);
        if (lane < coreNum / 2) {
            ZbalStateFlagSet(ReadyFlag(readyLayout_.retired, lane), 0);
        }
    }
    DcciPlanTable(workspaceInfo.ptrReadySchedule + readyLayout_.groups, groups * sizeof(ReadyGroup));
    ZbalStateFlagSet(ReadyFlag(0), active);
}

CATLASS_DEVICE void CopyReadyWeight(Params const &params, const __gm__ ReadyTask &task)
{
    const uint32_t k = task.kind - 1;
    const uint32_t r = task.source;
    const auto &group = readyQueues_.groups[task.group];
    const uint64_t remote[] = {remoteW1Gva_[r], remoteS1Gva_[r], remoteW2Gva_[r], remoteS2Gva_[r]};
    const uint64_t stride = readyQueues_.slabBytes[k];
    const uint64_t local = group.expert % readyQueues_.expertsPerRank;
    AscendC::GlobalTensor<int8_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(remote[k] + local * stride + task.byteOffset));
    const uint64_t address = PlanWeightBase(params, group.slot, k) + group.slot * stride + task.byteOffset;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(address));
    CopyGMToGM(dst, src, task.length, 88 * 1024);
}

CATLASS_DEVICE void RunReadyWorker(Params const &params)
{
    auto &mail = ReadyTable<ReadyTask>(readyLayout_.mail)[coreIdx];
    uint32_t seq = 0;
    while (true) {
        while (ReadWorkspaceFlag(&mail.sequence) == seq) {
            SPIN_WAIT_CYCLES();
        }
        seq = mail.sequence;
        if (mail.kind == zbal::dfc::kStopTask) {
            return;
        }
        if (mail.kind == 0) {
            PullIdentitySegment(params, mail.dstRow, mail.srcRow, mail.source, mail.length);
        } else {
            zbal::dcciCacheline(reinterpret_cast<__gm__ uint8_t *>(&readyQueues_.groups[mail.group]));
            CopyReadyWeight(params, mail);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        ZbalStateFlagSet(ReadyFlag(readyLayout_.ack, coreIdx), seq);
    }
}

CATLASS_DEVICE void RetireReadyTask(Params const &params, uint32_t id)
{
    auto &group = readyQueues_.groups[id];
    if (--group.remaining == 0) {
        ZbalStateFlagSet(ReadyFlag(readyLayout_.pulled, id), 1);
        if (params.profBuf != nullptr) {
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 10,
                                      id, group.hot, group.rows, group.cost);
        }
    }
}

CATLASS_DEVICE void DispatchReadyTasks(Params const &params)
{
    if (coreIdx != 0) {
        RunReadyWorker(params);
        return;
    }
    const uint32_t active = *ReadyFlag(0);
    uint32_t hot = 0;
    while (hot < active && readyQueues_.groups[readyQueues_.groups[hot].order].hot) {
        ++hot;
    }
    PullCursor queues[2] = {{hot, active, 0, 0}, {0, hot, 0, 0}};
    uint32_t workers = coreNum - 1;
    uint32_t borrowed[2] = {};
    while (workers > 0) {
        for (uint32_t lane = 1; lane < coreNum; ++lane) {
            auto &mail = ReadyTable<ReadyTask>(readyLayout_.mail)[lane];
            if (mail.kind == zbal::dfc::kStopTask || ReadWorkspaceFlag(ReadyFlag(readyLayout_.ack, lane)) !=
                                                      mail.sequence) {
                continue;
            }
            if (mail.sequence != 0) {
                RetireReadyTask(params, mail.group);
            }
            uint32_t loan = 0;
            if (!readyQueues_.Assign(queues, lane, coreNum - 1, mail, loan)) {
                --workers;
            } else if (loan != 0) {
                ++borrowed[readyQueues_.groups[mail.group].hot];
            }
            ZbalStateFlagSet(&mail.sequence, mail.sequence + 1);
        }
    }
    if (params.profBuf != nullptr) {
        zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 12,
                                  borrowed[0], borrowed[1]);
    }
}

CATLASS_DEVICE uint32_t BeginReadyRounds(Params const &params)
{
    if (BalanceEnabled(params)) {
        DcciPlanTables(params);
    }
    DcciPlanTable(workspaceInfo.ptrcumsumMM, params.EP * params.expertPerRank * sizeof(int32_t));
    const uint32_t groups = PlanGroupCount(params);
    DcciPlanTable(workspaceInfo.ptrReadySchedule + readyLayout_.groups, groups * sizeof(ReadyGroup));
    return ReadWorkspaceFlag(ReadyFlag(0));
}

CATLASS_DEVICE uint32_t ReadyGroupForRound(Params const &params, uint32_t round, uint32_t active)
{
    auto *broadcast = ReadyFlag(readyLayout_.rounds, round);
    ProfStart(params, ZBAL_PROF_DFC_GMM1_WAIT);
    uint32_t id;
    if (coreIdx == 0) {
        do {
            id = readyQueues_.Select(active, [&](uint32_t group) {
                return ReadWorkspaceFlag(ReadyFlag(readyLayout_.done, group)) == 0 &&
                       ReadWorkspaceFlag(ReadyFlag(readyLayout_.pulled, group)) != 0;
            });
            if (id == UINT32_MAX) {
                SPIN_WAIT_CYCLES();
            }
        } while (id == UINT32_MAX);
        ZbalStateFlagSet(broadcast, id + 1);
        if (params.profBuf != nullptr) {
            zbal::ZBAL_PROF_DUMP_LANE(params.profBuf, params.profTracePerCore, ProfLane(), __LINE__, 11, round, id);
        }
    } else {
        uint32_t selected;
        while ((selected = ReadWorkspaceFlag(broadcast)) == 0) {
            SPIN_WAIT_CYCLES();
        }
        id = selected - 1;
    }
    ProfStop(params, ZBAL_PROF_DFC_GMM1_WAIT);
    return id;
}

CATLASS_DEVICE void RetireReadyRound(uint32_t round, uint32_t group)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    ZbalStateFlagSet(ReadyFlag(readyLayout_.retired, coreIdx), round + 1);
    if (coreIdx == 0) {
        for (uint32_t c = 1; c < coreNum; ++c) {
            while (ReadWorkspaceFlag(ReadyFlag(readyLayout_.retired, c)) != round + 1) {
                SPIN_WAIT_CYCLES();
            }
        }
        ZbalStateFlagSet(ReadyFlag(readyLayout_.done, group), 1);
    }
}

CATLASS_DEVICE void WaitReadyChunk(Params const &params, uint32_t bound, uint32_t &cursor)
{
    ProfStart(params, ZBAL_PROF_DFC_SWIGLU_WAIT);
    for (; cursor < bound; ++cursor) {
        while (ReadWorkspaceFlag(ReadyFlag(readyLayout_.done, cursor)) == 0) {
            SPIN_WAIT_CYCLES();
        }
    }
    ProfStop(params, ZBAL_PROF_DFC_SWIGLU_WAIT);
}
