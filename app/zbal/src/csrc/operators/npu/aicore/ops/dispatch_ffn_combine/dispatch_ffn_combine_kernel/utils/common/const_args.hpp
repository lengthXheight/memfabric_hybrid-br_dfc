
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
// One MiB in bytes.
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;

// Float slots per rank in the soft-flag buffer.
constexpr static int32_t FLAGSTRIDE = 16;

// Per-core UB status-slot stride in elements.
constexpr static int32_t UB_ALIGN = 32;

// Tag 0x2 flag ids, one per pipeline stage boundary. Budget per tag: 0..7 FFTS, 8..10 catlass barriers
// (AIV_INTER_BLOCK / AIC_INTER_BLOCK / AIV_INTER_SUBBLOCK), so our routed boundaries start at 11. The ids are laid
// out by borrowability so the two group boundaries can share one bank: routed 11..15, shared-expert branch 16..19,
// and 20..31 stay free. The bank lends the drained/idle ids (13, 14/15, 17/18/19, 20..31) back to the
// dispatch -> GMM1 and GMM2 -> Combine stripes; see dfc_flag_bank_design.md.
//
//   Dispatch -> GMM1 : one workspace counter per plan group (expert entry) in params.ptrWorkspace. Every AIV lane
//                      adds 1 once its own MTE3 copies for that group are queued, so the AIC waits for aivNum adds
//                      before that group's MMAD. No grid barrier and no 0x2 channel: a lane never idles waiting for
//                      the slowest peer's slice, and the AIV is never throttled by how far GMM1 has consumed.
//                      On flag-bank paths, every pull lane waits on the counter and releases the group's bank
//                      stripe after DFC_DISPATCH_RELAY_LOOKAHEAD groups. MX chunk pulls and W4A8 keep their waits.
//   GMM1 -> SwiGLU   : AIC retired C1 for one epilogue half; AIV waits before activating that half. Two per launch.
//   SwiGLU -> GMM2   : AIV retired the activated rows of one half; AIC waits before GMM2 reads them. Two per launch.
//   GMM2 -> Combine  : AIC retired one group's C2; AIV waits before combining those rows. Per group, on one of two
//                      channels: MX prefill (including Combine Relay) and W2 offload publish per-AIC workspace
//                      progress slots. On 3510, INT8 and per-core MX8 recycle mode-4 credits every five nonempty
//                      groups. W4A8 and 2201 use the reverse-ack bank stripes below when not using GM.
//
// The two per-half boundaries fire a fixed two times per launch, so they take a plain id and never need an ack. The
// For the reverse-ack channels, the consumer acks on the reverse ID every DFC_FLAG_REVERSE_DEPTH rounds and the
// producer's hardware counter restarts (the CANN GMM MAX_REVERSE_DEPTH pattern). Sets and waits must match 1:1.
// 3510 INT8 and MX8 use mode-4 lanes (DFC_MODE4_LANE_IDS below) for hardware group notifications.
constexpr uint16_t DFC_DISPATCH_START_FLAG_ID = 11;  // AIV published the launch stamp -> AIC GMM1 may start
constexpr uint16_t DFC_GMM1_SWIGLU_FLAG_ID = 12;    // AIC GMM1 half retired -> AIV SwiGLU
constexpr uint16_t DFC_SWIGLU_GMM2_FLAG_ID = 13;    // AIV SwiGLU half retired -> AIC GMM2
constexpr uint16_t DFC_GMM2_COMBINE_FLAG_ID = 14;   // AIC GMM2 group retired -> AIV combine (bank stripe 0)
constexpr uint16_t DFC_GMM2_COMBINE_RV_FLAG_ID = 15;

// Shared-expert branch (approach B): independent of the balance plan, released early by its own flag.
constexpr uint16_t DFC_SHARED_QUANT_FLAG_ID = 18;    // shared x quant done -> shared GMM1
constexpr uint16_t DFC_SHARED_QUANT_RV_FLAG_ID = 19;
constexpr uint16_t DFC_SHARED_GMM1_SWIGLU_FLAG_ID = 17;  // shared GMM1 done -> shared SwiGLU
constexpr uint16_t DFC_SHARED_SWIGLU_GMM2_FLAG_ID = 16;  // shared SwiGLU done -> shared GMM2

// Reverse-ack depth: the hardware counter behind one id takes at most 15 consecutive sets.
constexpr uint16_t DFC_FLAG_REVERSE_DEPTH = 15;

// ===== DFC flag bank =====
// Both group boundaries walk a stripe table of (dataId, ackId) pairs built from the drained/idle ids. Producer and
// consumer call the same accessor with the same stripe (the group index), so the mapping cannot drift between them.
// combine (GMM2 -> Combine): 9 pairs over {13..15, 17..31}; 16 stays with the shared SwiGLU -> GMM2 boundary.
constexpr uint32_t DFC_COMBINE_BANK_PAIRS = 9;
constexpr uint16_t DFC_COMBINE_BANK_IDS[DFC_COMBINE_BANK_PAIRS][2] = {
    {14, 15}, {17, 13}, {18, 19}, {20, 21}, {22, 23},
    {24, 25}, {26, 27}, {28, 29}, {30, 31},
};
// dispatch (dispatch -> GMM1), shared expert on: 7 pairs over {14, 15, 20..31}.
constexpr uint32_t DFC_DISPATCH_BANK_PAIRS_ON = 7;
constexpr uint16_t DFC_DISPATCH_BANK_IDS_ON[DFC_DISPATCH_BANK_PAIRS_ON][2] = {
    {14, 15}, {20, 21}, {22, 23}, {24, 25}, {26, 27}, {28, 29}, {30, 31},
};
// dispatch, shared expert off: 9 pairs over the contiguous 14..31 window, (14 + 2i, 15 + 2i).
constexpr uint32_t DFC_DISPATCH_BANK_PAIRS_OFF = 9;
constexpr uint16_t DFC_DISPATCH_BANK_IDS_OFF[DFC_DISPATCH_BANK_PAIRS_OFF][2] = {
    {14, 15}, {16, 17}, {18, 19}, {20, 21}, {22, 23},
    {24, 25}, {26, 27}, {28, 29}, {30, 31},
};

#if defined(CATLASS_ARCH) && CATLASS_ARCH == 3510
// Mode-4 lanes used by DFC stage notifications. IDs 1/17 are taken by DataCopy(GM->L1), 8/24 by the W4A8 catlass
// block sync, and 14/30 by the Combine ACK. The two directions have independent counters on the AIC/AIV.
constexpr uint16_t DFC_MODE4_LANE_IDS[] = {0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13};
constexpr uint32_t DFC_MODE4_LANE_COUNT = sizeof(DFC_MODE4_LANE_IDS) / sizeof(DFC_MODE4_LANE_IDS[0]);
constexpr uint32_t DFC_COMBINE_CREDITS = DFC_FLAG_REVERSE_DEPTH - 1;
constexpr uint32_t DFC_COMBINE_ACK_INTERVAL = 5;
static_assert(DFC_COMBINE_ACK_INTERVAL > 0 && DFC_COMBINE_ACK_INTERVAL <= DFC_COMBINE_CREDITS);
#endif

// Relay notify lag L: a lane finishes pulling group g first and only notifies (g - L) afterwards, so the global
// DispatchReady check already holds and no lane spins at a group boundary. L only shapes latency, never correctness.
constexpr uint32_t DFC_DISPATCH_RELAY_LOOKAHEAD = 4;

// stripe -> (dataId, ackId): the only place a stripe index turns into hardware ids.
template <uint32_t PAIRS>
__aicore__ inline void DfcBankPair(const uint16_t (&table)[PAIRS][2], uint32_t stripe, uint16_t &dataId,
                                   uint16_t &ackId)
{
    const uint32_t slot = stripe % PAIRS;
    dataId = table[slot][0];
    ackId = table[slot][1];
}

// SwiGLU chunks per launch: GMM1 releases one per row quantile, so the last gate only holds a 1/N slice of the work.
// The count is even, which keeps chunk N/2 exactly on the row median that gates GMM2.
constexpr uint32_t DFC_SWIGLU_CHUNKS = 4;

// Two hardware semantics behind the reverse-ack scheme could only be confirmed empirically, so hold them as
// invariants and re-verify both ends of a channel whenever it changes:
//   1. an AIC set broadcast reaches both AIV subblocks of the block, so one set releases both subblock waits;
//   2. the two subblock sets (and the two subblock acks) jointly form one pairing - a round counts only once both
//      subblocks have set it, and an ack only once both have acked.
// The liveness rule that follows has already cost one debug cycle (w4a8): an ack consumer must never sit behind AIV
// work that needs the AIC to make further progress. The GMM2->Combine ack used to be issued only in Combine, which
// runs after the w4a8 w2 slab prologue; that prologue waits on the AIC's per-group GMM2 rounds, so the AIC parked on
// its 15th set and starved the pipeline its own ack depended on. Retiring the rounds inside the prologue loop fixed
// it. If a TU ever grows a new AIC-dependent stage between SwiGLU and Combine, retire its rounds before that stage,
// not after it. The slot channel has no ack, so its producer can run far ahead in MX prefill and W2 offload.

#endif
