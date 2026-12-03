
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
// One MiB in bytes.
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;

// Float slots per rank in the soft-flag buffer.
constexpr static int32_t FLAGSTRIDE = 16;

// Per-core UB status-slot stride in elements.
constexpr static int32_t UB_ALIGN = 32;

// Decode uses mode 0x2 flags for phase handoffs. AIV dispatch relays forward each ready group to the bank,
// and AIC publishes to the combine bank after each C2 group retires. Prefill polls the GM workspace instead.
// Reverse channels reuse the same flag pair after the consumer acknowledges DFC_FLAG_REVERSE_DEPTH rounds.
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
// dispatch (dispatch -> GMM1), shared expert on: 7 pairs over {14, 15, 19, 20..31}; 19 is the spare id.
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
// not after it. Prefill uses GM progress slots, so its producer can retire rounds independently.

#endif
