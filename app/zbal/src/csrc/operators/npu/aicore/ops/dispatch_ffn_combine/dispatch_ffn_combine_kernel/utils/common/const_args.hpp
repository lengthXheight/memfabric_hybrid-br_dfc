
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
// One MiB in bytes.
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;

// Float slots per rank in the soft-flag buffer.
constexpr static int32_t FLAGSTRIDE = 16;

// Per-core UB status-slot stride in elements.
constexpr static int32_t UB_ALIGN = 32;

// Tag 0x2 flag ids, one per pipeline stage boundary. Budget per tag: 0..7 FFTS, 8..10 catlass barriers
// (AIV_INTER_BLOCK / AIC_INTER_BLOCK / AIV_INTER_SUBBLOCK), so our routed boundaries start at 11. Routed fixed
// releases use 11..13 and the shared-expert branch uses 16..19. Dispatch->GMM1 borrows the idle IDs in its tables
// below. GMM2->Combine uses GM progress only; it neither allocates hardware IDs nor borrows the dispatch bank.
//
//   Dispatch -> GMM1 : one workspace counter per plan group (expert entry) in params.ptrWorkspace. Every AIV lane
//                      adds 1 once its own MTE3 copies for that group are queued, so the AIC waits for aivNum adds
//                      before that group's MMAD. No grid barrier and no 0x2 channel: a lane never idles waiting for
//                      the slowest peer's slice, and the AIV is never throttled by how far GMM1 has consumed.
//                      The AIC no longer polls this counter: every pull lane doubles as a relay (lagging by
//                      DFC_DISPATCH_RELAY_LOOKAHEAD groups) and releases the group's bank stripe, so the wait
//                      below sleeps on hardware.
//   GMM1 -> SwiGLU   : AIC retired C1 for one epilogue chunk; AIV waits before activating it. Up to four per launch;
//                      w2 offload uses per-AIC, per-chunk GM slots instead.
//   SwiGLU -> GMM2   : one hardware start release after the first half; GM counters protect every chunk's rows.
//                      W2 offload uses the GM counters for the start gate too.
//   GMM2 -> Combine  : every AIC publishes its retired group count in its own workspace slot after FIX drains.
//                      Every consumer waits for all AIC slots, including cores with no tile. All routes use this
//                      channel: no hardware ID, reverse ack or AIC-side cross-core barrier is needed.
//
// Routed fixed releases are bounded by the chunk count and need no ack. Dispatch bank stripes and shared-expert
// quant retain their reverse wrappers independently; hardware sets must match their consumers' waits.
constexpr uint16_t DFC_DISPATCH_START_FLAG_ID = 11;  // AIV published the launch stamp -> AIC GMM1 may start
constexpr uint16_t DFC_GMM1_SWIGLU_FLAG_ID = 12;    // AIC GMM1 chunk retired -> AIV SwiGLU
constexpr uint16_t DFC_SWIGLU_GMM2_FLAG_ID = 13;    // AIV SwiGLU half retired -> AIC GMM2

// Shared-expert branch (approach B): independent of the balance plan, released early by its own flag.
constexpr uint16_t DFC_SHARED_QUANT_FLAG_ID = 18;    // shared x quant done -> shared GMM1
constexpr uint16_t DFC_SHARED_QUANT_RV_FLAG_ID = 19;
constexpr uint16_t DFC_SHARED_GMM1_SWIGLU_FLAG_ID = 17;  // shared GMM1 done -> shared SwiGLU
constexpr uint16_t DFC_SHARED_SWIGLU_GMM2_FLAG_ID = 16;  // shared SwiGLU done -> shared GMM2

// Reverse-ack depth: the hardware counter behind one id takes at most 15 consecutive sets.
constexpr uint16_t DFC_FLAG_REVERSE_DEPTH = 15;

// ===== DFC flag bank =====
// Dispatch walks a stripe table of (dataId, ackId) pairs built from the idle ids. Producer and
// consumer call the same accessor with the same stripe (the group index), so the mapping cannot drift between them.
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
// An ack consumer must never sit behind work that needs the producer to make further progress. GMM2->Combine
// deliberately uses GM progress so its AIC producer cannot exhaust credits while AIV prepares W4A8 weights or
// copies W2. Keep the W4A8 prologue's group waits: its weight staging still needs the preceding GMM2 work retired.

#endif
