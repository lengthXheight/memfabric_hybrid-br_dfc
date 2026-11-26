
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
// One MiB in bytes.
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;

// Float slots per rank in the soft-flag buffer.
constexpr static int32_t FLAGSTRIDE = 16;

// Per-core UB status-slot stride in elements.
constexpr static int32_t UB_ALIGN = 32;

// Tag 0x2 flag ids, one per pipeline stage boundary. Budget per tag: 0..7 FFTS, 8..10 catlass barriers
// (AIV_INTER_BLOCK / AIC_INTER_BLOCK / AIV_INTER_SUBBLOCK), so our boundaries start at 11 and 12/17..31 stay free.
//
//   Dispatch -> GMM1 : one workspace counter per plan group (expert entry) in params.ptrWorkspace. Every AIV lane
//                      adds 1 once its own MTE3 copies for that group are queued, so the AIC waits for aivNum adds
//                      before that group's MMAD. No grid barrier and no 0x2 channel: a lane never idles waiting for
//                      the slowest peer's slice, and the AIV is never throttled by how far GMM1 has consumed.
//   GMM1 -> SwiGLU   : AIC retired C1 for one epilogue half; AIV waits before activating that half. Two per launch.
//   SwiGLU -> GMM2   : AIV retired the activated rows of one half; AIC waits before GMM2 reads them. Two per launch.
//   GMM2 -> Combine  : AIC retired one group's C2; AIV waits before combining those rows. Per group.
//
// The GMM2 -> Combine boundary reuses a single id pair: the consumer acks on the *_RV id every
// DFC_FLAG_REVERSE_DEPTH waits and the producer's hardware counter starts over (the CANN GMM MAX_REVERSE_DEPTH
// pattern), so one pair covers any group count. Its sets must stay 1:1 with the waits or the grid hangs. The two
// per-half boundaries fire a fixed two times per launch, so they take a plain id and never need an ack.
constexpr uint16_t DFC_DISPATCH_START_FLAG_ID = 11;  // AIV published the launch stamp -> AIC GMM1 may start
constexpr uint16_t DFC_GMM1_SWIGLU_FLAG_ID = 13;    // AIC GMM1 half retired -> AIV SwiGLU
constexpr uint16_t DFC_SWIGLU_GMM2_FLAG_ID = 14;    // AIV SwiGLU half retired -> AIC GMM2
constexpr uint16_t DFC_GMM2_COMBINE_FLAG_ID = 15;   // AIC GMM2 group retired -> AIV combine, per group
constexpr uint16_t DFC_GMM2_COMBINE_RV_FLAG_ID = 16;

// Reverse-ack depth: the hardware counter behind one id takes at most 15 consecutive sets.
constexpr uint16_t DFC_FLAG_REVERSE_DEPTH = 15;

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
// runs after the w4a8 w2 slab prologue; that prologue waits on the AIC's per-group GMM2 credits, so the AIC parked
// on its 15th set and starved the pipeline its own ack depended on. Retiring the rounds inside the prologue loop
// fixed it. If a TU ever grows a new AIC-dependent stage between SwiGLU and Combine, retire its rounds before that
// stage, not after it.

#endif
