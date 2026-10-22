
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;
constexpr static int32_t NUMS_PER_FLAG = 16;
constexpr static int32_t CACHE_LINE = 512;
constexpr static int32_t RESET_VAL = 0xffff;
constexpr static int32_t FLAGSTRIDE = 16;
constexpr static int32_t UB_ALIGN = 32;
constexpr uint16_t CROSS_CORE_FLAG_MAX_SET_COUNT = 15;
// Catch-up id base on tag 0x2 (macro form: the bisheng -xasc front end
// rejects the equivalent inline free function from inside the kernel class).
// The catch-up segment must not share ids with the GMM1 dispatch flags
// (0..8 for epr <= 128), the resident C2V/V2C handshake ids (9/10) or the
// GMM1-tail C2V notify segment (9..17): a shared id lets a fast core
// entering GMM2 satisfy a straggler's Gmm1WaitGroups wait and the grid
// deadlocks. Pinned to 20: on 910B the ids just past the notify segment
// (11..14 from an earlier 9+rounds formula) crash the device at the first
// launch. Valid for expertPerRank <= 128 - the host entry rejects larger
// grids, where the 32 ids cannot hold both per-group segments.
#define ZBAL_CATCHUP_ID_BASE(EPR) 20u
#endif
