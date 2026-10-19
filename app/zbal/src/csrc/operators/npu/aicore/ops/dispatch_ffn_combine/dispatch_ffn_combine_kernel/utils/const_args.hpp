
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;
constexpr static int32_t NUMS_PER_FLAG = 16;
constexpr static int32_t CACHE_LINE = 512;
constexpr static int32_t RESET_VAL = 0xffff;
constexpr static int32_t FLAGSTRIDE = 16;
constexpr static int32_t UB_ALIGN = 32;
constexpr uint16_t CROSS_CORE_FLAG_MAX_SET_COUNT = 15;
// Combine catch-up id base on tag 0x2 (macro form: the bisheng -xasc front
// end rejects the equivalent inline free function from inside the kernel
// class). The catch-up rounds must not share ids with the GMM1 dispatch
// flags (0..ceil(epr/15)-1), the resident C2V/V2C handshake ids (9/10) or
// the GMM1-tail C2V notify segment (9..9+ceil(epr/15)-1), otherwise a fast
// core entering GMM2 satisfies a straggler's Gmm1WaitGroups wait. The base
// is pinned to 20: on 910B the ids just past the notify segment (11..14
// from an earlier 9+rounds formula) crash the device at the first launch,
// while 20 stays clear of every used segment (the notify segment tops out
// at 9+11-1=19 for rounds<=11). Grids whose rounds exceed 11 keep the
// legacy shared layout, which is verified green there (e512-p2, epr=256).
#define ZBAL_CATCHUP_ROUNDS(EPR) \
    ((static_cast<uint32_t>(EPR) + CROSS_CORE_FLAG_MAX_SET_COUNT - 1) / CROSS_CORE_FLAG_MAX_SET_COUNT)
#define ZBAL_CATCHUP_ID_BASE(EPR) ((ZBAL_CATCHUP_ROUNDS(EPR) <= 11) ? 20u : 0u)
#endif
