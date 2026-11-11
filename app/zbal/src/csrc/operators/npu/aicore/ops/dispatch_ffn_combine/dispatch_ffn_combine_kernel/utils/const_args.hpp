
#ifndef CONST_ARGS_HPP
#define CONST_ARGS_HPP
// One MiB in bytes.
constexpr static uint64_t MB_SIZE = 1024 * 1024UL;

// Values packed per flag word.
constexpr static int32_t NUMS_PER_FLAG = 16;

// Cache line size in bytes.
constexpr static int32_t CACHE_LINE = 512;

// Flag counter reset value.
constexpr static int32_t RESET_VAL = 0xffff;

// Float slots per rank in the soft-flag buffer.
constexpr static int32_t FLAGSTRIDE = 16;

// Per-core UB status-slot stride in elements.
constexpr static int32_t UB_ALIGN = 32;

// Rounds that share one 0x2 flag id (hardware counter limit).
constexpr uint16_t CROSS_CORE_FLAG_MAX_SET_COUNT = 15;

// GMM1-done -> AIV SwiGLU (C2V) and SwiGLU-done -> GMM2 (V2C) flag ids.
constexpr uint16_t SYNCFLAGC2V = 9;
constexpr uint16_t SYNCFLAGV2C = 10;

// Catch-up id base on tag 0x2; must not alias the GMM1 (0..8), C2V/V2C (9/10)
// or notify (9..17) ids, else the grid deadlocks.
constexpr uint32_t ZBAL_CATCHUP_ID_BASE = 20u;

#endif
