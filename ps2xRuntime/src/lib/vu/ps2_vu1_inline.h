#ifndef PS2_VU1_INLINE_H
#define PS2_VU1_INLINE_H

// The parts of the VU1 interpreter that run every pair, inlined into
// ps2_vu1_core.cpp and into microprograms translated ahead of time
// (ps2_vu1_aot.cpp), which share stepPair so they cannot drift apart.

#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_address.h"
#include "ps2_vu1_detail.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <ps2_log.h>

#if defined(_MSC_VER)
#include <intrin.h>
#define VU_FORCE_INLINE __forceinline
#define VU_LAMBDA_INLINE
#define VU_NOINLINE __declspec(noinline)
#elif defined(USE_SSE2NEON)
#include "sse2neon.h"
#define VU_FORCE_INLINE inline __attribute__((always_inline))
#define VU_LAMBDA_INLINE __attribute__((always_inline))
#define VU_NOINLINE __attribute__((noinline))
#else
#include <smmintrin.h>
#define VU_FORCE_INLINE inline __attribute__((always_inline))
#define VU_LAMBDA_INLINE __attribute__((always_inline))
#define VU_NOINLINE __attribute__((noinline))
#endif

namespace
{
    // movemask numbers x as bit 0; DEST and the MAC nibbles number it as bit 3.
    constexpr uint8_t kReverseLanes[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

    alignas(16) constexpr uint32_t kLaneSelect[16][4] = {
#define VU_LANES(m) {((m) & 1) ? ~0u : 0u, ((m) & 2) ? ~0u : 0u, ((m) & 4) ? ~0u : 0u, ((m) & 8) ? ~0u : 0u}
        VU_LANES(0), VU_LANES(1), VU_LANES(2), VU_LANES(3),
        VU_LANES(4), VU_LANES(5), VU_LANES(6), VU_LANES(7),
        VU_LANES(8), VU_LANES(9), VU_LANES(10), VU_LANES(11),
        VU_LANES(12), VU_LANES(13), VU_LANES(14), VU_LANES(15),
#undef VU_LANES
    };

    VU_FORCE_INLINE int laneBits(__m128i mask)
    {
        return _mm_movemask_ps(_mm_castsi128_ps(mask));
    }

    // normalizeOperand on four lanes.
    VU_FORCE_INLINE __m128 normalizeLanes(__m128 value)
    {
        const __m128i bits = _mm_castps_si128(value);
        const __m128i exponentMask = _mm_set1_epi32(0x7F800000);
        const __m128i exponent = _mm_and_si128(bits, exponentMask);
        const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        __m128i out = _mm_blendv_epi8(bits, sign, _mm_cmpeq_epi32(exponent, _mm_setzero_si128()));
        out = _mm_blendv_epi8(out, _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF)),
                              _mm_cmpeq_epi32(exponent, exponentMask));
        return _mm_castsi128_ps(out);
    }

    // Lanes holding a normal value strictly between the given magnitudes.
    VU_FORCE_INLINE int lanesInRange(__m128i magnitude, int32_t above, int32_t below)
    {
        return laneBits(_mm_and_si128(_mm_cmpgt_epi32(magnitude, _mm_set1_epi32(above)),
                                      _mm_cmpgt_epi32(_mm_set1_epi32(below), magnitude)));
    }

    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }

    // Claims the lowest free slot of an N-entry pipeline; -1 when full.
    template <uint32_t N>
    int claimSlot(uint32_t &mask)
    {
        const uint32_t freeSlots = ~mask & ((1u << N) - 1u);
        if (freeSlots == 0u)
            return -1;
        const int slot = std::countr_zero(freeSlots);
        mask |= 1u << slot;
        return slot;
    }

    // What an FMAC upper instruction computes per lane, from its normalized
    // operands: A is VS (VS crossed for OPMULA/OPMSUB), B the broadcast lane,
    // Q, I, VT, or VT crossed. Mirrors calculateFmacExactResult.
    enum class FmacOp : uint8_t
    {
        None,
        Add,      // A + B
        Sub,      // A - B
        Mul,      // A * B
        MAdd,     // ACC + A * B
        MSub,     // ACC - A * B
        OuterMul, // A * B, w = 0 (OPMULA)
        OuterMSub // ACC - A * B, w = 0 (OPMSUB)
    };

    enum class FmacSource : uint8_t
    {
        Broadcast,
        Q,
        I,
        Full,
        Cross,
    };

    struct FmacDecode
    {
        FmacOp op = FmacOp::None;
        FmacSource source = FmacSource::Full;
        uint8_t broadcast = 0;
    };

    inline FmacDecode decodeFmac(uint32_t upper)
    {
        const uint32_t op = upper & 0x3Fu;
        const bool special = op >= 0x3Cu;
        const uint32_t code = special ? ((upper & 3u) | ((upper >> 4) & 0x7Cu)) : op;
        const uint8_t bc = static_cast<uint8_t>(code & 3u);
        if (code <= 0x03u)
            return {FmacOp::Add, FmacSource::Broadcast, bc};
        if (code <= 0x07u)
            return {FmacOp::Sub, FmacSource::Broadcast, bc};
        if (code <= 0x0Bu)
            return {FmacOp::MAdd, FmacSource::Broadcast, bc};
        if (code <= 0x0Fu)
            return {FmacOp::MSub, FmacSource::Broadcast, bc};
        if (code >= 0x18u && code <= 0x1Bu)
            return {FmacOp::Mul, FmacSource::Broadcast, bc};
        switch (code)
        {
        case 0x1Cu: return {FmacOp::Mul, FmacSource::Q};
        case 0x1Eu: return {FmacOp::Mul, FmacSource::I};
        case 0x20u: return {FmacOp::Add, FmacSource::Q};
        case 0x21u: return {FmacOp::MAdd, FmacSource::Q};
        case 0x22u: return {FmacOp::Add, FmacSource::I};
        case 0x23u: return {FmacOp::MAdd, FmacSource::I};
        case 0x24u: return {FmacOp::Sub, FmacSource::Q};
        case 0x25u: return {FmacOp::MSub, FmacSource::Q};
        case 0x26u: return {FmacOp::Sub, FmacSource::I};
        case 0x27u: return {FmacOp::MSub, FmacSource::I};
        case 0x28u: return {FmacOp::Add, FmacSource::Full};
        case 0x29u: return {FmacOp::MAdd, FmacSource::Full};
        case 0x2Au: return {FmacOp::Mul, FmacSource::Full};
        case 0x2Cu: return {FmacOp::Sub, FmacSource::Full};
        case 0x2Du: return {FmacOp::MSub, FmacSource::Full};
        case 0x2Eu: return {special ? FmacOp::OuterMul : FmacOp::OuterMSub, FmacSource::Cross};
        default: return {};
        }
    }

    constexpr bool isProductSum(FmacOp op)
    {
        return op == FmacOp::MAdd || op == FmacOp::MSub || op == FmacOp::OuterMSub;
    }

    // Decoded upper operation. FMAC kinds are operation * 5 + source.
    namespace UpperKind
    {
        constexpr uint8_t Generic = 0;
        constexpr uint8_t Nop = 1;
        constexpr uint8_t MaxBroadcast = 2;
        constexpr uint8_t MaxI = 3;
        constexpr uint8_t Max = 4;
        constexpr uint8_t MiniBroadcast = 5;
        constexpr uint8_t MiniI = 6;
        constexpr uint8_t Mini = 7;
        constexpr uint8_t Abs = 8;
        constexpr uint8_t IntToFloat = 9;
        constexpr uint8_t FloatToInt = 10;
        constexpr uint8_t Clip = 11;
        constexpr uint8_t Fmac = 16;
        constexpr uint8_t WritesAcc = 64;
        constexpr uint8_t Reserved = 0xFFu;

        constexpr uint8_t fmac(FmacOp op, FmacSource source, bool acc)
        {
            return static_cast<uint8_t>(Fmac + (static_cast<uint8_t>(op) - 1u) * 5u + static_cast<uint8_t>(source) +
                                        (acc ? WritesAcc : 0u));
        }
    }

    namespace LowerKind
    {
        constexpr uint8_t Generic = 0;
        constexpr uint8_t Nop = 1;
        constexpr uint8_t Lq = 2;
        constexpr uint8_t Sq = 3;
        constexpr uint8_t Lqi = 4;
        constexpr uint8_t Sqi = 5;
        constexpr uint8_t Ilw = 6;
        constexpr uint8_t Isw = 7;
        constexpr uint8_t AddImmediate = 8;
        constexpr uint8_t Iadd = 9;
        constexpr uint8_t Iand = 10;
        constexpr uint8_t Ior = 11;
        constexpr uint8_t Move = 12;
        constexpr uint8_t Mr32 = 13;
        constexpr uint8_t Mtir = 14;
        constexpr uint8_t Branch = 15;
        constexpr uint8_t BranchEqual = 16;
        constexpr uint8_t BranchNotEqual = 17;
        constexpr uint8_t ClipAnd = 18;
        constexpr uint8_t Reserved = 0xFFu;
    }

    // Scale of ITOF/FTOI 0, 4, 12 and 15.
    constexpr float kFixedScale[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
    constexpr float kFixedInverse[4] = {1.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 32768.0f};

    alignas(16) constexpr uint8_t kBroadcastLane[4][16] = {
        {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
        {4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7},
        {8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11},
        {12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15},
    };

    VU_FORCE_INLINE __m128 broadcastLane(__m128 value, uint32_t lane)
    {
        return _mm_castsi128_ps(_mm_shuffle_epi8(
            _mm_castps_si128(value), _mm_load_si128(reinterpret_cast<const __m128i *>(kBroadcastLane[lane]))));
    }

    VU_FORCE_INLINE void writeLanes(float *destination, __m128 value, uint32_t lanes)
    {
        const __m128 select = _mm_load_ps(reinterpret_cast<const float *>(kLaneSelect[lanes]));
        _mm_storeu_ps(destination, _mm_blendv_ps(_mm_loadu_ps(destination), value, select));
    }

    inline int nextSlot(uint32_t &bits)
    {
        const int slot = std::countr_zero(bits);
        bits &= bits - 1u;
        return slot;
    }
}

VU_FORCE_INLINE VU1Interpreter::FlagPipelineEntry *VU1Interpreter::pushFlags()
{
    if (m_flagCount == kMaxFlagEntries) [[unlikely]]
    {
        commitFlags();
        if (m_flagCount == kMaxFlagEntries)
            return nullptr;
    }
    FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + m_flagCount++) % kMaxFlagEntries];
    entry = {};
    entry.issueCycle = m_cycle;
    entry.readyCycle = m_cycle + kFmacLatency;
    return &entry;
}

VU_FORCE_INLINE void VU1Interpreter::commitFlags()
{
    while (m_flagCount != 0u)
    {
        const FlagPipelineEntry &entry = m_flagPipeline[m_flagHead];
        if (entry.readyCycle > m_cycle)
            return;
        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        if (entry.writesClip)
            m_state.clip = entry.clip;
        m_flagHead = (m_flagHead + 1u) % kMaxFlagEntries;
        --m_flagCount;
    }
}

// The common FMAC case: every destination lane's float result is already the
// exact one after clamping, so its flags follow from sign and zero alone.
// Anything near a range limit, or a cancellation to zero, takes applyFmacDest.
template <uint8_t Kind, bool ElideFlags>
VU_FORCE_INLINE void VU1Interpreter::execFmac(const UpperInstruction &upper, uint32_t instruction)
{
    constexpr uint8_t index = (Kind & ~UpperKind::WritesAcc) - UpperKind::Fmac;
    constexpr bool writesAcc = (Kind & UpperKind::WritesAcc) != 0u;
    constexpr FmacOp op = static_cast<FmacOp>(index / 5u + 1u);
    constexpr FmacSource source = static_cast<FmacSource>(index % 5u);
    constexpr bool outer = source == FmacSource::Cross;

    const __m128 vs = normalizeLanes(_mm_loadu_ps(m_state.vf[upper.fs]));
    const __m128 vt = normalizeLanes(_mm_loadu_ps(m_state.vf[upper.ft]));
    __m128 a = vs;
    __m128 b = vt;
    float scalar = 0.0f;
    if constexpr (source == FmacSource::Broadcast)
    {
        b = broadcastLane(vt, upper.broadcast);
    }
    else if constexpr (source == FmacSource::Q || source == FmacSource::I)
    {
        scalar = normalizeOperand(source == FmacSource::Q ? m_state.q : m_state.i);
        b = _mm_set1_ps(scalar);
    }
    else if constexpr (outer)
    {
        a = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1));
        b = _mm_shuffle_ps(vt, vt, _MM_SHUFFLE(3, 1, 0, 2));
    }

    constexpr int32_t kBelowNormal = 0x007FFFFF;
    constexpr int32_t kFloatMax = 0x7F7FFFFF;
    const __m128i signMask = _mm_set1_epi32(static_cast<int>(0x80000000u));
    const __m128i none = _mm_setzero_si128();

    __m128 acc = _mm_setzero_ps();
    __m128 result;
    int exactLanes = 0xF;
    int exactZero = 0;
    uint32_t productSticky = 0u;
    constexpr bool adds = op == FmacOp::Add || op == FmacOp::Sub;
    constexpr bool sum = isProductSum(op);

    if (op == FmacOp::Add)
    {
        result = _mm_add_ps(a, b);
    }
    else if (op == FmacOp::Sub)
    {
        result = _mm_sub_ps(a, b);
    }
    else
    {
        const __m128 product = _mm_mul_ps(a, b);
        const __m128i productMagnitude = _mm_andnot_si128(signMask, _mm_castps_si128(product));
        // A zero product is exact only when an operand is zero.
        exactZero = _mm_movemask_ps(_mm_or_ps(_mm_cmpeq_ps(a, _mm_setzero_ps()),
                                              _mm_cmpeq_ps(b, _mm_setzero_ps())));
        if (sum)
        {
            exactLanes = lanesInRange(productMagnitude, kBelowNormal, kFloatMax) | exactZero;
            if ((exactZero & upper.lanes) != 0)
                productSticky |= 0x1u;
            if ((_mm_movemask_ps(product) & upper.lanes) != 0)
                productSticky |= 0x2u;

            acc = normalizeLanes(_mm_loadu_ps(m_state.acc));
            result = op == FmacOp::MAdd ? _mm_add_ps(acc, product) : _mm_sub_ps(acc, product);
        }
        else
        {
            result = product;
        }
        if (outer)
        {
            result = _mm_and_ps(result, _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0)));
        }
    }

    const __m128i magnitude = _mm_andnot_si128(signMask, _mm_castps_si128(result));
    const int zero = laneBits(_mm_cmpeq_epi32(magnitude, none));
    int safe;
    if (adds)
    {
        safe = lanesInRange(magnitude, kBelowNormal, kFloatMax) | zero;
    }
    else
    {
        // A product sum rounds twice. Between 2^-100 and 2^100 that can move
        // neither its sign nor its range.
        safe = sum ? lanesInRange(magnitude, 0x0D800000, 0x71800000)
                   : lanesInRange(magnitude, kBelowNormal, kFloatMax);
        safe |= zero & exactZero;
        if (outer)
            safe |= 0x8;
        safe &= exactLanes;
    }

    float *const destination = writesAcc ? m_state.acc : m_state.vf[upper.destination];
    if ((safe & upper.lanes) != upper.lanes) [[unlikely]]
    {
        float vsLanes[4], vtLanes[4], accLanes[4], resultLanes[4];
        _mm_storeu_ps(vsLanes, vs);
        _mm_storeu_ps(vtLanes, vt);
        _mm_storeu_ps(accLanes, acc);
        _mm_storeu_ps(resultLanes, result);
        m_currentUpperInstruction = instruction;
        m_fmacVs = vsLanes;
        m_fmacVt = vtLanes;
        m_fmacAcc = accLanes;
        m_fmacQ = m_fmacI = scalar;
        if (writesAcc)
            applyFmacDestAcc(resultLanes, DEST(instruction));
        else
            applyFmacDest(destination, resultLanes, DEST(instruction));
        return;
    }
    if (upper.lanes == 0u)
        return;

    const int zeroLanes = zero & upper.lanes;
    const int negativeLanes = _mm_movemask_ps(result) & upper.lanes;
    const uint32_t status = (zeroLanes != 0 ? 0x1u : 0u) | (negativeLanes != 0 ? 0x2u : 0u);
    if constexpr (ElideFlags)
    {
        // A later FMAC replaces this MAC and status before anything can read
        // them (the translator's analysis); only the sticky bits remain.
        m_pendingSticky |= status | productSticky;
    }
    else
    {
        FlagPipelineEntry *const flags = pushFlags();
        if (!flags) [[unlikely]]
        {
            reportReservedInstruction(true, 0xFFFFFFFFu);
        }
        else
        {
            flags->mac = kReverseLanes[zeroLanes] | (static_cast<uint32_t>(kReverseLanes[negativeLanes]) << 4);
            flags->status = status;
            flags->extraSticky = productSticky | takePendingSticky();
            flags->writesMac = true;
            flags->writesStatus = true;
        }
    }

    writeLanes(destination, result, upper.lanes);
}

template <bool ElideFlags>
VU_FORCE_INLINE void VU1Interpreter::execUpperDecoded(const DecodedInstructionPair &decoded)
{
    const UpperInstruction &op = decoded.upperOp;
    float *const destination = m_state.vf[op.destination];
    const auto vs = [&]() VU_LAMBDA_INLINE { return normalizeLanes(_mm_loadu_ps(m_state.vf[op.fs])); };
    const auto vt = [&]() VU_LAMBDA_INLINE { return normalizeLanes(_mm_loadu_ps(m_state.vf[op.ft])); };

    switch (op.kind)
    {
    case UpperKind::Nop:
        return;
#define VU_FMAC(operation, source)                                                      \
    case UpperKind::fmac(FmacOp::operation, FmacSource::source, false):                 \
        execFmac<UpperKind::fmac(FmacOp::operation, FmacSource::source, false), ElideFlags>(op, decoded.upper); \
        return;                                                                         \
    case UpperKind::fmac(FmacOp::operation, FmacSource::source, true):                  \
        execFmac<UpperKind::fmac(FmacOp::operation, FmacSource::source, true), ElideFlags>(op, decoded.upper); \
        return;
#define VU_FMAC_SOURCES(operation) \
    VU_FMAC(operation, Broadcast)  \
    VU_FMAC(operation, Q)          \
    VU_FMAC(operation, I)          \
    VU_FMAC(operation, Full)
        VU_FMAC_SOURCES(Add)
        VU_FMAC_SOURCES(Sub)
        VU_FMAC_SOURCES(Mul)
        VU_FMAC_SOURCES(MAdd)
        VU_FMAC_SOURCES(MSub)
        VU_FMAC(OuterMul, Cross)
        VU_FMAC(OuterMSub, Cross)
#undef VU_FMAC_SOURCES
#undef VU_FMAC
    // MAXPS and MINPS return the second operand unless the comparison holds,
    // which is exactly (a > b ? a : b) and (a < b ? a : b).
    case UpperKind::MaxBroadcast:
        writeLanes(destination, _mm_max_ps(vs(), broadcastLane(vt(), op.broadcast)), op.lanes);
        return;
    case UpperKind::MaxI:
        writeLanes(destination, _mm_max_ps(vs(), _mm_set1_ps(normalizeOperand(m_state.i))), op.lanes);
        return;
    case UpperKind::Max:
        writeLanes(destination, _mm_max_ps(vs(), vt()), op.lanes);
        return;
    case UpperKind::MiniBroadcast:
        writeLanes(destination, _mm_min_ps(vs(), broadcastLane(vt(), op.broadcast)), op.lanes);
        return;
    case UpperKind::MiniI:
        writeLanes(destination, _mm_min_ps(vs(), _mm_set1_ps(normalizeOperand(m_state.i))), op.lanes);
        return;
    case UpperKind::Mini:
        writeLanes(destination, _mm_min_ps(vs(), vt()), op.lanes);
        return;
    case UpperKind::Abs:
        writeLanes(destination, _mm_andnot_ps(_mm_set1_ps(-0.0f), vs()), op.lanes);
        return;
    case UpperKind::IntToFloat:
        writeLanes(destination,
                   _mm_mul_ps(_mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m_state.vf[op.fs]))),
                              _mm_set1_ps(kFixedInverse[op.broadcast])),
                   op.lanes);
        return;
    case UpperKind::FloatToInt:
    {
        const __m128 scaled = _mm_mul_ps(vs(), _mm_set1_ps(kFixedScale[op.broadcast]));
        const __m128i tooLarge = _mm_cmpgt_epi32(_mm_castps_si128(scaled), _mm_set1_epi32(0x4EFFFFFF));
        writeLanes(destination, _mm_castsi128_ps(_mm_xor_si128(_mm_cvttps_epi32(scaled), tooLarge)), op.lanes);
        return;
    }
    case UpperKind::Clip:
    {
        uint32_t w = 0u;
        std::memcpy(&w, &m_state.vf[op.ft][3], sizeof(w));
        const __m128i limit = _mm_set1_epi32(
            (w & 0x7F800000u) != 0u ? static_cast<int32_t>(w & 0x7FFFFFFFu) : 0x007FFFFF);
        const __m128i value = _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_state.vf[op.fs]));
        const int positive = laneBits(_mm_cmpgt_epi32(value, limit));
        const int negative = laneBits(_mm_cmpgt_epi32(
            _mm_xor_si128(value, _mm_set1_epi32(static_cast<int>(0x80000000u))), limit));
        queueClip(static_cast<uint32_t>((positive & 1) | ((negative & 1) << 1) |
                                        ((positive & 2) << 1) | ((negative & 2) << 2) |
                                        ((positive & 4) << 2) | ((negative & 4) << 3)));
        return;
    }
    default:
        execUpper(decoded.upper);
        return;
    }
}

VU_FORCE_INLINE void VU1Interpreter::execLowerDecoded(const DecodedInstructionPair &decoded, uint8_t *vuData,
                                                       uint32_t dataSize, GS &gs, PS2Memory *memory)
{
    const LowerInstruction &op = decoded.lowerOp;
    // Data memory is 4 or 16 KiB, so a masked qword address is always in range.
    const uint32_t addressMask = dataSize - 1u;
    const auto relativeAddress = [&]() VU_LAMBDA_INLINE
    {
        return (static_cast<uint32_t>(m_state.vi[op.is] + op.immediate) * 16u) & addressMask;
    };
    const auto pointerAddress = [&]() VU_LAMBDA_INLINE
    {
        return (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[op.is])) * 16u) & addressMask;
    };
    const auto takeBranch = [&]() VU_LAMBDA_INLINE
    {
        m_state.branchPending = true;
        m_state.branchTarget = static_cast<uint32_t>(m_state.pc + 8 + op.immediate * 8) & microAddressMask();
        m_state.branchDelay = 1;
    };

    switch (op.kind)
    {
    case LowerKind::Nop:
        return;
    case LowerKind::Lq:
        writeLanes(m_state.vf[op.it],
                   _mm_loadu_ps(reinterpret_cast<const float *>(vuData + relativeAddress())), op.lanes);
        return;
    case LowerKind::Sq:
        writeLanes(reinterpret_cast<float *>(vuData + relativeAddress()), _mm_loadu_ps(m_state.vf[op.it]), op.lanes);
        return;
    case LowerKind::Lqi:
        writeLanes(m_state.vf[op.it],
                   _mm_loadu_ps(reinterpret_cast<const float *>(vuData + pointerAddress())), op.lanes);
        if (op.is != 0u)
            m_state.vi[op.is] = static_cast<int16_t>(m_state.vi[op.is] + 1);
        return;
    case LowerKind::Sqi:
        writeLanes(reinterpret_cast<float *>(vuData + pointerAddress()), _mm_loadu_ps(m_state.vf[op.it]), op.lanes);
        if (op.is != 0u)
            m_state.vi[op.is] = static_cast<int16_t>(m_state.vi[op.is] + 1);
        return;
    case LowerKind::Ilw:
    {
        uint32_t value = 0u;
        std::memcpy(&value, vuData + relativeAddress() + op.lanes * 4u, sizeof(value));
        m_state.vi[op.it] = static_cast<int16_t>(value);
        return;
    }
    case LowerKind::Isw:
        writeLanes(reinterpret_cast<float *>(vuData + relativeAddress()),
                   _mm_castsi128_ps(_mm_set1_epi32(static_cast<uint16_t>(m_state.vi[op.it]))), op.lanes);
        return;
    case LowerKind::AddImmediate:
        m_state.vi[op.it] = static_cast<int16_t>(m_state.vi[op.is] + op.immediate);
        return;
    case LowerKind::Iadd:
        m_state.vi[op.id] = static_cast<int16_t>(m_state.vi[op.is] + m_state.vi[op.it]);
        return;
    case LowerKind::Iand:
        m_state.vi[op.id] = m_state.vi[op.is] & m_state.vi[op.it];
        return;
    case LowerKind::Ior:
        m_state.vi[op.id] = m_state.vi[op.is] | m_state.vi[op.it];
        return;
    case LowerKind::Move:
        writeLanes(m_state.vf[op.it], _mm_loadu_ps(m_state.vf[op.is]), op.lanes);
        return;
    case LowerKind::Mr32:
    {
        const __m128 source = _mm_loadu_ps(m_state.vf[op.is]);
        writeLanes(m_state.vf[op.it],
                   _mm_shuffle_ps(source, source, _MM_SHUFFLE(0, 3, 2, 1)), op.lanes);
        return;
    }
    case LowerKind::Mtir:
    {
        uint32_t value = 0u;
        std::memcpy(&value, &m_state.vf[op.is][op.lanes], sizeof(value));
        m_state.vi[op.it] = static_cast<int16_t>(value);
        return;
    }
    case LowerKind::Branch:
        takeBranch();
        return;
    case LowerKind::BranchEqual:
        if (static_cast<int16_t>(readBranchVi(op.is)) == static_cast<int16_t>(readBranchVi(op.it)))
            takeBranch();
        return;
    case LowerKind::BranchNotEqual:
        if (static_cast<int16_t>(readBranchVi(op.is)) != static_cast<int16_t>(readBranchVi(op.it)))
            takeBranch();
        return;
    case LowerKind::ClipAnd:
        commitFlags();
        m_state.vi[1] = (m_state.clip & decoded.lower & 0xFFFFFFu) != 0u ? 1 : 0;
        return;
    default:
        const uint32_t primary = (decoded.lower >> 25) & 0x7Fu;
        if (primary >= 0x10u && primary <= 0x1Cu)
            commitFlags();
        execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
        return;
    }
}

VU_FORCE_INLINE void VU1Interpreter::commitReadyPipelines()
{
    if (m_cycle >= m_nextCommitCycle)
        commitDuePipelines();
}

VU_FORCE_INLINE void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    commitReadyPipelines();
    if (m_xgkick.active)
    {
        // PATH1 moves one qword every second cycle.
        if (m_xgkick.cycleCredit == 0u)
            m_xgkick.cycleCredit = 1u;
        else
            progressXgkick();
    }
}

VU_FORCE_INLINE uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    const __m128i reads = _mm_loadu_si128(reinterpret_cast<const __m128i *>(decoded.vfReads.data()));
    const __m128i issued =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_issuedVfAggregate.data()));
    const uint32_t viReads = decoded.viReads;

    uint64_t ready = m_cycle;
    if (!_mm_testz_si128(reads, issued) ||
        (viReads & m_issuedViAggregate) != 0u)
    {
        const __m128i newest =
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_issued.vf[0].data()));
        const __m128i middle =
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_issued.vf[1].data()));
        // Later pairs issue later, so the newest conflict is the one to wait for.
        uint64_t blocked = m_issued.readyCycle[2];
        if (!_mm_testz_si128(reads, middle) || (viReads & m_issued.vi[1]) != 0u)
            blocked = m_issued.readyCycle[1];
        if (!_mm_testz_si128(reads, newest) || (viReads & m_issued.vi[0]) != 0u)
            blocked = m_issued.readyCycle[0];
        ready = std::max(ready, blocked);
    }
    if (!decoded.lowerHas(DecodedInstructionPair::ResourceWaitMask))
        return ready;
    if (decoded.lowerHas(DecodedInstructionPair::LowerFdiv) && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerHas(DecodedInstructionPair::LowerEfu))
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerHas(DecodedInstructionPair::LowerWaitQ) && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerHas(DecodedInstructionPair::LowerWaitP))
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerHas(DecodedInstructionPair::LowerXgkick) && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

VU_FORCE_INLINE void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    // A faster write to the same VI supersedes a slow one still pending.
    const uint32_t keep = ~static_cast<uint32_t>(decoded.viWrites);
    const __m128i newest =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_issued.vf[0].data()));
    const __m128i middle =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_issued.vf[1].data()));
    const __m128i writes =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(decoded.vfWrites.data()));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_issued.vf[2].data()), middle);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_issued.vf[1].data()), newest);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_issued.vf[0].data()), writes);
    _mm_storeu_si128(
        reinterpret_cast<__m128i *>(m_issuedVfAggregate.data()),
        _mm_or_si128(_mm_or_si128(writes, newest), middle));
    m_issued.readyCycle[2] = m_issued.readyCycle[1];
    m_issued.readyCycle[1] = m_issued.readyCycle[0];
    m_issued.readyCycle[0] = m_cycle + kFmacLatency;
    m_issued.vi[2] = m_issued.vi[1] & keep;
    m_issued.vi[1] = m_issued.vi[0] & keep;
    m_issued.vi[0] = decoded.viSlowWrites;
    m_issuedViAggregate = m_issued.vi[0] | m_issued.vi[1] | m_issued.vi[2];
    m_writebackHorizon = std::max(m_writebackHorizon,
                                  m_cycle + decoded.maxWriteLatency);
}

// One pair of run(): wait for its operands, issue it, and advance the clock.
// Translated microprograms (VU1Interpreter::Aot) call it with a constant pair,
// so they do exactly what the interpreter does.
template <bool Tracing, bool Interlock, bool BranchViBackup, bool ElideFlags>
VU_FORCE_INLINE VU1Interpreter::PairStep VU1Interpreter::stepPair(
    const DecodedInstructionPair &decoded, uint8_t *vuData, uint32_t dataSize,
    GS &gs, PS2Memory *memory, uint32_t codeSize, uint64_t budgetEnd)
{
    bool programEnded = false;
    const bool upperReserved = decoded.upperOp.kind == UpperKind::Reserved;
    const bool lowerReserved = decoded.lowerOp.kind == LowerKind::Reserved;
    if (!decoded.isPlain() && (upperReserved || lowerReserved))
    {
        reportReservedInstruction(upperReserved,
                                  upperReserved ? decoded.upper : decoded.lower);
        return PairStep::Stop;
    }

    // Without Interlock the caller has proved calculatePairReadyCycle returns
    // m_cycle: no pipeline wait, and no pair that can be among the last three
    // issued writes, with the FMAC latency, anything this one reads.
    if constexpr (Interlock)
    {
        uint64_t readyCycle = calculatePairReadyCycle(decoded);
        while (readyCycle > m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                advanceTo(budgetEnd);
                break;
            }
            advanceTo(readyCycle);
            readyCycle = calculatePairReadyCycle(decoded);
        }
    }
    if (m_cycle >= budgetEnd)
        return PairStep::Stop;

    const uint8_t writtenVi = decoded.firstViWrite;
    const int32_t oldVi = writtenVi != 0u ? m_state.vi[writtenVi] : 0;

    if (decoded.isPlain()) [[likely]]
    {
        execUpperDecoded<ElideFlags>(decoded);
        execLowerDecoded(decoded, vuData, dataSize, gs, memory);
    }
    else if ((decoded.upper & 0x80000000u) != 0u)
    {
        execUpperDecoded<ElideFlags>(decoded);
        float immediate = 0.0f;
        std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
        m_state.i = normalizeOperand(immediate);
    }
    else
    {
        const uint8_t upperVfShadowReg = decoded.upperVfShadowReg();
        float oldVf[4]{};
        float upperVf[4]{};
        std::memcpy(oldVf,
                    m_state.vf[upperVfShadowReg],
                    sizeof(oldVf));
        execUpperDecoded<ElideFlags>(decoded);
        std::memcpy(upperVf,
                    m_state.vf[upperVfShadowReg],
                    sizeof(upperVf));
        std::memcpy(m_state.vf[upperVfShadowReg],
                    oldVf,
                    sizeof(oldVf));
        execLowerDecoded(decoded, vuData, dataSize, gs, memory);
        std::memcpy(m_state.vf[upperVfShadowReg],
                    upperVf,
                    sizeof(upperVf));
    }

    if constexpr (Tracing)
        traceIssuedPair(decoded, writtenVi);

    m_viBranchBackupValid = false;

    // VF, VI and ACC results are written back immediately: these
    // registers are interlocked, so calculatePairReadyCycle stalls every
    // reader until the result's latency has elapsed and an early value
    // can never be observed. (Flags, Q, P and stores are not interlocked
    // and keep their pipelines.)
    markPairWrites(decoded);
    // Without BranchViBackup the caller has proved the next pair issued (in
    // this run, or in a resume after a budget stop) is not a branch reading VI.
    if (BranchViBackup && writtenVi != 0u &&
        decoded.lowerHas(DecodedInstructionPair::DelaysNextBranchRead))
        recordViWriteForBranch(writtenVi, oldVi);

    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    m_state.vi[0] = 0;

    uint32_t nextPc = m_state.pc + 8u;
    if (nextPc >= codeSize)
        nextPc = 0u;
    m_state.pc = nextPc;

    if (m_state.branchPending)
    {
        if (m_state.branchDelay == 0u)
        {
            m_state.pc = m_state.branchTarget & microAddressMask();
            m_state.branchPending = false;
        }
        else
        {
            --m_state.branchDelay;
        }
    }

    if ((decoded.upper & 0x58000000u) == 0u &&
        !m_state.ebit && !m_state.haltAfterDelaySlot) [[likely]]
    {
        advanceOneCycle();
        return PairStep::Continue;
    }

    const bool dHalt = (decoded.upper & 0x10000000u) != 0u && m_state.dBitEnabled;
    const bool tHalt = (decoded.upper & 0x08000000u) != 0u && m_state.tBitEnabled;
    const bool haltBit = dHalt || tHalt;
    const bool haltBranch =
        haltBit && decoded.lowerHas(DecodedInstructionPair::LowerBranch);

    if (m_state.haltAfterDelaySlot)
    {
        m_state.stoppedByD = m_pendingHaltD;
        m_state.stoppedByT = m_pendingHaltT;
        programEnded = true;
    }
    else if (m_state.ebit)
        programEnded = true;
    else if (haltBit && !haltBranch)
    {
        m_state.stoppedByD = dHalt;
        m_state.stoppedByT = tHalt;
        programEnded = true;
    }
    else if ((decoded.upper & 0x40000000u) != 0u)
        m_state.ebit = true;
    else if (haltBranch)
    {
        m_state.haltAfterDelaySlot = true;
        m_pendingHaltD = dHalt;
        m_pendingHaltT = tHalt;
    }

    advanceOneCycle();
    return programEnded ? PairStep::Ended : PairStep::Continue;
}

// Ahead-of-time translated microprograms. A program is code relative to its
// entry (base): the game loads the same microprogram at many addresses, and
// VU branches are PC-relative. Its function dispatches on the pair at the PC
// and runs stepPair with each pair's constant decode, so it does exactly what
// the interpreter does; it returns Exit when the PC leaves its pairs.
struct VU1Interpreter::AotArgs
{
    uint8_t *vuData;
    uint32_t dataSize;
    GS *gs;
    PS2Memory *memory;
    uint64_t budgetEnd;
};

struct VU1Interpreter::AotProgram
{
    uint64_t entryWords;   // the pair at the entry, lower word first
    uint32_t pairCount;
    const uint16_t *pairs; // pair offsets from the entry, ascending
    const uint64_t *words; // their code
    PairStep (*run)(VU1Interpreter &vu, uint32_t base, const AotArgs &args);
};

#endif
