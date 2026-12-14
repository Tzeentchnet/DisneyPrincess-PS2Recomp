#include "ps2_vu1_inline.h"

#include <ps2_log.h>

namespace
{
    constexpr uint32_t kTraceDisabled = std::numeric_limits<uint32_t>::max();

    uint32_t readTraceTarget(const char *environmentName)
    {
        const char *const value = std::getenv(environmentName);
        if (!value || *value == '\0')
            return kTraceDisabled;
        char *end = nullptr;
        const unsigned long target = std::strtoul(value, &end, 0);
        return end != value && *end == '\0' ? static_cast<uint32_t>(target) : kTraceDisabled;
    }

    const uint32_t g_traceStoreQword = readTraceTarget("PS2X_TRACE_VU_STORE_QWORD");
    const uint32_t g_traceVfRegister = readTraceTarget("PS2X_TRACE_VU_VF");
    const uint32_t g_traceViRegister = readTraceTarget("PS2X_TRACE_VU_VI");
}

namespace
{
    const bool g_vu1AotEnabled = []
    {
        const char *value = std::getenv("PS2X_VU1_AOT");
        return !(value && std::strcmp(value, "0") == 0);
    }();
}
void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    if (reg == 0u)
    {
        usage.writesVf0 = true;
        return;
    }
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    reset();
}




VU1XgkickDebugState VU1Interpreter::xgkickDebugState() const
{
    return {
        m_xgkick.active,
        m_xgkick.sourceAddress,
        m_xgkick.totalBytes,
        m_xgkick.copiedBytes,
        m_xgkick.currentTagEnd,
        m_xgkick.cycleCredit,
        m_xgkick.issueCycle,
        m_xgkick.currentTagEop
    };
}

void VU1Interpreter::resetScheduler()
{
    m_flagHead = 0;
    m_flagCount = 0;
    m_pendingSticky = 0;
    m_fdiv = {};
    m_efu = {};
    // The packet buffer is only read up to copiedBytes; clearing its 64 KiB
    // for each program and kick would cost more than most kicks.
    m_xgkick.active = false;
    m_xgkick.sourceAddress = 0;
    m_xgkick.totalBytes = 0;
    m_xgkick.copiedBytes = 0;
    m_xgkick.currentTagEnd = 0;
    m_xgkick.cycleCredit = 0;
    m_xgkick.issueCycle = 0;
    m_xgkick.currentTagEop = false;
    m_issued = {};
    m_issuedVfAggregate = {};
    m_issuedViAggregate = 0u;
    m_efuResourceReady = 0;
    m_nextCommitCycle = std::numeric_limits<uint64_t>::max();
    m_writebackHorizon = 0;
    m_efuMask = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

bool VU1Interpreter::canRestartAtPc() const
{
    return m_lastRunEnded && !pipelinesPending() && !m_state.branchPending &&
           !m_state.ebit && !m_state.haltAfterDelaySlot &&
           m_efuResourceReady <= m_cycle;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    m_lastRunEnded = true;
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4], uint32_t &productSticky)
{
    productSticky = 0u;
    const FmacDecode fmac = decodeFmac(m_currentUpperInstruction);
    const bool single = fmac.op == FmacOp::Add || fmac.op == FmacOp::Sub ||
                        fmac.op == FmacOp::Mul || fmac.op == FmacOp::OuterMul;
    const bool productSum = isProductSum(fmac.op);

    // Operands as calculateFmacExactResult derives them, from the values
    // execUpper already normalized.
    bool haveOperands = false;
    double a[4]{}, b[4]{}, acc[4]{};
    auto gatherOperands = [&]()
    {
        if (haveOperands)
            return;
        haveOperands = true;
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const bool cross = fmac.source == FmacSource::Cross;
        for (uint32_t lane = 0; lane < 4u; ++lane)
        {
            a[lane] = m_fmacVs[cross ? crossLeft[lane] : lane];
            if (productSum)
                acc[lane] = m_fmacAcc[lane];
        }
        switch (fmac.source)
        {
        case FmacSource::Broadcast:
            for (uint32_t lane = 0; lane < 4u; ++lane)
                b[lane] = m_fmacVt[fmac.broadcast];
            break;
        case FmacSource::Q:
            for (uint32_t lane = 0; lane < 4u; ++lane)
                b[lane] = m_fmacQ;
            break;
        case FmacSource::I:
            for (uint32_t lane = 0; lane < 4u; ++lane)
                b[lane] = m_fmacI;
            break;
        case FmacSource::Full:
            for (uint32_t lane = 0; lane < 4u; ++lane)
                b[lane] = m_fmacVt[lane];
            break;
        case FmacSource::Cross:
            for (uint32_t lane = 0; lane < 4u; ++lane)
                b[lane] = m_fmacVt[crossRight[lane]];
            break;
        }
    };

    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        if (productSum)
        {
            // Every product condition accumulates into the sticky flags (the
            // current flags come from the sum). A float product is exact in
            // double.
            gatherOperands();
            float ignored = 0.0f;
            productSticky |= normalizeFmacExactResult(ignored, a[component] * b[component]) & 0xFu;
        }

        // With a single rounding toward zero, a normal result below FLT_MAX
        // means the exact result is nonzero, same-signed and in range: the
        // exact check below would only report the sign and keep the value.
        if (single)
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &result[component], sizeof(bits));
            const uint32_t exponent = (bits >> 23) & 0xFFu;
            if (exponent != 0u && exponent != 0xFFu && (bits & 0x7FFFFFFFu) != 0x7F7FFFFFu)
            {
                laneFlags[component] = (bits & 0x80000000u) != 0u ? 0x2u : 0u;
                continue;
            }
            // Operands are zero or normal, so a sum or difference is a
            // multiple of the smallest denormal: one that rounds to zero is
            // exactly zero, signed by the same IEEE rule as the exact sum.
            if ((bits & 0x7FFFFFFFu) == 0u && (fmac.op == FmacOp::Add || fmac.op == FmacOp::Sub))
            {
                laneFlags[component] = (bits & 0x80000000u) != 0u ? 0x3u : 0x1u;
                continue;
            }
        }

        if (fmac.op == FmacOp::None)
        {
            uint32_t flags = 0u;
            result[component] = normalizeResult(result[component], flags);
            laneFlags[component] = static_cast<uint8_t>(flags);
            continue;
        }

        // The exact result in double classifies like the long double one: a
        // float product is exact in double, and zero, sign and FLT_MIN are
        // preserved by rounding toward zero. Only a sum that rounds to exactly
        // FLT_MAX may hide an overflow, so that case takes the long double.
        gatherOperands();
        const double product = a[component] * b[component];
        double exactResult = 0.0;
        switch (fmac.op)
        {
        case FmacOp::Add: exactResult = a[component] + b[component]; break;
        case FmacOp::Sub: exactResult = a[component] - b[component]; break;
        case FmacOp::Mul: exactResult = product; break;
        case FmacOp::MAdd: exactResult = acc[component] + product; break;
        case FmacOp::MSub: exactResult = acc[component] - product; break;
        case FmacOp::OuterMul: exactResult = component == 3u ? 0.0 : product; break;
        case FmacOp::OuterMSub: exactResult = component == 3u ? 0.0 : acc[component] - product; break;
        case FmacOp::None: break;
        }
        if (std::fabs(exactResult) == static_cast<double>(std::numeric_limits<float>::max()))
        {
            long double preciseResult = 0.0L;
            calculateFmacExactResult(component, preciseResult);
            laneFlags[component] = normalizeFmacExactResult(result[component], preciseResult);
        }
        else
        {
            laneFlags[component] = normalizeFmacExactResult(result[component], exactResult);
        }
    }
}

template <typename Real>
bool VU1Interpreter::calculateFmacExactResult(uint32_t component,
                                               Real &result) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu
                                ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu))
                                : 0xFFu;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    const auto operand = [this](float value)
    {
        return static_cast<Real>(normalizeOperand(value));
    };
    const auto vs = [&](uint32_t lane)
    {
        return operand(m_state.vf[fs][lane]);
    };
    const auto vt = [&](uint32_t lane)
    {
        return operand(m_state.vf[ft][lane]);
    };
    const auto acc = [&](uint32_t lane)
    {
        return operand(m_state.acc[lane]);
    };

    const Real q = operand(m_state.q);
    const Real i = operand(m_state.i);

    if (op < 0x3Cu)
    {
        if (op <= 0x03u)
            result = vs(component) + vt(op & 3u);
        else if (op <= 0x07u)
            result = vs(component) - vt(op & 3u);
        else if (op <= 0x0Bu)
            result = acc(component) + vs(component) * vt(op & 3u);
        else if (op <= 0x0Fu)
            result = acc(component) - vs(component) * vt(op & 3u);
        else if (op >= 0x18u && op <= 0x1Bu)
            result = vs(component) * vt(op & 3u);
        else
        {
            switch (op)
            {
            case 0x1Cu:
                result = vs(component) * q;
                break;
            case 0x1Eu:
                result = vs(component) * i;
                break;
            case 0x20u:
                result = vs(component) + q;
                break;
            case 0x21u:
                result = acc(component) + vs(component) * q;
                break;
            case 0x22u:
                result = vs(component) + i;
                break;
            case 0x23u:
                result = acc(component) + vs(component) * i;
                break;
            case 0x24u:
                result = vs(component) - q;
                break;
            case 0x25u:
                result = acc(component) - vs(component) * q;
                break;
            case 0x26u:
                result = vs(component) - i;
                break;
            case 0x27u:
                result = acc(component) - vs(component) * i;
                break;
            case 0x28u:
                result = vs(component) + vt(component);
                break;
            case 0x29u:
                result = acc(component) + vs(component) * vt(component);
                break;
            case 0x2Au:
                result = vs(component) * vt(component);
                break;
            case 0x2Cu:
                result = vs(component) - vt(component);
                break;
            case 0x2Du:
                result = acc(component) - vs(component) * vt(component);
                break;
            case 0x2Eu:
            {
                static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
                static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
                result = component == 3u
                             ? Real(0)
                             : acc(component) - vs(left[component]) * vt(right[component]);
                break;
            }
            default:
                return false;
            }
        }
        return true;
    }

    if (special <= 0x03u)
        result = vs(component) + vt(special & 3u);
    else if (special <= 0x07u)
        result = vs(component) - vt(special & 3u);
    else if (special <= 0x0Bu)
        result = acc(component) + vs(component) * vt(special & 3u);
    else if (special <= 0x0Fu)
        result = acc(component) - vs(component) * vt(special & 3u);
    else if (special >= 0x18u && special <= 0x1Bu)
        result = vs(component) * vt(special & 3u);
    else
    {
        switch (special)
        {
        case 0x1Cu:
            result = vs(component) * q;
            break;
        case 0x1Eu:
            result = vs(component) * i;
            break;
        case 0x20u:
            result = vs(component) + q;
            break;
        case 0x21u:
            result = acc(component) + vs(component) * q;
            break;
        case 0x22u:
            result = vs(component) + i;
            break;
        case 0x23u:
            result = acc(component) + vs(component) * i;
            break;
        case 0x24u:
            result = vs(component) - q;
            break;
        case 0x25u:
            result = acc(component) - vs(component) * q;
            break;
        case 0x26u:
            result = vs(component) - i;
            break;
        case 0x27u:
            result = acc(component) - vs(component) * i;
            break;
        case 0x28u:
            result = vs(component) + vt(component);
            break;
        case 0x29u:
            result = acc(component) + vs(component) * vt(component);
            break;
        case 0x2Au:
            result = vs(component) * vt(component);
            break;
        case 0x2Cu:
            result = vs(component) - vt(component);
            break;
        case 0x2Du:
            result = acc(component) - vs(component) * vt(component);
            break;
        case 0x2Eu:
        {
            static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
            result = component == 3u
                         ? Real(0)
                         : vs(left[component]) * vt(right[component]);
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

template <typename Real>
uint8_t VU1Interpreter::normalizeFmacExactResult(float &value,
                                                  Real exactResult) const
{
    const bool negative = std::signbit(exactResult);
    const Real magnitude = std::fabs(exactResult);
    const Real maximum = static_cast<Real>(std::numeric_limits<float>::max());
    const Real minimum = static_cast<Real>(std::numeric_limits<float>::min());
    uint8_t flags = negative ? 0x2u : 0u;

    uint32_t bits = negative ? 0x80000000u : 0u;
    if (magnitude == Real(0))
    {
        flags |= 0x1u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude > maximum)
    {
        flags |= 0x8u;
        bits |= 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude < minimum)
    {
        flags |= 0x5u;
        std::memcpy(&value, &bits, sizeof(value));
    }

    return flags;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *const entry = pushFlags();
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky | takePendingSticky();
    entry->writesMac = true;
    entry->writesStatus = true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    uint32_t productSticky = 0u;
    normalizeFmacResult(result, dest, laneFlags, productSticky);
    updateFmacFlags(laneFlags, dest, productSticky);
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    uint32_t productSticky = 0u;
    normalizeFmacResult(result, dest, laneFlags, productSticky);
    updateFmacFlags(laneFlags, dest, productSticky);
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    if (FlagPipelineEntry *const entry = pushFlags())
    {
        entry->status = static_cast<uint32_t>(immediate) & 0xFC0u;
        entry->writesSticky = true;
        return;
    }
    reportReservedInstruction(false, 0xFFFFFFFEu);
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    if (FlagPipelineEntry *const entry = pushFlags())
    {
        entry->clip = m_workingClip;
        entry->writesClip = true;
        return;
    }
    reportReservedInstruction(true, 0xFFFFFFFDu);
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    if (FlagPipelineEntry *const entry = pushFlags())
    {
        entry->clip = m_workingClip;
        entry->writesClip = true;
        return;
    }
    reportReservedInstruction(false, 0xFFFFFFFAu);
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    noteReadyCycle(m_fdiv.readyCycle);
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    if (const int slot = claimSlot<2u>(m_efuMask); slot >= 0)
    {
        ScalarPipelineEntry &entry = m_efu[static_cast<uint32_t>(slot)];
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            noteReadyCycle(entry.readyCycle);
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

void VU1Interpreter::storeWords(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    if (address / 16u == g_traceStoreQword)
    {
        uint32_t lower = 0u;
        uint32_t upper = 0u;
        if (m_cachedVuCode && m_state.pc + 8u <= m_cachedCodeSize)
        {
            std::memcpy(&lower, m_cachedVuCode + m_state.pc, sizeof(lower));
            std::memcpy(&upper, m_cachedVuCode + m_state.pc + sizeof(lower),
                        sizeof(upper));
        }
        std::fprintf(stderr,
                     "[VU1 store] cycle=%llu pc=0x%x upper=0x%x lower=0x%x "
                     "qword=0x%x mask=0x%x "
                     "words={0x%x,0x%x,0x%x,0x%x}\n",
                     static_cast<unsigned long long>(m_cycle), m_state.pc,
                     upper, lower, address / 16u, laneMask, words[0],
                     words[1], words[2], words[3]);
    }
    // A store lands on the next cycle boundary, which run() reaches before
    // anything else can look at data memory, so write it straight away.
    if (m_activeVuData && address + 16u <= m_activeVuDataSize)
    {
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((laneMask & laneForComponent(component)) != 0u)
                std::memcpy(m_activeVuData + address + component * 4u, &words[component], sizeof(uint32_t));
        }
    }
}


void VU1Interpreter::commitDuePipelines()
{
    uint64_t next = std::numeric_limits<uint64_t>::max();

    if (m_fdiv.valid)
    {
        if (m_fdiv.readyCycle <= m_cycle)
        {
            // FSSET replaces the D/I sticky bits, so order against it matters.
            commitFlags();
            m_state.q = m_fdiv.value;
            const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
            m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
            m_fdiv = {};
        }
        else
        {
            next = std::min(next, m_fdiv.readyCycle);
        }
    }

    for (uint32_t bits = m_efuMask; bits != 0u;)
    {
        const int slot = nextSlot(bits);
        ScalarPipelineEntry &entry = m_efu[static_cast<uint32_t>(slot)];
        if (entry.readyCycle > m_cycle)
        {
            next = std::min(next, entry.readyCycle);
            continue;
        }
        m_state.p = entry.value;
        entry = {};
        m_efuMask &= ~(1u << slot);
    }

    m_nextCommitCycle = next;
}

void VU1Interpreter::progressXgkick()
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    ++m_xgkick.cycleCredit;
    while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
    {
        m_xgkick.cycleCredit -= 2u;
        if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const uint32_t qwordOffset = m_xgkick.copiedBytes;
        const uint32_t qwordSource = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) % m_activeVuDataSize;
        if (qwordSource + 16u <= m_activeVuDataSize)
        {
            std::memcpy(m_xgkick.packet.data() + qwordOffset, m_activeVuData + qwordSource, 16u);
        }
        else
        {
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) % m_activeVuDataSize;
                m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
            }
        }
        m_xgkick.copiedBytes += 16u;

        if (m_xgkick.currentTagEnd == 0u)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u || format == 3u)
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                reportReservedInstruction(false, 0xFFFFFFF8u);
                m_xgkick.active = false;
                return;
            }

            if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    if (m_xgkickSink)
        m_xgkickSink(m_xgkickSinkContext, m_xgkick.packet.data(), m_xgkick.totalBytes);
    else if (m_activeMemory)
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.totalBytes);
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.totalBytes = 0;
    m_xgkick.copiedBytes = 0;
    m_xgkick.currentTagEnd = 0;
    m_xgkick.currentTagEop = false;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
}


void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
    {
        // With no XGKICK in flight a cycle does nothing until the next
        // pipeline commit, so skip straight to the cycle before it.
        if (!m_xgkick.active)
        {
            const uint64_t next = std::min(targetCycle, m_nextCommitCycle);
            if (next - 1u > m_cycle)
                m_cycle = next - 1u;
        }
        advanceOneCycle();
    }
}

bool VU1Interpreter::pipelinesPending() const
{
    return m_xgkick.active || m_flagCount != 0u ||
           m_nextCommitCycle != std::numeric_limits<uint64_t>::max() ||
           m_writebackHorizon > m_cycle;
}

void VU1Interpreter::flushPipelines()
{
    for (;;)
    {
        commitFlags();
        if (!pipelinesPending())
            break;
        if (!m_xgkick.active)
        {
            uint64_t next = m_nextCommitCycle;
            if (m_flagCount != 0u)
                next = std::min(next, m_flagPipeline[m_flagHead].readyCycle);
            if (m_writebackHorizon > m_cycle)
                next = std::min(next, m_writebackHorizon);
            if (next > m_cycle + 1u)
                m_cycle = next - 1u;
        }
        advanceOneCycle();
    }
}



VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
    case 0x7E:
        // EFU (PCSX2 LowerOP_T3_xx): ESADD 70, ERSADD 71, ELENG 72, ERLENG 73, EATANxy 74, EATANxz 75, ESUM 76, ESQRT 78,
        // ERSQRT 79, ERCPR 7A, ESIN 7C, EATAN 7D, EEXP 7E (77 is invalid)
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x79:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7D:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x7C:
            usage.latency = 29u;
            break;
        case 0x7E:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    const bool iBit = (decoded.upper & 0x80000000u) != 0u;
    const InstructionUsage upperUsage = decodeUpperUsage(decoded.upper);
    const InstructionUsage lowerUsage = iBit ? InstructionUsage{} : decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = upperUsage.vfWrite.reg;
    uint8_t upperVfShadowReg = 0u;
    uint8_t suppressedLowerVf = 0u;
    if (upperWriteReg != 0u &&
        (vfReadLanes(lowerUsage, upperWriteReg) != 0u || lowerUsage.vfWrite.reg == upperWriteReg))
    {
        upperVfShadowReg = upperWriteReg;
        if (lowerUsage.vfWrite.reg == upperWriteReg)
            suppressedLowerVf = upperWriteReg;
    }
    decoded.executionInfo = upperVfShadowReg;

    const auto addLanes = [](std::array<uint64_t, 2> &set, uint32_t reg, uint32_t lanes)
    {
        const uint32_t bit = reg * 4u;
        set[bit / 64u] |= static_cast<uint64_t>(kReverseLanes[lanes & 0xFu]) << (bit % 64u);
    };
    for (const InstructionUsage *usage : {&upperUsage, &lowerUsage})
    {
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            if (access.reg != 0u) // VF0 is never written, so never pending.
                addLanes(decoded.vfReads, access.reg, access.lanes);
        }
        decoded.viReads |= usage->viRead & 0xFFFEu;
    }

    const auto writeLatency = [&decoded](uint32_t latency)
    {
        decoded.maxWriteLatency =
            std::max(decoded.maxWriteLatency, static_cast<uint8_t>(latency));
    };
    // Every VF write has the FMAC latency.
    const VfAccess lowerWrite = lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u && lowerWrite.lanes != 0u && suppressedLowerVf != lowerWrite.reg)
    {
        addLanes(decoded.vfWrites, lowerWrite.reg, lowerWrite.lanes);
        writeLatency(kFmacLatency);
    }
    const VfAccess upperWrite = upperUsage.vfWrite;
    if (upperWrite.reg != 0u && upperWrite.lanes != 0u)
    {
        addLanes(decoded.vfWrites, upperWrite.reg, upperWrite.lanes);
        writeLatency(kFmacLatency);
    }
    decoded.viWrites = lowerUsage.viWrite & 0xFFFEu;
    if (decoded.viWrites != 0u)
    {
        const uint32_t viLatency =
            lowerUsage.viLatency != 0u ? lowerUsage.viLatency : lowerUsage.latency;
        if (viLatency == kFmacLatency)
            decoded.viSlowWrites = decoded.viWrites;
        writeLatency(viLatency);
    }
    if (upperUsage.accWrite != 0u)
        writeLatency(kAccForwardLatency);

    if (decoded.viWrites != 0u)
        decoded.firstViWrite = static_cast<uint8_t>(std::countr_zero(decoded.viWrites));

    if (lowerUsage.pipeline == PipelineFdiv)
        decoded.lowerInfo |= DecodedInstructionPair::LowerFdiv;
    if (lowerUsage.pipeline == PipelineEfu)
        decoded.lowerInfo |= DecodedInstructionPair::LowerEfu;
    if (lowerUsage.waitQ)
        decoded.lowerInfo |= DecodedInstructionPair::LowerWaitQ;
    if (lowerUsage.waitP)
        decoded.lowerInfo |= DecodedInstructionPair::LowerWaitP;
    if (lowerUsage.pipeline == PipelineXgkick)
        decoded.lowerInfo |= DecodedInstructionPair::LowerXgkick;
    if (lowerUsage.pipeline == PipelineBranch)
        decoded.lowerInfo |= DecodedInstructionPair::LowerBranch;
    if (lowerUsage.delaysNextBranchRead)
        decoded.lowerInfo |= DecodedInstructionPair::DelaysNextBranchRead;

    // An upper write to vf0 (a discard destination that keeps only the flags) is shadowed too: the
    // general path restores vf0 for the lower instruction, which must still read (0,0,0,1).
    const bool upperWritesVf0 = upperUsage.writesVf0;
    if (!iBit && upperVfShadowReg == 0u && !upperWritesVf0 && !upperUsage.reserved && !lowerUsage.reserved)
        decoded.executionInfo |= DecodedInstructionPair::Plain;

    const uint32_t upperWord = decoded.upper;
    const uint32_t op = upperWord & 0x3Fu;
    const bool special = op >= 0x3Cu;
    const uint32_t selector = special ? ((upperWord & 3u) | ((upperWord >> 4) & 0x7Cu)) : op;

    UpperInstruction &fastUpper = decoded.upperOp;
    fastUpper.fs = FS(upperWord);
    fastUpper.ft = FT(upperWord);
    fastUpper.destination = special ? fastUpper.ft : FD(upperWord);
    fastUpper.broadcast = static_cast<uint8_t>(selector & 3u);
    fastUpper.lanes = kReverseLanes[DEST(upperWord)];
    if (special && (selector == 0x2Fu || selector == 0x30u))
    {
        fastUpper.kind = UpperKind::Nop;
    }
    else if (!upperUsage.reserved)
    {
        // decodeFmac does not know MAX, MINI and the conversions, so match those first.
        if (special && selector >= 0x10u && selector <= 0x17u)
            fastUpper.kind = selector < 0x14u ? UpperKind::IntToFloat : UpperKind::FloatToInt;
        else if (special && selector == 0x1Du)
            fastUpper.kind = UpperKind::Abs;
        else if (special && selector == 0x1Fu)
            fastUpper.kind = UpperKind::Clip;
        else if (!special && selector >= 0x10u && selector <= 0x13u)
            fastUpper.kind = UpperKind::MaxBroadcast;
        else if (!special && selector >= 0x14u && selector <= 0x17u)
            fastUpper.kind = UpperKind::MiniBroadcast;
        else if (!special && selector == 0x1Du)
            fastUpper.kind = UpperKind::MaxI;
        else if (!special && selector == 0x1Fu)
            fastUpper.kind = UpperKind::MiniI;
        else if (!special && selector == 0x2Bu)
            fastUpper.kind = UpperKind::Max;
        else if (!special && selector == 0x2Fu)
            fastUpper.kind = UpperKind::Mini;
        else if (const FmacDecode fmac = decodeFmac(upperWord); fmac.op != FmacOp::None)
            fastUpper.kind = UpperKind::fmac(fmac.op, fmac.source, special);
    }
    else
    {
        fastUpper.kind = UpperKind::Reserved;
    }

    LowerInstruction &fastLower = decoded.lowerOp;
    const uint32_t word = decoded.lower;
    if (iBit || word == 0u || word == 0x8000033Cu)
    {
        fastLower.kind = LowerKind::Nop;
    }
    else if (!lowerUsage.reserved)
    {
        const uint32_t primary = (word >> 25) & 0x7Fu;
        const uint8_t dest = DEST(word);
        // ILW takes the first selected component, w when none is.
        const uint8_t component = (dest & 8u) ? 0u : (dest & 4u) ? 1u : (dest & 2u) ? 2u : 3u;
        fastLower.is = VIS(word);
        fastLower.it = VIT(word);
        fastLower.id = VID(word);
        fastLower.lanes = kReverseLanes[dest];
        fastLower.immediate = IMM11(word);

        switch (primary)
        {
        case 0x00:
            fastLower.kind = LowerKind::Lq;
            fastLower.it = FT(word);
            break;
        case 0x01:
            fastLower.kind = LowerKind::Sq;
            fastLower.is = VIT(word);
            fastLower.it = FS(word);
            break;
        case 0x04:
            fastLower.lanes = component;
            if (fastLower.it != 0u)
                fastLower.kind = LowerKind::Ilw;
            break;
        case 0x05:
            fastLower.kind = LowerKind::Isw;
            break;
        case 0x08:
        case 0x09:
        {
            const uint32_t imm15 = (word & 0x7FFu) | ((word >> 10) & 0x7800u);
            fastLower.immediate = static_cast<int16_t>(primary == 0x08u ? imm15 : 0u - imm15);
            if (fastLower.it != 0u)
                fastLower.kind = LowerKind::AddImmediate;
            break;
        }
        case 0x12:
            fastLower.kind = LowerKind::ClipAnd;
            break;
        case 0x20:
            fastLower.kind = LowerKind::Branch;
            break;
        case 0x28:
            fastLower.kind = LowerKind::BranchEqual;
            break;
        case 0x29:
            fastLower.kind = LowerKind::BranchNotEqual;
            break;
        case 0x40:
        {
            const uint32_t function = word & 0x3Fu;
            if (function == 0x30u && fastLower.id != 0u)
                fastLower.kind = LowerKind::Iadd;
            else if (function == 0x34u && fastLower.id != 0u)
                fastLower.kind = LowerKind::Iand;
            else if (function == 0x35u && fastLower.id != 0u)
                fastLower.kind = LowerKind::Ior;
            if (function < 0x3Cu)
                break;

            switch ((word & 3u) | ((word >> 4) & 0x7Cu))
            {
            case 0x30:
            case 0x31:
                fastLower.kind = ((word & 3u) | ((word >> 4) & 0x7Cu)) == 0x30u ? LowerKind::Move : LowerKind::Mr32;
                fastLower.is = FS(word);
                fastLower.it = FT(word);
                break;
            case 0x34:
                fastLower.kind = LowerKind::Lqi;
                fastLower.it = FT(word);
                break;
            case 0x35:
                fastLower.kind = LowerKind::Sqi;
                fastLower.is = VIT(word);
                fastLower.it = FS(word);
                break;
            case 0x3C:
                fastLower.is = FS(word);
                fastLower.lanes = static_cast<uint8_t>((word >> 21) & 3u);
                if (fastLower.it != 0u)
                    fastLower.kind = LowerKind::Mtir;
                break;
            default:
                break;
            }
            break;
        }
        default:
            break;
        }
    }
    else
    {
        fastLower.kind = LowerKind::Reserved;
    }
    return decoded;
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    // MPG usually replaces a small part of micro memory.
    const bool canReuse = m_decodedCodeCacheValid && m_cachedCodeSize == codeSize;
    for (uint32_t i = 0; i < pairCount; ++i)
    {
        DecodedInstructionPair &cached = m_decodedCodeCache[i];
        uint32_t words[2];
        std::memcpy(words, vuCode + i * 8u, sizeof(words));
        if (!canReuse || cached.lower != words[0] || cached.upper != words[1])
            cached = decodeInstructionPair(vuCode, i * 8u);
    }

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

const VU1Interpreter::DecodedInstructionPair &VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    if ((pc & 7u) != 0u)
        return m_uncachedDecoded = decodeInstructionPair(vuCode, pc);

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return m_uncachedDecoded = decodeInstructionPair(vuCode, pc);

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return m_uncachedDecoded = decodeInstructionPair(vuCode, pc);
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}






std::string VU1Interpreter::aotPairInitializer(uint32_t lower, uint32_t upper) const
{
    uint8_t code[8];
    std::memcpy(code, &lower, 4u);
    std::memcpy(code + 4, &upper, 4u);
    const DecodedInstructionPair d = decodeInstructionPair(code, 0u);
    char text[512];
    std::snprintf(text, sizeof(text),
                  "{0x%08Xu, 0x%08Xu, {{0x%016llXull, 0x%016llXull}}, {{0x%016llXull, 0x%016llXull}}, "
                  "{%u, %u, %u, %u, %u, %u}, {%u, %u, %u, %u, %u, %d}, 0x%04Xu, 0x%04Xu, 0x%04Xu, %u, %u, %u, %u}",
                  d.lower, d.upper,
                  static_cast<unsigned long long>(d.vfReads[0]), static_cast<unsigned long long>(d.vfReads[1]),
                  static_cast<unsigned long long>(d.vfWrites[0]), static_cast<unsigned long long>(d.vfWrites[1]),
                  d.upperOp.kind, d.upperOp.broadcast, d.upperOp.fs, d.upperOp.ft, d.upperOp.destination,
                  d.upperOp.lanes,
                  d.lowerOp.kind, d.lowerOp.is, d.lowerOp.it, d.lowerOp.id, d.lowerOp.lanes, d.lowerOp.immediate,
                  d.viReads, d.viWrites, d.viSlowWrites, d.executionInfo, d.firstViWrite, d.maxWriteLatency,
                  d.lowerInfo);
    return text;
}

VU1Interpreter::AotPairHazards VU1Interpreter::aotPairHazards(uint32_t lower, uint32_t upper) const
{
    uint8_t code[8];
    std::memcpy(code, &lower, 4u);
    std::memcpy(code + 4, &upper, 4u);
    const DecodedInstructionPair d = decodeInstructionPair(code, 0u);
    AotPairHazards hazards;
    hazards.vfReads = d.vfReads;
    hazards.vfSlowWrites = d.vfWrites; // every VF write has the FMAC latency
    hazards.viReads = d.viReads;
    hazards.viSlowWrites = d.viSlowWrites;
    hazards.waitsOnPipeline = d.lowerHas(DecodedInstructionPair::ResourceWaitMask);

    const uint8_t kind = d.upperOp.kind;
    hazards.fmacFlags = kind != UpperKind::Reserved &&
                        static_cast<uint8_t>(kind & ~UpperKind::WritesAcc) >= UpperKind::Fmac &&
                        d.upperOp.lanes != 0u;
    const uint32_t primary = (lower >> 25) & 0x7Fu;
    hazards.readsFlags = (upper & 0x80000000u) == 0u && primary >= 0x10u && primary <= 0x1Cu;
    hazards.reserved = !d.isPlain() &&
                       (kind == UpperKind::Reserved || d.lowerOp.kind == LowerKind::Reserved);
    // Waits: a four-cycle write of the last three pairs, FDIV (13 cycles at
    // most), EFU (54), and XGKICK behind a packet of up to 4096 qwords at two
    // cycles each.
    hazards.maxCycles = 1u + 3u;
    if (d.lowerHas(DecodedInstructionPair::LowerFdiv | DecodedInstructionPair::LowerWaitQ))
        hazards.maxCycles += 13u;
    if (d.lowerHas(DecodedInstructionPair::LowerEfu | DecodedInstructionPair::LowerWaitP))
        hazards.maxCycles += 54u;
    if (d.lowerHas(DecodedInstructionPair::LowerXgkick))
        hazards.maxCycles += 2u * (XgkickPipeline::kBufferSize / 16u) + 256u;
    return hazards;
}

// PS2X_TRACE_VU_VF / PS2X_TRACE_VU_VI: report a traced register written by
// the pair just issued.
void VU1Interpreter::traceIssuedPair(const DecodedInstructionPair &decoded, uint8_t writtenVi)
    {
        const InstructionUsage upperUsage = decodeUpperUsage(decoded.upper);
        const InstructionUsage lowerUsage =
            (decoded.upper & 0x80000000u) != 0u
                ? InstructionUsage{}
                : decodeLowerUsage(decoded.lower);
        if (g_traceVfRegister != kTraceDisabled)
        {
            auto traceVfWrite = [&](const VfAccess &write, const InstructionUsage &usage)
            {
                if (write.reg != g_traceVfRegister)
                    return;
                uint32_t words[4]{};
                std::memcpy(words, m_state.vf[write.reg], sizeof(words));
                const uint32_t latency =
                    usage.vfLatency != 0u ? usage.vfLatency : usage.latency;
                std::fprintf(stderr,
                             "[VU1 VF write] cycle=%llu pc=0x%x upper=0x%x lower=0x%x "
                             "reg=%u mask=0x%x latency=%u "
                             "words={0x%x,0x%x,0x%x,0x%x} "
                             "vi={0x%x,0x%x,0x%x,0x%x,0x%x,0x%x,0x%x,0x%x,"
                             "0x%x,0x%x,0x%x,0x%x,0x%x,0x%x,0x%x,0x%x}\n",
                             static_cast<unsigned long long>(m_cycle), m_state.pc,
                             decoded.upper, decoded.lower, write.reg, write.lanes,
                             latency, words[0], words[1], words[2], words[3],
                             m_state.vi[0], m_state.vi[1], m_state.vi[2],
                             m_state.vi[3], m_state.vi[4], m_state.vi[5],
                             m_state.vi[6], m_state.vi[7], m_state.vi[8],
                             m_state.vi[9], m_state.vi[10], m_state.vi[11],
                             m_state.vi[12], m_state.vi[13], m_state.vi[14],
                             m_state.vi[15]);
            };
            traceVfWrite(upperUsage.vfWrite, upperUsage);
            if (lowerUsage.vfWrite.reg != decoded.upperVfShadowReg())
                traceVfWrite(lowerUsage.vfWrite, lowerUsage);
        }
        if (writtenVi == g_traceViRegister)
        {
            const uint32_t latency =
                lowerUsage.viLatency != 0u ? lowerUsage.viLatency : lowerUsage.latency;
            std::fprintf(stderr,
                         "[VU1 VI write] cycle=%llu pc=0x%x upper=0x%x lower=0x%x "
                         "reg=%u latency=%u value=0x%x\n",
                         static_cast<unsigned long long>(m_cycle), m_state.pc,
                         decoded.upper, decoded.lower, writtenVi, latency,
                         static_cast<uint32_t>(m_state.vi[writtenVi]));
        }
    }

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const int previousRoundingMode = std::fegetround();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    const uint64_t budgetEnd = m_cycle + maxCycles;
    bool programEnded = false;
    // Micro memory cannot change while a program runs, so validate the decode
    // cache on the first fetch only.
    const DecodedInstructionPair *program = nullptr;
    const bool tracing = g_traceVfRegister != kTraceDisabled || g_traceViRegister != kTraceDisabled;
    if (g_vu1AotEnabled && aotProgramCount() != 0u && !tracing && m_unit == Unit::VU1 && memory &&
        vuCode == memory->getVU1Code() && codeSize == PS2_VU1_CODE_SIZE && (m_state.pc & 7u) == 0u &&
        m_cycle < budgetEnd && !m_stopRequested)
    {
        if (const AotProgram *translated = findAotProgram(vuCode, memory, m_state.pc))
        {
            ++m_aotStats.runs;
            const AotArgs args{vuData, dataSize, &gs, memory, budgetEnd};
            const PairStep step = translated->run(*this, m_state.pc, args);
            if (step == PairStep::Ended)
                programEnded = true;
            else if (step == PairStep::Exit)
                ++m_aotStats.exits; // the interpreter carries on from the PC
        }
        else
        {
            ++m_aotStats.unmatched;
        }
    }
    while (!programEnded && m_cycle < budgetEnd && !m_stopRequested)
    {
        if (m_state.pc + 8u > codeSize)
            break;

        const uint32_t pairIndex = m_state.pc / 8u;
        const bool cacheable = (m_state.pc & 7u) == 0u && pairIndex < kMaxDecodedPairs;
        const DecodedInstructionPair *pair;
        if (program && cacheable)
        {
            pair = &program[pairIndex];
        }
        else
        {
            pair = &getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
            if (pair != &m_uncachedDecoded)
                program = m_decodedCodeCache.data();
        }
        const PairStep step =
            tracing ? stepPair<true>(*pair, vuData, dataSize, gs, memory, codeSize, budgetEnd)
                    : stepPair<false>(*pair, vuData, dataSize, gs, memory, codeSize, budgetEnd);
        if (step == PairStep::Continue) [[likely]]
            continue;
        programEnded = step == PairStep::Ended;
        break;
    }

    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    commitFlags();
    m_state.cycles = m_cycle;
    m_lastRunEnded = programEnded;
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);
}
