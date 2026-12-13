#include "ps2_vu1_inline.h"

// The table of translated microprograms: ps2x_vu1_aotgen writes its header
// (PS2X_VU1_AOT_DIR/vu1_aot.h) and the program sources.
#if defined(PS2X_VU1_AOT_HEADER)
#include PS2X_VU1_AOT_HEADER
#else
struct VU1Interpreter::Aot
{
    static constexpr const AotProgram *programs = nullptr;
    static constexpr size_t programCount = 0;
};
#endif

size_t VU1Interpreter::aotProgramCount()
{
    return Aot::programCount;
}

const VU1Interpreter::AotProgram *VU1Interpreter::findAotProgram(const uint8_t *vuCode,
                                                                 const PS2Memory *memory, uint32_t pc)
{
    const uint64_t generation = memory->getVU1CodeGeneration();
    if (!m_aotGenerationValid || m_aotGeneration != generation)
    {
        m_aotGeneration = generation;
        m_aotGenerationValid = true;
        m_aotMatchCount = 0;
        m_aotMatchNext = 0;
    }
    for (uint32_t i = 0; i < m_aotMatchCount; ++i)
        if (m_aotMatches[i].pc == pc)
            return m_aotMatches[i].program;

    uint64_t entryWords = 0;
    std::memcpy(&entryWords, vuCode + pc, sizeof(entryWords));
    const AotProgram *const begin = Aot::programs;
    const AotProgram *const end = begin + Aot::programCount;
    const AotProgram *candidate = std::lower_bound(
        begin, end, entryWords,
        [](const AotProgram &program, uint64_t words) { return program.entryWords < words; });
    const AotProgram *found = nullptr;
    for (; candidate != end && candidate->entryWords == entryWords && !found; ++candidate)
    {
        bool matches = true;
        for (uint32_t i = 0; i < candidate->pairCount && matches; ++i)
        {
            const uint32_t address = (pc + candidate->pairs[i] * 8u) & (PS2_VU1_CODE_SIZE - 1u);
            matches = std::memcmp(vuCode + address, &candidate->words[i], 8u) == 0;
        }
        if (matches)
            found = candidate;
    }

    AotMatch &slot = m_aotMatchCount < m_aotMatches.size()
                         ? m_aotMatches[m_aotMatchCount++]
                         : m_aotMatches[m_aotMatchNext++ % m_aotMatches.size()];
    slot = {pc, found};
    return found;
}
