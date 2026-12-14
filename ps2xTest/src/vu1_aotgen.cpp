// Translates VU1 microprograms ahead of time, from VU1 captures
// (runtime/ps2_vu1_capture.h).
//
//   ps2x_vu1_aotgen --out-dir <dir> <capture>...
//
// Writes vu1_aot.h, vu1_aot_programs.cpp and one vu1_aot_program_N.cpp per
// microprogram into <dir>, which the runtime compiles in when configured
// with PS2X_VU1_AOT_DIR=<dir>; a file whose content is unchanged is not
// rewritten. Each distinct microprogram becomes one function: the captured programs are grouped by their code relative to
// their entry, since the game loads the same microprogram at many addresses
// and VU branches are PC-relative. The function switches on the pair at the
// PC and runs VU1Interpreter::stepPair with that pair's decode as a
// constant (Aot::step, one small function per pair), falling through to the
// next pair, so it does exactly what the interpreter does with the decode,
// hazard masks and latencies folded. analyzeProgram then proves per pair which
// of the interpreter's per-pair bookkeeping is dead (the operand interlock,
// the VI backup for branches) and the step leaves it out.
//
// The output holds code from the game disc: keep it local.

#include "runtime/ps2_address.h"
#include "runtime/ps2_vu1.h"
#include "runtime/ps2_vu1_capture.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
    namespace cap = ps2x::vu1capture;

    // A pair of a program: its offset from the entry, and its code.
    using Code = std::vector<std::pair<uint16_t, uint64_t>>;

    struct Program
    {
        Code code;
        size_t samples = 0;
        size_t placements = 0;
    };

    Code relativeCode(const std::vector<uint8_t> &image, uint32_t entry)
    {
        const cap::ProgramShape shape = cap::walkProgram(image.data(), static_cast<uint32_t>(image.size()), entry);
        const uint32_t pairCount = static_cast<uint32_t>(image.size() / 8u);
        const uint32_t base = entry / 8u;
        Code code;
        for (uint32_t pair = 0; pair < pairCount; ++pair)
        {
            if (!shape.pairs.test(pair))
                continue;
            uint64_t words = 0;
            std::memcpy(&words, image.data() + pair * 8u, sizeof(words));
            code.emplace_back(static_cast<uint16_t>((pair - base) & (pairCount - 1u)), words);
        }
        std::sort(code.begin(), code.end());
        return code;
    }

    // What the analysis lets a pair's step leave out.
    struct PairCuts
    {
        bool interlock = true;      // keep the wait for operands
        bool branchViBackup = true; // keep a VI's old value for a branch next
        bool elideFlags = false;    // drop the FMAC's MAC and status update
    };

    struct ProgramCuts
    {
        std::map<uint16_t, PairCuts> pairs;
        // Pairs that first check the cycle budget covers the code up to the
        // next such pair, with that bound; when it does not, the program
        // exits to the interpreter there.
        std::map<uint16_t, uint64_t> budgetChecks;
        bool analyzed = false; // false: something the analysis does not model
    };

    // Proves per pair that bookkeeping the interpreter does on every pair is
    // dead in this program.
    //
    // The program runs as a path through states (pair, role): a pair runs
    // normally, as the delay slot of the branch before it, or as the delay
    // slot after an E bit. Paths start at the entry, and also at every pair
    // when the program has a JR or JALR, whose targets are unknown.
    //
    // Interlock: calculatePairReadyCycle waits only on a pipeline or on the
    // four-cycle writes of the last three pairs issued. A pair needs neither
    // when it waits on no pipeline and no state at most three issues before
    // it writes what it reads, and no path start is within two issues (the
    // scoreboard then still holds pairs from before the run).
    //
    // BranchViBackup: the old value is read only by a branch reading VI in
    // the very next pair issued. A budget stop resumes at that same pair, but
    // an ending program, a JR or a PC leaving the program can go anywhere.
    //
    // ElideFlags: an FMAC queues its MAC and status for four cycles later.
    // When on every path another FMAC queues them again, and from this pair
    // until that one has landed (three pairs after it) nothing can look at
    // the flags, this pair's MAC and status are never seen. Its sticky bits
    // are: they go to m_pendingSticky and land with the next update, which
    // gives the same status. What can look: a lower FCEQ..FCGET (FSSET and
    // FCSET included), a reserved pair, leaving the program, and a budget
    // stop, which can come before any pair. So budget stops are excluded:
    // at the entry and at the target of every backward edge (every loop
    // passes one) the program checks that the budget covers the code up to
    // the next such pair, and exits to the interpreter there if not. Those
    // pairs count as looking at the flags, so the interpreter finds them
    // exact. (A malformed XGKICK packet raises a stop request mid-transfer;
    // that stop, already a fatal error, can show elided flags.)
    ProgramCuts analyzeProgram(const VU1Interpreter &decoder, const Code &code)
    {
        constexpr uint32_t kPairMask = PS2_VU1_CODE_SIZE / 8u - 1u;
        enum Role : uint32_t
        {
            Normal,
            Delay,
            EndDelay,
            kRoles
        };
        struct Pair
        {
            VU1Interpreter::AotPairHazards hazards;
            bool branch = false, direct = false, indirect = false, conditional = false;
            bool readsViForBranch = false, endBit = false, haltBits = false;
            uint32_t target = 0;
        };

        std::map<uint32_t, Pair> pairs;
        bool hasIndirect = false;
        for (const auto &[offset, words] : code)
        {
            const uint32_t lower = static_cast<uint32_t>(words);
            const uint32_t upper = static_cast<uint32_t>(words >> 32);
            Pair pair;
            pair.hazards = decoder.aotPairHazards(lower, upper);
            pair.endBit = (upper & 0x40000000u) != 0u;
            pair.haltBits = (upper & 0x18000000u) != 0u;
            if ((upper & 0x80000000u) == 0u) // with the I bit the lower word is data
            {
                const uint32_t op = (lower >> 25) & 0x7Fu;
                pair.direct = op == 0x20u || op == 0x21u || op == 0x28u || op == 0x29u ||
                              (op >= 0x2Cu && op <= 0x2Fu);
                pair.indirect = op == 0x24u || op == 0x25u;
                pair.branch = pair.direct || pair.indirect;
                pair.conditional = op == 0x28u || op == 0x29u || (op >= 0x2Cu && op <= 0x2Fu);
                pair.readsViForBranch = pair.conditional || pair.indirect;
                const int32_t imm = static_cast<int32_t>(lower << 21) >> 21;
                pair.target = static_cast<uint32_t>(static_cast<int32_t>(offset) + 1 + imm) & kPairMask;
            }
            hasIndirect |= pair.indirect;
            pairs.emplace(offset, pair);
        }

        ProgramCuts cuts;
        for (const auto &[offset, words] : code)
            cuts.pairs[offset] = PairCuts{};

        // Successors of a state. kOutside marks an end, an unknown target or
        // a PC outside the program; the translated code returns there.
        constexpr uint32_t kOutside = ~0u;
        const auto state = [](uint32_t pair, Role role) { return pair * kRoles + role; };
        bool modeled = true;
        const auto successors = [&](uint32_t s)
        {
            std::vector<uint32_t> next;
            const uint32_t at = s / kRoles;
            const Role role = static_cast<Role>(s % kRoles);
            const Pair &pair = pairs.at(at);
            const uint32_t following = (at + 1u) & kPairMask;
            const auto to = [&](uint32_t target, Role r)
            { next.push_back(pairs.count(target) ? state(target, r) : kOutside); };
            switch (role)
            {
            case Normal:
                if (pair.endBit)
                    to(following, EndDelay);
                else if (pair.branch)
                    to(following, Delay);
                else
                {
                    to(following, Normal);
                    if (pair.haltBits) // D/T halt when enabled
                        next.push_back(kOutside);
                }
                break;
            case Delay:
            {
                const Pair &branch = pairs.at((at - 1u) & kPairMask);
                if (pair.branch || pair.endBit || pair.haltBits)
                    modeled = false; // a branch or end in a delay slot
                if (branch.direct)
                    to(branch.target, Normal);
                if (branch.conditional)
                    to(following, Normal);
                if (branch.indirect || branch.haltBits)
                    next.push_back(kOutside);
                break;
            }
            case EndDelay:
                next.push_back(kOutside);
                break;
            default:
                break;
            }
            return next;
        };

        // Reachable states, from every path start.
        std::vector<uint32_t> starts{state(0u, Normal)};
        if (hasIndirect)
            for (const auto &[offset, pair] : pairs)
                if (offset != 0u)
                    starts.push_back(state(offset, Normal));
        std::map<uint32_t, std::vector<uint32_t>> next, previous;
        std::vector<uint32_t> work = starts;
        std::set<uint32_t> seen(starts.begin(), starts.end());
        while (!work.empty())
        {
            const uint32_t s = work.back();
            work.pop_back();
            std::vector<uint32_t> &out = next[s];
            out = successors(s);
            for (const uint32_t t : out)
            {
                if (t == kOutside)
                    continue;
                previous[t].push_back(s);
                if (seen.insert(t).second)
                    work.push_back(t);
            }
        }
        if (!modeled)
            return cuts;

        // A start within this many issues before a state (0 = the state).
        std::map<uint32_t, uint32_t> startDistance;
        for (const uint32_t s : starts)
            startDistance[s] = 0u;
        for (uint32_t distance = 1; distance <= 2u; ++distance)
            for (const auto &[s, d] : std::map<uint32_t, uint32_t>(startDistance))
                if (d == distance - 1u)
                    for (const uint32_t t : next[s])
                        if (t != kOutside && !startDistance.count(t))
                            startDistance[t] = distance;

        for (auto &[offset, cut] : cuts.pairs)
        {
            cut.interlock = false;
            cut.branchViBackup = false;
        }
        for (const uint32_t s : seen)
        {
            const uint32_t at = s / kRoles;
            const Pair &pair = pairs.at(at);
            PairCuts &cut = cuts.pairs.at(static_cast<uint16_t>(at));

            if (pair.hazards.waitsOnPipeline || startDistance.count(s))
                cut.interlock = true;
            // The states at most three issues before this one.
            std::set<uint32_t> window, frontier{s};
            for (uint32_t depth = 0; depth < 3u && !cut.interlock; ++depth)
            {
                std::set<uint32_t> earlier;
                for (const uint32_t f : frontier)
                    for (const uint32_t p : previous[f])
                        earlier.insert(p);
                for (const uint32_t p : earlier)
                {
                    const auto &writes = pairs.at(p / kRoles).hazards;
                    if ((writes.vfSlowWrites[0] & pair.hazards.vfReads[0]) != 0u ||
                        (writes.vfSlowWrites[1] & pair.hazards.vfReads[1]) != 0u ||
                        (writes.viSlowWrites & pair.hazards.viReads) != 0u)
                        cut.interlock = true;
                }
                frontier = std::move(earlier);
            }

            for (const uint32_t t : next[s])
                if (t == kOutside || pairs.at(t / kRoles).readsViForBranch)
                    cut.branchViBackup = true;
        }
        // A pair no path reaches keeps everything.
        for (auto &[offset, cut] : cuts.pairs)
            if (!seen.count(state(offset, Normal)) && !seen.count(state(offset, Delay)) &&
                !seen.count(state(offset, EndDelay)))
                cut = PairCuts{};
        cuts.analyzed = true;

        // Flags. Budget checks go at path starts and backward-edge targets.
        bool anyReserved = false;
        for (const auto &[offset, pair] : pairs)
            anyReserved |= pair.hazards.reserved;
        if (anyReserved)
            return cuts;
        std::set<uint32_t> checkPairs;
        for (const uint32_t s : starts)
            checkPairs.insert(s / kRoles);
        for (const uint32_t s : seen)
            for (const uint32_t t : next[s])
                if (t != kOutside && t / kRoles <= s / kRoles)
                    checkPairs.insert(t / kRoles);
        const auto looks = [&](uint32_t t)
        {
            if (t == kOutside)
                return true;
            const uint32_t at = t / kRoles;
            return checkPairs.count(at) != 0u || pairs.at(at).hazards.readsFlags;
        };
        // From a state after the elided FMAC: no look before the next FMAC
        // update, nor in it or the three pairs after it. Every cycle passes
        // a budget check, which looks, so the search ends.
        std::map<std::pair<uint32_t, uint32_t>, bool> memo;
        std::function<bool(uint32_t, uint32_t)> unseen = [&](uint32_t t, uint32_t clean) -> bool
        {
            // clean: 0 = still before the next update, else pairs left to keep clean + 1
            if (clean == 1u)
                return true;
            if (looks(t))
                return false;
            const auto key = std::make_pair(t, clean);
            if (const auto known = memo.find(key); known != memo.end())
                return known->second;
            memo[key] = false;
            const uint32_t after = clean != 0u ? clean - 1u : (pairs.at(t / kRoles).hazards.fmacFlags ? 4u : 0u);
            bool result = true;
            for (const uint32_t u : next[t])
                result = result && unseen(u, after);
            memo[key] = result;
            return result;
        };
        std::map<uint32_t, bool> elidable; // per pair: every reachable state
        for (const uint32_t s : seen)
        {
            const uint32_t at = s / kRoles;
            const Pair &pair = pairs.at(at);
            bool ok = pair.hazards.fmacFlags && !pair.hazards.readsFlags;
            for (const uint32_t u : next[s])
                ok = ok && unseen(u, 0u);
            const auto [it, inserted] = elidable.emplace(at, ok);
            if (!inserted)
                it->second = it->second && ok;
        }
        for (const auto &[at, ok] : elidable)
            cuts.pairs.at(static_cast<uint16_t>(at)).elideFlags = ok;

        // The budget a check needs: the most cycles from it to the next check
        // (or out of the program). Edges that skip checks go forward, so this
        // is a longest path in a DAG.
        std::map<uint32_t, std::pair<uint64_t, bool>> region; // state -> cycles, holds an elided pair
        std::function<std::pair<uint64_t, bool>(uint32_t)> measure = [&](uint32_t s) -> std::pair<uint64_t, bool>
        {
            if (const auto known = region.find(s); known != region.end())
                return known->second;
            const uint32_t at = s / kRoles;
            std::pair<uint64_t, bool> result{0u, cuts.pairs.at(static_cast<uint16_t>(at)).elideFlags};
            for (const uint32_t u : next[s])
            {
                if (u == kOutside || checkPairs.count(u / kRoles))
                    continue;
                const auto [cycles, elided] = measure(u);
                result.first = std::max(result.first, cycles);
                result.second = result.second || elided;
            }
            result.first += pairs.at(at).hazards.maxCycles;
            region[s] = result;
            return result;
        };
        for (const uint32_t at : checkPairs)
        {
            uint64_t bound = 0u;
            bool needed = false;
            for (uint32_t role = 0; role < kRoles; ++role)
                if (seen.count(state(at, static_cast<Role>(role))))
                {
                    const auto [cycles, elided] = measure(state(at, static_cast<Role>(role)));
                    bound = std::max(bound, cycles);
                    needed = needed || elided;
                }
            if (needed)
                cuts.budgetChecks[static_cast<uint16_t>(at)] = bound;
        }
        return cuts;
    }

    void append(std::string &out, const char *format, ...)
    {
        char buffer[1024];
        va_list args;
        va_start(args, format);
        const int size = std::vsnprintf(buffer, sizeof(buffer), format, args);
        va_end(args);
        if (size >= 0 && static_cast<size_t>(size) < sizeof(buffer))
        {
            out += buffer;
            return;
        }
        std::string large(static_cast<size_t>(size) + 1u, '\0');
        va_start(args, format);
        std::vsnprintf(large.data(), large.size(), format, args);
        va_end(args);
        large.pop_back();
        out += large;
    }

    // Writes path unless it already holds content, so the build only
    // recompiles programs that changed.
    bool writeIfChanged(const std::filesystem::path &path, const std::string &content)
    {
        {
            std::ifstream in(path, std::ios::binary);
            if (in)
            {
                std::ostringstream existing;
                existing << in.rdbuf();
                if (existing.str() == content)
                    return true;
            }
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << content;
        return static_cast<bool>(out);
    }

    // A program's pairs are constants of a nested struct (vu1_aot_pairs_N.h),
    // each run through Aot::step<pair>: one small function per pair, compiled
    // a few dozen to a file. A single function holding every inlined step of
    // a large program takes the compiler over 15 GB, one file of a 633-pair
    // program's steps 6.7 GB.
    constexpr size_t kPairsPerPart = 48;

    std::string pairsHeader(const VU1Interpreter &decoder, size_t index, const Code &code)
    {
        std::string out;
        append(out, "#ifndef PS2X_VU1_AOT_PAIRS_%zu_H\n#define PS2X_VU1_AOT_PAIRS_%zu_H\n\n", index, index);
        append(out, "struct VU1Interpreter::Aot::Pairs%zu\n{\n", index);
        for (size_t i = 0; i < code.size(); ++i)
        {
            const uint64_t words = code[i].second;
            append(out, "    static constexpr Pair p%u = %s;\n", code[i].first,
                   decoder.aotPairInitializer(static_cast<uint32_t>(words), static_cast<uint32_t>(words >> 32)).c_str());
        }
        append(out, "};\n\n#endif\n");
        return out;
    }

    std::string stepName(size_t index, uint16_t offset, const PairCuts &cut)
    {
        std::string out;
        append(out, "VU1Interpreter::Aot::step<VU1Interpreter::Aot::Pairs%zu::p%u, %s, %s, %s>", index, offset,
               cut.interlock ? "true" : "false", cut.branchViBackup ? "true" : "false",
               cut.elideFlags ? "true" : "false");
        return out;
    }

    void emitProgram(std::string &out, size_t index, const Code &code, const ProgramCuts &cuts)
    {
        append(out, "VU1Interpreter::PairStep VU1Interpreter::Aot::program%zu(VU1Interpreter &vu, uint32_t base, const AotArgs &a)\n{\n", index);
        append(out, "    for (;;)\n    {\n");
        append(out, "        if ((vu.m_state.pc & 7u) != 0u)\n            return PairStep::Exit;\n");
        append(out, "        switch (((vu.m_state.pc - base) & 0x3FFFu) >> 3)\n        {\n");
        for (size_t i = 0; i < code.size(); ++i)
        {
            const uint16_t offset = code[i].first;
            append(out, "        case %u:\n", offset);
            if (const auto check = cuts.budgetChecks.find(offset); check != cuts.budgetChecks.end())
                append(out, "            if (vu.m_cycle + %" PRIu64 "u > a.budgetEnd)\n"
                            "                return PairStep::Exit; // the budget may run out with flags elided\n",
                       check->second);
            append(out, "            if (const PairStep step = %s(vu, a); step != PairStep::Continue)\n"
                        "                return step;\n",
                   stepName(index, offset, cuts.pairs.at(offset)).c_str());
            const bool nextFollows = i + 1 < code.size() && code[i + 1].first == offset + 1u;
            if (nextFollows)
                append(out, "            if (vu.m_state.pc != ((base + %uu) & 0x3FFFu))\n"
                            "                continue;\n"
                            "            [[fallthrough]];\n",
                       (offset + 1u) * 8u);
            else
                append(out, "            continue;\n");
        }
        append(out, "        default:\n            return PairStep::Exit;\n        }\n    }\n}\n");
    }
}

int main(int argc, char **argv)
{
    std::string outDir;
    std::vector<std::string> inputs;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--out-dir" && i + 1 < argc)
            outDir = argv[++i];
        else if (!arg.empty() && arg[0] != '-')
            inputs.push_back(arg);
        else
        {
            std::fprintf(stderr, "usage: ps2x_vu1_aotgen --out-dir DIR CAPTURE...\n");
            return 2;
        }
    }
    if (outDir.empty() || inputs.empty())
    {
        std::fprintf(stderr, "usage: ps2x_vu1_aotgen --out-dir DIR CAPTURE...\n");
        return 2;
    }

    cap::Capture capture;
    for (const std::string &input : inputs)
    {
        std::string error;
        if (!cap::readCapture(input, capture, error))
        {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
    }
    if (capture.codeSize != PS2_VU1_CODE_SIZE)
    {
        std::fprintf(stderr, "captures are not of VU1 micro memory\n");
        return 1;
    }

    // Distinct microprograms, by code relative to the entry.
    std::map<Code, Program> programs;
    std::map<uint64_t, const Code *> bySignature;
    for (const cap::Run &run : capture.runs)
    {
        auto known = bySignature.find(run.program);
        if (known == bySignature.end())
        {
            Code code = relativeCode(capture.images.at(run.imageHash), run.startPC);
            auto [it, inserted] = programs.try_emplace(code);
            if (inserted)
                it->second.code = std::move(code);
            ++it->second.placements;
            known = bySignature.emplace(run.program, &it->first).first;
        }
        ++programs.at(*known->second).samples;
    }

    // The runtime looks programs up by the pair at their entry.
    std::vector<const Program *> ordered;
    for (const auto &[code, program] : programs)
        ordered.push_back(&program);
    std::stable_sort(ordered.begin(), ordered.end(), [](const Program *a, const Program *b)
                     { return a->code.front().second < b->code.front().second; });

    namespace fs = std::filesystem;
    const fs::path dir(outDir);
    std::error_code ec;
    fs::create_directories(dir, ec);
    size_t totalPairs = 0;
    for (const Program *program : ordered)
        totalPairs += program->code.size();
    const std::string banner = "// Generated by ps2x_vu1_aotgen: " + std::to_string(ordered.size()) +
                               " VU1 microprograms, " + std::to_string(totalPairs) +
                               " pairs.\n// Holds code from the game disc: keep it local.\n\n";
    const std::string includes = "#include \"ps2_vu1_inline.h\"\n#include \"vu1_aot.h\"\n\n";
    bool ok = true;

    std::string header = banner + "#ifndef PS2X_VU1_AOT_H\n#define PS2X_VU1_AOT_H\n\n";
    append(header, "struct VU1Interpreter::Aot\n{\n    using Pair = DecodedInstructionPair;\n\n"
                   "    // One pair, with its decode folded in and the bookkeeping the\n"
                   "    // analysis proved dead left out. Defined and explicitly\n"
                   "    // instantiated only in the part files, a few dozen pairs each.\n"
                   "    template <const Pair &P, bool Interlock, bool BranchViBackup, bool ElideFlags>\n"
                   "    static PairStep step(VU1Interpreter &vu, const AotArgs &a);\n\n");
    for (size_t i = 0; i < ordered.size(); ++i)
        append(header, "    struct Pairs%zu;\n    static PairStep program%zu(VU1Interpreter &vu, uint32_t base, const AotArgs &a);\n", i, i);
    append(header, "    static const AotProgram programs[%zu];\n", ordered.size());
    append(header, "    static constexpr size_t programCount = %zu;\n};\n\n", ordered.size());
    append(header, "#ifdef PS2X_VU1_AOT_DEFINE_STEP\n"
                   "template <const VU1Interpreter::Aot::Pair &P, bool Interlock, bool BranchViBackup, bool ElideFlags>\n"
                   "VU_NOINLINE VU1Interpreter::PairStep VU1Interpreter::Aot::step(VU1Interpreter &vu, const AotArgs &a)\n"
                   "{\n"
                   "    if (vu.m_cycle >= a.budgetEnd || vu.m_stopRequested)\n"
                   "        return PairStep::Stop;\n"
                   "    return vu.stepPair<false, Interlock, BranchViBackup, ElideFlags>(\n"
                   "        P, a.vuData, a.dataSize, *a.gs, a.memory, 0x4000u, a.budgetEnd);\n"
                   "}\n"
                   "#endif\n\n#endif\n");
    ok &= writeIfChanged(dir / "vu1_aot.h", header);

    std::string table = banner + includes;
    for (size_t i = 0; i < ordered.size(); ++i)
    {
        const Code &code = ordered[i]->code;
        append(table, "// Program %zu: %zu pairs, seen at %zu addresses in %zu sampled runs.\n",
               i, code.size(), ordered[i]->placements, ordered[i]->samples);
        append(table, "static constexpr uint16_t kProgram%zuPairs[] = {", i);
        for (size_t k = 0; k < code.size(); ++k)
            append(table, "%s%u", k ? ", " : "", code[k].first);
        append(table, "};\nstatic constexpr uint64_t kProgram%zuWords[] = {", i);
        for (size_t k = 0; k < code.size(); ++k)
            append(table, "%s0x%016" PRIX64 "ull", k ? ", " : "", code[k].second);
        append(table, "};\n\n");
    }
    append(table, "const VU1Interpreter::AotProgram VU1Interpreter::Aot::programs[%zu] = {\n", ordered.size());
    for (size_t i = 0; i < ordered.size(); ++i)
        append(table, "    {0x%016" PRIX64 "ull, %zu, kProgram%zuPairs, kProgram%zuWords, &Aot::program%zu},\n",
               ordered[i]->code.front().second, ordered[i]->code.size(), i, i, i);
    append(table, "};\n");
    ok &= writeIfChanged(dir / "vu1_aot_programs.cpp", table);

    VU1Interpreter decoder(VU1Interpreter::Unit::VU1);
    std::set<std::string> expected = {"vu1_aot.h", "vu1_aot_programs.cpp"};
    size_t unanalyzed = 0, interlockCut = 0, backupCut = 0, flagsElided = 0, fmacPairs = 0, budgetChecks = 0;
    for (size_t i = 0; i < ordered.size(); ++i)
    {
        const Code &code = ordered[i]->code;
        const ProgramCuts cuts = analyzeProgram(decoder, code);
        unanalyzed += cuts.analyzed ? 0u : 1u;
        budgetChecks += cuts.budgetChecks.size();
        for (const auto &[offset, cut] : cuts.pairs)
        {
            interlockCut += cut.interlock ? 0u : 1u;
            backupCut += cut.branchViBackup ? 0u : 1u;
            flagsElided += cut.elideFlags ? 1u : 0u;
        }
        for (const auto &[offset, words] : code)
            fmacPairs += decoder.aotPairHazards(static_cast<uint32_t>(words), static_cast<uint32_t>(words >> 32)).fmacFlags ? 1u : 0u;
        const std::string stem = "vu1_aot_program_" + std::to_string(i);
        const std::string pairsName = "vu1_aot_pairs_" + std::to_string(i) + ".h";
        expected.insert(pairsName);
        ok &= writeIfChanged(dir / pairsName, banner + pairsHeader(decoder, i, code));

        std::string source = banner + includes + "#include \"" + pairsName + "\"\n\n";
        append(source, "// %zu pairs, seen at %zu addresses in %zu sampled runs.\n",
               code.size(), ordered[i]->placements, ordered[i]->samples);
        emitProgram(source, i, code, cuts);
        expected.insert(stem + ".cpp");
        ok &= writeIfChanged(dir / (stem + ".cpp"), source);

        for (size_t first = 0, part = 0; first < code.size(); first += kPairsPerPart, ++part)
        {
            std::string partSource = banner + "#define PS2X_VU1_AOT_DEFINE_STEP\n" + includes +
                                     "#include \"" + pairsName + "\"\n\n";
            for (size_t k = first; k < std::min(code.size(), first + kPairsPerPart); ++k)
                append(partSource,
                       "template VU1Interpreter::PairStep %s(\n"
                       "    VU1Interpreter &, const VU1Interpreter::AotArgs &);\n",
                       stepName(i, code[k].first, cuts.pairs.at(code[k].first)).c_str());
            const std::string partName = stem + "_part" + std::to_string(part) + ".cpp";
            expected.insert(partName);
            ok &= writeIfChanged(dir / partName, partSource);
        }
    }
    // Programs of an earlier generation that no longer exist.
    for (const fs::directory_entry &entry : fs::directory_iterator(dir, ec))
    {
        const std::string name = entry.path().filename().string();
        if (name.rfind("vu1_aot", 0) == 0 && !expected.count(name))
            fs::remove(entry.path(), ec);
    }
    if (!ok)
    {
        std::fprintf(stderr, "cannot write into %s\n", outDir.c_str());
        return 1;
    }

    std::printf("programs=%zu pairs=%zu -> %s\n", ordered.size(), totalPairs, outDir.c_str());
    std::printf("unanalyzed_programs=%zu interlock_cut=%zu branch_vi_backup_cut=%zu\n",
                unanalyzed, interlockCut, backupCut);
    std::printf("fmac_flag_pairs=%zu flags_elided=%zu budget_checks=%zu\n", fmacPairs, flagsElided, budgetChecks);
    return 0;
}
