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
// hazard masks and latencies folded.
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

    void emitProgram(std::string &out, size_t index, const Code &code)
    {
        append(out, "VU1Interpreter::PairStep VU1Interpreter::Aot::program%zu(VU1Interpreter &vu, uint32_t base, const AotArgs &a)\n{\n", index);
        append(out, "    for (;;)\n    {\n");
        append(out, "        if ((vu.m_state.pc & 7u) != 0u)\n            return PairStep::Exit;\n");
        append(out, "        switch (((vu.m_state.pc - base) & 0x3FFFu) >> 3)\n        {\n");
        for (size_t i = 0; i < code.size(); ++i)
        {
            const uint16_t offset = code[i].first;
            append(out, "        case %u:\n", offset);
            append(out, "            if (const PairStep step = Aot::step<Pairs%zu::p%u>(vu, a); step != PairStep::Continue)\n"
                        "                return step;\n",
                   index, offset);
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
                   "    // One pair, with its decode folded in. Defined and explicitly\n"
                   "    // instantiated only in the part files, a few dozen pairs each.\n"
                   "    template <const Pair &P>\n"
                   "    static PairStep step(VU1Interpreter &vu, const AotArgs &a);\n\n");
    for (size_t i = 0; i < ordered.size(); ++i)
        append(header, "    struct Pairs%zu;\n    static PairStep program%zu(VU1Interpreter &vu, uint32_t base, const AotArgs &a);\n", i, i);
    append(header, "    static const AotProgram programs[%zu];\n", ordered.size());
    append(header, "    static constexpr size_t programCount = %zu;\n};\n\n", ordered.size());
    append(header, "#ifdef PS2X_VU1_AOT_DEFINE_STEP\n"
                   "template <const VU1Interpreter::Aot::Pair &P>\n"
                   "VU_NOINLINE VU1Interpreter::PairStep VU1Interpreter::Aot::step(VU1Interpreter &vu, const AotArgs &a)\n"
                   "{\n"
                   "    if (vu.m_cycle >= a.budgetEnd || vu.m_stopRequested)\n"
                   "        return PairStep::Stop;\n"
                   "    return vu.stepPair<false>(P, a.vuData, a.dataSize, *a.gs, a.memory, 0x4000u, a.budgetEnd);\n"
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
    for (size_t i = 0; i < ordered.size(); ++i)
    {
        const Code &code = ordered[i]->code;
        const std::string stem = "vu1_aot_program_" + std::to_string(i);
        const std::string pairsName = "vu1_aot_pairs_" + std::to_string(i) + ".h";
        expected.insert(pairsName);
        ok &= writeIfChanged(dir / pairsName, banner + pairsHeader(decoder, i, code));

        std::string source = banner + includes + "#include \"" + pairsName + "\"\n\n";
        append(source, "// %zu pairs, seen at %zu addresses in %zu sampled runs.\n",
               code.size(), ordered[i]->placements, ordered[i]->samples);
        emitProgram(source, i, code);
        expected.insert(stem + ".cpp");
        ok &= writeIfChanged(dir / (stem + ".cpp"), source);

        for (size_t first = 0, part = 0; first < code.size(); first += kPairsPerPart, ++part)
        {
            std::string partSource = banner + "#define PS2X_VU1_AOT_DEFINE_STEP\n" + includes +
                                     "#include \"" + pairsName + "\"\n\n";
            for (size_t k = first; k < std::min(code.size(), first + kPairsPerPart); ++k)
                append(partSource,
                       "template VU1Interpreter::PairStep VU1Interpreter::Aot::step<VU1Interpreter::Aot::Pairs%zu::p%u>(\n"
                       "    VU1Interpreter &, const VU1Interpreter::AotArgs &);\n",
                       i, code[k].first);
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
    return 0;
}
