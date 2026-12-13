// Replays VU1 captures (runtime/ps2_vu1_capture.h) through VU1Interpreter.
//
//   ps2x_vu1_replay [options] <capture>...
//     --list               summarize the images and entries
//     --bench <repeats>    time the replays (as many passes as given)
//     --save <file>        write each run's digest
//     --check <file>       compare each run's digest with a saved file
//
// Every replay is also checked against what the run produced in the game
// (the capture's outcome records): registers, PC, D/T stop, cycles taken and
// data memory. A mismatch there means the capture misses an input, not that
// the interpreter changed.
//
// A run's digest covers everything a program can change: the registers,
// PC, cycles taken, D/T stop, data memory and the XGKICK packets in order.
// Saved digests from one build are the reference for another, so a change to
// the interpreter, or translated code, must reproduce them exactly.

#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_address.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"
#include "runtime/ps2_vu1_capture.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace
{
    namespace cap = ps2x::vu1capture;

    struct Digest
    {
        uint64_t hash = 0xCBF29CE484222325ull;
        void add(const void *bytes, size_t size)
        {
            const auto *p = static_cast<const uint8_t *>(bytes);
            for (size_t i = 0; i < size; ++i)
                hash = (hash ^ p[i]) * 0x100000001B3ull;
        }
        template <typename T>
        void addValue(T value) { add(&value, sizeof(value)); }
    };

    struct Outcome
    {
        uint64_t digest = 0;
        uint64_t cycles = 0;
        uint32_t gifBytes = 0;
        uint32_t endPc = 0;
        bool matchesGame = true; // or no outcome recorded
    };

    class Replayer
    {
    public:
        bool initialize()
        {
            if (!m_memory.initialize())
                return false;
            m_gs.init(m_memory.getGSVRAM(), static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &m_memory.gs());
            m_vu.setXgkickSink(&Replayer::collectGif, this);
            return true;
        }

        // Runs one capture; with digest false only the run itself is done
        // (for timing), apart from collecting the GIF packets.
        Outcome replay(const cap::Capture &capture, const cap::Run &run, bool digest)
        {
            uint8_t *code = m_memory.getVU1Code();
            uint8_t *data = m_memory.getVU1Data();
            if (!m_haveImage || m_loadedImage != run.imageHash)
            {
                const std::vector<uint8_t> &image = capture.images.at(run.imageHash);
                std::memcpy(code, image.data(), PS2_VU1_CODE_SIZE);
                // A write through the bus marks micro memory changed, so the
                // interpreter rebuilds its decode cache as after an MPG.
                uint32_t first = 0;
                std::memcpy(&first, image.data(), sizeof(first));
                m_memory.write32(PS2_VU1_CODE_BASE, first);
                m_loadedImage = run.imageHash;
                m_haveImage = true;
            }
            std::memcpy(data, run.data.data(), PS2_VU1_DATA_SIZE);
            m_gif.clear();

            m_vu.reset();
            VU1State &state = m_vu.state();
            state = run.state;
            state.dBitEnabled = run.dBitEnabled;
            state.tBitEnabled = run.tBitEnabled;
            m_vu.execute(code, PS2_VU1_CODE_SIZE, data, PS2_VU1_DATA_SIZE, m_gs, &m_memory,
                         run.startPC, run.top, run.itop, run.maxCycles);

            Outcome outcome;
            outcome.cycles = m_vu.state().cycles; // reset() zeroed the clock
            outcome.gifBytes = static_cast<uint32_t>(m_gif.size());
            outcome.endPc = m_vu.state().pc;
            if (!digest)
                return outcome;

            const VU1State &after = m_vu.state();
            uint8_t blob[cap::kStateBlobSize]{};
            cap::serializeState(after, blob);
            if (run.hasOutcome)
            {
                // Compare everything but the absolute clock.
                VU1State expected = run.outcome.state;
                expected.cycles = after.cycles;
                uint8_t expectedBlob[cap::kStateBlobSize]{};
                cap::serializeState(expected, expectedBlob);
                outcome.matchesGame =
                    std::memcmp(blob, expectedBlob, sizeof(blob)) == 0 &&
                    after.pc == expected.pc &&
                    after.stoppedByD == expected.stoppedByD &&
                    after.stoppedByT == expected.stoppedByT &&
                    after.cycles == run.outcome.cyclesTaken &&
                    cap::hashImage(data, PS2_VU1_DATA_SIZE) == run.outcome.dataHash;
            }
            Digest d;
            d.add(blob, sizeof(blob));
            d.addValue(after.pc);
            d.addValue(static_cast<uint8_t>(after.stoppedByD));
            d.addValue(static_cast<uint8_t>(after.stoppedByT));
            d.add(data, PS2_VU1_DATA_SIZE);
            d.addValue(static_cast<uint64_t>(m_gif.size()));
            d.add(m_gif.data(), m_gif.size());
            outcome.digest = d.hash;
            return outcome;
        }

    private:
        static void collectGif(void *context, const uint8_t *packet, uint32_t bytes)
        {
            auto *self = static_cast<Replayer *>(context);
            const uint32_t size = bytes;
            const auto *sizeBytes = reinterpret_cast<const uint8_t *>(&size);
            self->m_gif.insert(self->m_gif.end(), sizeBytes, sizeBytes + sizeof(size));
            self->m_gif.insert(self->m_gif.end(), packet, packet + bytes);
        }

    public:
        const VU1Interpreter &interpreter() const { return m_vu; }

    private:
        PS2Memory m_memory;
        GS m_gs;
        VU1Interpreter m_vu{VU1Interpreter::Unit::VU1};
        std::vector<uint8_t> m_gif;
        uint64_t m_loadedImage = 0;
        bool m_haveImage = false;
    };

    void usage()
    {
        std::fprintf(stderr,
                     "usage: ps2x_vu1_replay [--list] [--bench N] [--save FILE] [--check FILE] CAPTURE...\n");
    }

    void list(const cap::Capture &capture)
    {
        struct Program
        {
            uint32_t entry = 0;
            uint32_t pairs = 0;
            size_t runs = 0;
            size_t mscnt = 0;
        };
        std::map<uint64_t, Program> programs;
        for (const cap::Run &run : capture.runs)
        {
            Program &program = programs[run.program];
            if (program.runs++ == 0u)
            {
                program.entry = run.startPC;
                program.pairs = cap::walkProgram(capture.images.at(run.imageHash).data(),
                                                 capture.codeSize, run.startPC)
                                    .pairCount;
            }
            program.mscnt += run.kind == cap::RunKind::Mscnt ? 1u : 0u;
        }
        std::printf("programs=%zu images=%zu runs=%zu\n", programs.size(), capture.images.size(),
                    capture.runs.size());
        for (const auto &[signature, program] : programs)
            std::printf("%016" PRIx64 " entry=0x%04x pairs=%u runs=%zu mscnt=%zu\n", signature,
                        program.entry, program.pairs, program.runs, program.mscnt);
    }
}

int main(int argc, char **argv)
{
    bool listOnly = false;
    long benchRepeats = 0;
    std::string savePath;
    std::string checkPath;
    std::vector<std::string> inputs;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--list")
            listOnly = true;
        else if (arg == "--bench" && i + 1 < argc)
            benchRepeats = std::strtol(argv[++i], nullptr, 10);
        else if (arg == "--save" && i + 1 < argc)
            savePath = argv[++i];
        else if (arg == "--check" && i + 1 < argc)
            checkPath = argv[++i];
        else if (!arg.empty() && arg[0] == '-')
        {
            usage();
            return 2;
        }
        else
            inputs.push_back(arg);
    }
    if (inputs.empty())
    {
        usage();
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
    if (capture.codeSize != PS2_VU1_CODE_SIZE || capture.dataSize != PS2_VU1_DATA_SIZE)
    {
        std::fprintf(stderr, "captures are not of VU1 memory sizes\n");
        return 1;
    }
    if (listOnly)
    {
        list(capture);
        return 0;
    }

    auto replayer = std::make_unique<Replayer>();
    if (!replayer->initialize())
    {
        std::fprintf(stderr, "cannot initialize PS2 memory\n");
        return 1;
    }

    std::vector<Outcome> outcomes;
    outcomes.reserve(capture.runs.size());
    uint64_t checksum = 0;
    uint64_t totalCycles = 0;
    size_t withOutcome = 0;
    size_t gameMismatches = 0;
    for (size_t i = 0; i < capture.runs.size(); ++i)
    {
        const cap::Run &run = capture.runs[i];
        outcomes.push_back(replayer->replay(capture, run, true));
        checksum = (checksum ^ outcomes.back().digest) * 0x100000001B3ull;
        totalCycles += outcomes.back().cycles;
        withOutcome += run.hasOutcome ? 1u : 0u;
        if (!outcomes.back().matchesGame && ++gameMismatches <= 20)
            std::printf("GAME MISMATCH run %zu image %016" PRIx64 " entry 0x%04x (%s): cycles %" PRIu64
                        " in game, %" PRIu64 " replayed; end pc 0x%04x, 0x%04x\n",
                        i, run.imageHash, run.startPC, run.kind == cap::RunKind::Mscnt ? "mscnt" : "mscal",
                        run.outcome.cyclesTaken, outcomes.back().cycles, run.outcome.state.pc,
                        outcomes.back().endPc);
    }
    std::printf("captures=%zu images=%zu vu_cycles=%" PRIu64 " checksum=0x%016" PRIx64 "\n",
                capture.runs.size(), capture.images.size(), totalCycles, checksum);
    std::printf("game_outcomes=%zu game_mismatches=%zu\n", withOutcome, gameMismatches);
    {
        const VU1Interpreter::AotStats &aot = replayer->interpreter().aotStats();
        std::printf("aot_programs=%zu aot_runs=%" PRIu64 " aot_exits=%" PRIu64 " aot_unmatched=%" PRIu64 "\n",
                    VU1Interpreter::aotProgramCount(), aot.runs, aot.exits, aot.unmatched);
    }

    int status = gameMismatches != 0u ? 1 : 0;
    if (!savePath.empty())
    {
        std::FILE *file = std::fopen(savePath.c_str(), "w");
        if (!file)
        {
            std::fprintf(stderr, "cannot write %s\n", savePath.c_str());
            return 1;
        }
        std::fprintf(file, "run\timage\tentry\tcycles\tgif_bytes\tend_pc\tdigest\n");
        for (size_t i = 0; i < outcomes.size(); ++i)
            std::fprintf(file, "%zu\t%016" PRIx64 "\t0x%04x\t%" PRIu64 "\t%u\t0x%04x\t%016" PRIx64 "\n",
                         i, capture.runs[i].imageHash, capture.runs[i].startPC, outcomes[i].cycles,
                         outcomes[i].gifBytes, outcomes[i].endPc, outcomes[i].digest);
        std::fclose(file);
    }
    if (!checkPath.empty())
    {
        std::FILE *file = std::fopen(checkPath.c_str(), "r");
        if (!file)
        {
            std::fprintf(stderr, "cannot read %s\n", checkPath.c_str());
            return 1;
        }
        char line[512];
        size_t compared = 0;
        size_t mismatches = 0;
        std::fgets(line, sizeof(line), file); // header
        while (std::fgets(line, sizeof(line), file))
        {
            size_t index = 0;
            unsigned long long image = 0, cycles = 0, digest = 0;
            unsigned entry = 0, gifBytes = 0, endPc = 0;
            if (std::sscanf(line, "%zu %llx %x %llu %u %x %llx", &index, &image, &entry, &cycles,
                            &gifBytes, &endPc, &digest) != 7)
                continue;
            if (index >= outcomes.size() || capture.runs[index].imageHash != image ||
                capture.runs[index].startPC != entry)
            {
                std::fprintf(stderr, "%s does not describe these captures (run %zu)\n", checkPath.c_str(), index);
                std::fclose(file);
                return 1;
            }
            ++compared;
            const Outcome &o = outcomes[index];
            if (o.digest != digest)
            {
                if (++mismatches <= 20)
                    std::printf("MISMATCH run %zu image %016llx entry 0x%04x: cycles %llu -> %" PRIu64
                                ", gif %u -> %u, end pc 0x%04x -> 0x%04x\n",
                                index, image, entry, cycles, o.cycles, gifBytes, o.gifBytes, endPc, o.endPc);
            }
        }
        std::fclose(file);
        std::printf("checked=%zu mismatches=%zu\n", compared, mismatches);
        if (compared != outcomes.size() || mismatches != 0u)
            status = 1;
    }

    if (benchRepeats > 0)
    {
        const auto start = std::chrono::steady_clock::now();
        uint64_t sink = 0;
        for (long repeat = 0; repeat < benchRepeats; ++repeat)
            for (const cap::Run &run : capture.runs)
                sink += replayer->replay(capture, run, false).cycles;
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const double replays = static_cast<double>(benchRepeats) * static_cast<double>(capture.runs.size());
        std::printf("captures=%zu repeats=%ld elapsed_ms=%.1f ns_per_replay=%.1f ns_per_vu_cycle=%.2f (%" PRIu64 ")\n",
                    capture.runs.size(), benchRepeats, elapsedMs, elapsedMs * 1e6 / replays,
                    elapsedMs * 1e6 / (static_cast<double>(totalCycles) * static_cast<double>(benchRepeats)),
                    sink);
    }
    return status;
}
