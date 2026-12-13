#ifndef PS2_VU1_CAPTURE_H
#define PS2_VU1_CAPTURE_H

// Records of VU1 microprogram runs, for ahead-of-time translation and for
// replaying a run against the interpreter.
//
// A program is an entry PC and the code reachable from it (walkProgram):
// the game swaps microprogram overlays in and out of micro memory many times
// a frame, so the same program sits in thousands of different 16 KiB images
// and only its own pairs identify it.
//
// PS2X_VU1_CAPTURE=<file> makes the runtime write a capture as it runs VU1:
// for a sample of the runs of each program, the micro memory image (stored
// once per content hash) and the inputs needed to repeat that run exactly,
// followed by what the run produced in the game.
//
// MSCAL resets every VU1 pipeline, so its inputs are VU1State's registers,
// the data memory, the entry PC, TOP, ITOP and the D and T bit enables. An
// MSCNT after a program ended (E bit, D/T halt) has nothing in flight either
// (VU1Interpreter::canRestartAtPc), so it is recorded the same way at the PC
// it continues from. An MSCNT after a run ran out of cycles continues
// pipelines that are not captured, and is only counted.
//
// <file>.tsv is rewritten every few seconds with every program's run counts,
// so the hottest programs can be translated and measured first.
//
// Captures hold code and data from the game disc: keep them local.

#include "runtime/ps2_vu1.h"

#include <bitset>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ps2x::vu1capture
{
    constexpr char kMagic[8] = {'P', 'S', '2', 'X', 'V', 'U', '1', 'C'};
    constexpr uint32_t kVersion = 1u;
    constexpr uint32_t kMaxPairs = 0x4000u / 8u;
    constexpr uint8_t kImageRecord = 'I';
    constexpr uint8_t kRunRecord = 'R';
    constexpr uint8_t kOutcomeRecord = 'O'; // of the run record before it

    enum class RunKind : uint8_t
    {
        Mscal = 0,
        Mscnt = 1, // after a program end, so the same as an MSCAL at its PC
    };

    // VU1State's registers in a fixed little-endian layout: vf, vi, acc, q,
    // p, i, r, mac, clip, status, cycles.
    constexpr size_t kStateBlobSize = 32u * 16u + 16u * 4u + 16u + 3u * 4u + 4u * 4u + 8u;
    void serializeState(const VU1State &state, uint8_t (&blob)[kStateBlobSize]);
    void deserializeState(const uint8_t (&blob)[kStateBlobSize], VU1State &state);

    // Content hash of a micro memory image (or of data memory).
    uint64_t hashImage(const uint8_t *code, size_t size);

    // The pairs a run entered at entry can execute without a JR or JALR:
    // from the entry, every fallthrough, branch target and delay slot, up to
    // and including the delay slot of an E bit. A JR/JALR target depends on
    // a register, so it is found by replaying runs, not here. signature
    // hashes the entry and each reachable pair's address and code.
    struct ProgramShape
    {
        uint64_t signature = 0;
        uint32_t pairCount = 0;
        std::bitset<kMaxPairs> pairs;
    };
    ProgramShape walkProgram(const uint8_t *code, uint32_t codeSize, uint32_t entry);

    // What a run left behind in the game, to check a replay against.
    struct Outcome
    {
        VU1State state{}; // registers, pc, stoppedByD/T; cycles is absolute
        uint64_t cyclesTaken = 0;
        uint64_t dataHash = 0; // hashImage of the data memory
    };

    struct Run
    {
        uint64_t program = 0; // ProgramShape::signature
        uint64_t imageHash = 0;
        uint32_t startPC = 0;
        uint32_t top = 0;
        uint32_t itop = 0;
        uint32_t maxCycles = 0;
        bool dBitEnabled = false;
        bool tBitEnabled = false;
        RunKind kind = RunKind::Mscal;
        VU1State state{};
        std::vector<uint8_t> data;
        bool hasOutcome = false;
        Outcome outcome;
    };

    struct Capture
    {
        uint32_t codeSize = 0;
        uint32_t dataSize = 0;
        std::map<uint64_t, std::vector<uint8_t>> images;
        std::vector<Run> runs; // in recorded order
    };

    // Appends the records of the file at path to capture. A file's code and
    // data sizes must match those already in capture. Returns false with
    // error set when the file cannot be read or is not a capture; a record
    // cut short at the end of the file (a run that was killed) is dropped.
    bool readCapture(const std::string &path, Capture &capture, std::string &error);

    class Writer
    {
    public:
        // The writer PS2X_VU1_CAPTURE names, or nullptr when it is unset.
        static Writer *fromEnvironment();

        Writer(const std::string &path, uint32_t codeSize, uint32_t dataSize, uint32_t samplesPerEntry);
        ~Writer();
        Writer(const Writer &) = delete;
        Writer &operator=(const Writer &) = delete;

        bool isOpen() const { return m_file != nullptr; }

        // Before VU1Interpreter::execute, or before resume when
        // canRestartAtPc (startPC then state.pc). codeGeneration is
        // PS2Memory's VU1 code generation: programs are walked once per
        // generation and entry. Returns true when the run was sampled: then
        // pass what it produced to recordOutcome.
        bool recordRun(RunKind kind, const uint8_t *code, uint64_t codeGeneration,
                       const uint8_t *data, const VU1State &state,
                       uint32_t startPC, uint32_t top, uint32_t itop,
                       uint32_t maxCycles);
        void recordOutcome(const VU1State &after, const uint8_t *data, uint64_t cyclesTaken);
        // A resume that continues pipelines a capture cannot hold.
        void recordUnrestartableResume();

        // Rewrites <path>.tsv now.
        void writeCounts();

    private:
        struct ProgramCount
        {
            uint32_t entry = 0;
            uint32_t pairs = 0;
            uint64_t mscal = 0;
            uint64_t mscnt = 0;
            uint32_t samples = 0;
        };

        void writeCountsLocked();

        std::mutex m_mutex;
        std::FILE *m_file = nullptr;
        std::string m_path;
        uint32_t m_codeSize = 0;
        uint32_t m_dataSize = 0;
        uint32_t m_samplesPerEntry = 0;
        bool m_haveGeneration = false;
        uint64_t m_generation = 0;
        bool m_haveImageHash = false;
        uint64_t m_imageHash = 0;
        std::map<uint32_t, std::pair<uint64_t, uint32_t>> m_programAt; // entry -> signature, pairs
        std::set<uint64_t> m_writtenImages;
        std::map<uint64_t, ProgramCount> m_counts;
        uint64_t m_unrestartableResumes = 0;
        uint64_t m_lastCountsWrite = 0; // steady clock, ms
    };
}

#endif
