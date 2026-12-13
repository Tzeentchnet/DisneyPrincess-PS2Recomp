#include "runtime/ps2_vu1_capture.h"
#include "runtime/ps2_address.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>

namespace ps2x::vu1capture
{
    namespace
    {
        constexpr uint32_t kDefaultSamplesPerEntry = 8u;
        constexpr uint64_t kCountsIntervalMs = 5000u;
        constexpr size_t kOutcomeFixedSize = 4u + 4u + 8u + 8u;
        constexpr size_t kRunFixedSize = 8u + 8u + 4u * 4u + 4u;

        template <typename T>
        void put(uint8_t *&out, T value)
        {
            std::memcpy(out, &value, sizeof(value));
            out += sizeof(value);
        }

        template <typename T>
        T take(const uint8_t *&in)
        {
            T value{};
            std::memcpy(&value, in, sizeof(value));
            in += sizeof(value);
            return value;
        }

        uint64_t steadyMs()
        {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                             std::chrono::steady_clock::now().time_since_epoch())
                                             .count());
        }

        bool readExact(std::FILE *file, void *buffer, size_t size)
        {
            return size == 0u || std::fread(buffer, 1, size, file) == size;
        }
    }

    void serializeState(const VU1State &state, uint8_t (&blob)[kStateBlobSize])
    {
        uint8_t *out = blob;
        for (const auto &reg : state.vf)
            for (float lane : reg)
                put(out, lane);
        for (int32_t reg : state.vi)
            put(out, reg);
        for (float lane : state.acc)
            put(out, lane);
        put(out, state.q);
        put(out, state.p);
        put(out, state.i);
        put(out, state.r);
        put(out, state.mac);
        put(out, state.clip);
        put(out, state.status);
        put(out, state.cycles);
    }

    void deserializeState(const uint8_t (&blob)[kStateBlobSize], VU1State &state)
    {
        const uint8_t *in = blob;
        for (auto &reg : state.vf)
            for (float &lane : reg)
                lane = take<float>(in);
        for (int32_t &reg : state.vi)
            reg = take<int32_t>(in);
        for (float &lane : state.acc)
            lane = take<float>(in);
        state.q = take<float>(in);
        state.p = take<float>(in);
        state.i = take<float>(in);
        state.r = take<uint32_t>(in);
        state.mac = take<uint32_t>(in);
        state.clip = take<uint32_t>(in);
        state.status = take<uint32_t>(in);
        state.cycles = take<uint64_t>(in);
    }

    uint64_t hashImage(const uint8_t *code, size_t size)
    {
        // FNV-1a over 64-bit words, then a finalizer. Images are compared
        // byte for byte where it matters; this only has to tell them apart.
        uint64_t hash = 0xCBF29CE484222325ull ^ size;
        size_t offset = 0;
        for (; offset + 8u <= size; offset += 8u)
        {
            uint64_t word = 0;
            std::memcpy(&word, code + offset, sizeof(word));
            hash = (hash ^ word) * 0x100000001B3ull;
            hash ^= hash >> 29;
        }
        for (; offset < size; ++offset)
            hash = (hash ^ code[offset]) * 0x100000001B3ull;
        hash ^= hash >> 33;
        hash *= 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 33;
        return hash;
    }

    ProgramShape walkProgram(const uint8_t *code, uint32_t codeSize, uint32_t entry)
    {
        ProgramShape shape;
        const uint32_t pairCount = std::min(codeSize / 8u, kMaxPairs);
        if (pairCount == 0u)
            return shape;
        const uint32_t mask = pairCount - 1u; // sizes are powers of two
        std::bitset<kMaxPairs> queued;
        std::vector<uint32_t> work;
        auto enqueue = [&](uint32_t pair)
        {
            pair &= mask;
            if (!queued.test(pair))
            {
                queued.set(pair);
                work.push_back(pair);
            }
        };
        enqueue(entry / 8u);

        while (!work.empty())
        {
            uint32_t pair = work.back();
            work.pop_back();
            for (;;)
            {
                shape.pairs.set(pair);
                uint32_t lower = 0, upper = 0;
                std::memcpy(&lower, code + pair * 8u, 4u);
                std::memcpy(&upper, code + pair * 8u + 4u, 4u);
                const uint32_t next = (pair + 1u) & mask;

                if ((upper & 0x40000000u) != 0u) // E bit: its delay slot ends the program
                {
                    shape.pairs.set(next);
                    break;
                }
                if ((upper & 0x80000000u) == 0u) // with the I bit the lower word is data
                {
                    const uint32_t op = (lower >> 25) & 0x7Fu;
                    const bool direct = op == 0x20u || op == 0x21u || op == 0x28u || op == 0x29u ||
                                        (op >= 0x2Cu && op <= 0x2Fu);
                    const bool indirect = op == 0x24u || op == 0x25u;
                    if (direct || indirect)
                    {
                        shape.pairs.set(next); // the delay slot runs, but is not walked on from
                        if (direct)
                        {
                            const int32_t imm = static_cast<int32_t>(lower << 21) >> 21;
                            enqueue(static_cast<uint32_t>(static_cast<int32_t>(pair) + 1 + imm));
                        }
                        // After the delay slot: a conditional branch not
                        // taken, or where BAL/JALR return.
                        if (op != 0x20u && op != 0x24u)
                            enqueue(next + 1u);
                        break;
                    }
                }
                if (queued.test(next))
                    break;
                queued.set(next);
                pair = next;
            }
        }

        uint64_t hash = 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(entry) << 32);
        for (uint32_t pair = 0; pair < pairCount; ++pair)
        {
            if (!shape.pairs.test(pair))
                continue;
            uint64_t words = 0;
            std::memcpy(&words, code + pair * 8u, sizeof(words));
            hash = (hash ^ pair) * 0x100000001B3ull;
            hash = (hash ^ words) * 0x100000001B3ull;
            hash ^= hash >> 29;
            ++shape.pairCount;
        }
        hash ^= hash >> 33;
        hash *= 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 33;
        shape.signature = hash;
        return shape;
    }

    bool readCapture(const std::string &path, Capture &capture, std::string &error)
    {
        std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
        if (!file)
        {
            error = "cannot open " + path;
            return false;
        }

        char magic[8]{};
        uint32_t header[3]{};
        if (!readExact(file.get(), magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(magic)) != 0 ||
            !readExact(file.get(), header, sizeof(header)))
        {
            error = path + " is not a VU1 capture";
            return false;
        }
        if (header[0] != kVersion)
        {
            error = path + " is capture version " + std::to_string(header[0]) +
                    ", expected " + std::to_string(kVersion);
            return false;
        }
        const uint32_t codeSize = header[1];
        const uint32_t dataSize = header[2];
        if (codeSize == 0u || dataSize == 0u || codeSize > (1u << 20) || dataSize > (1u << 20))
        {
            error = path + " has implausible memory sizes";
            return false;
        }
        if (capture.codeSize == 0u)
        {
            capture.codeSize = codeSize;
            capture.dataSize = dataSize;
        }
        else if (capture.codeSize != codeSize || capture.dataSize != dataSize)
        {
            error = path + " has different memory sizes from the captures before it";
            return false;
        }

        for (;;)
        {
            uint8_t tag = 0;
            if (!readExact(file.get(), &tag, 1u))
                return true; // end of file
            if (tag == kImageRecord)
            {
                uint64_t hash = 0;
                std::vector<uint8_t> code(codeSize);
                if (!readExact(file.get(), &hash, sizeof(hash)) || !readExact(file.get(), code.data(), code.size()))
                    return true;
                capture.images.emplace(hash, std::move(code));
            }
            else if (tag == kRunRecord)
            {
                uint8_t fixed[kRunFixedSize]{};
                uint8_t blob[kStateBlobSize]{};
                Run run;
                run.data.resize(dataSize);
                if (!readExact(file.get(), fixed, sizeof(fixed)) || !readExact(file.get(), blob, sizeof(blob)) ||
                    !readExact(file.get(), run.data.data(), run.data.size()))
                    return true;
                const uint8_t *in = fixed;
                run.program = take<uint64_t>(in);
                run.imageHash = take<uint64_t>(in);
                run.startPC = take<uint32_t>(in);
                run.top = take<uint32_t>(in);
                run.itop = take<uint32_t>(in);
                run.maxCycles = take<uint32_t>(in);
                run.dBitEnabled = take<uint8_t>(in) != 0u;
                run.tBitEnabled = take<uint8_t>(in) != 0u;
                run.kind = take<uint8_t>(in) == 1u ? RunKind::Mscnt : RunKind::Mscal;
                deserializeState(blob, run.state);
                if (capture.images.find(run.imageHash) == capture.images.end())
                {
                    error = path + " has a run of an image it does not contain";
                    return false;
                }
                capture.runs.push_back(std::move(run));
            }
            else if (tag == kOutcomeRecord)
            {
                uint8_t blob[kStateBlobSize]{};
                uint8_t fixed[kOutcomeFixedSize]{};
                if (!readExact(file.get(), blob, sizeof(blob)) || !readExact(file.get(), fixed, sizeof(fixed)))
                    return true;
                if (capture.runs.empty() || capture.runs.back().hasOutcome)
                {
                    error = path + " has an outcome without its run";
                    return false;
                }
                Run &run = capture.runs.back();
                const uint8_t *in = fixed;
                deserializeState(blob, run.outcome.state);
                run.outcome.state.pc = take<uint32_t>(in);
                run.outcome.state.stoppedByD = take<uint8_t>(in) != 0u;
                run.outcome.state.stoppedByT = take<uint8_t>(in) != 0u;
                in += 2;
                run.outcome.cyclesTaken = take<uint64_t>(in);
                run.outcome.dataHash = take<uint64_t>(in);
                run.hasOutcome = true;
            }
            else
            {
                error = path + " has an unknown record";
                return false;
            }
        }
    }

    Writer *Writer::fromEnvironment()
    {
        static Writer *writer = []() -> Writer *
        {
            const char *path = std::getenv("PS2X_VU1_CAPTURE");
            if (!path || !*path)
                return nullptr;
            uint32_t samples = kDefaultSamplesPerEntry;
            if (const char *value = std::getenv("PS2X_VU1_CAPTURE_SAMPLES"))
                samples = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
            // Lives until exit, so the counts are written at shutdown.
            static Writer instance(path, PS2_VU1_CODE_SIZE, PS2_VU1_DATA_SIZE, samples);
            return instance.isOpen() ? &instance : nullptr;
        }();
        return writer;
    }

    Writer::Writer(const std::string &path, uint32_t codeSize, uint32_t dataSize, uint32_t samplesPerEntry)
        : m_path(path), m_codeSize(codeSize), m_dataSize(dataSize), m_samplesPerEntry(samplesPerEntry)
    {
        m_file = std::fopen(path.c_str(), "wb");
        if (!m_file)
        {
            std::cerr << "[VU1 capture] cannot create " << path << '\n';
            return;
        }
        const uint32_t header[3] = {kVersion, codeSize, dataSize};
        std::fwrite(kMagic, 1, sizeof(kMagic), m_file);
        std::fwrite(header, 1, sizeof(header), m_file);
        std::fflush(m_file);
        m_lastCountsWrite = steadyMs();
        std::cerr << "[VU1 capture] writing " << path << " (" << samplesPerEntry
                  << " samples per entry)\n";
    }

    Writer::~Writer()
    {
        if (!m_file)
            return;
        std::lock_guard<std::mutex> lock(m_mutex);
        writeCountsLocked();
        std::fclose(m_file);
        m_file = nullptr;
    }

    bool Writer::recordRun(RunKind kind, const uint8_t *code, uint64_t codeGeneration,
                           const uint8_t *data, const VU1State &state,
                           uint32_t startPC, uint32_t top, uint32_t itop,
                           uint32_t maxCycles)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_file)
            return false;

        if (!m_haveGeneration || m_generation != codeGeneration)
        {
            m_generation = codeGeneration;
            m_haveGeneration = true;
            m_haveImageHash = false;
            m_programAt.clear();
        }
        auto at = m_programAt.find(startPC);
        if (at == m_programAt.end())
        {
            const ProgramShape shape = walkProgram(code, m_codeSize, startPC);
            at = m_programAt.emplace(startPC, std::make_pair(shape.signature, shape.pairCount)).first;
        }

        ProgramCount &count = m_counts[at->second.first];
        count.entry = startPC;
        count.pairs = at->second.second;
        if (kind == RunKind::Mscnt)
            ++count.mscnt;
        else
            ++count.mscal;
        const uint64_t runs = count.mscal + count.mscnt;
        // Sample at the 1st, 2nd, 4th, 8th... run, so the samples spread
        // over the session instead of filling up in its first frame.
        bool sampled = false;
        if ((runs & (runs - 1u)) == 0u && count.samples < m_samplesPerEntry)
        {
            sampled = true;
            ++count.samples;
            if (!m_haveImageHash)
            {
                m_imageHash = hashImage(code, m_codeSize);
                m_haveImageHash = true;
            }
            if (m_writtenImages.insert(m_imageHash).second)
            {
                std::fputc(kImageRecord, m_file);
                std::fwrite(&m_imageHash, 1, sizeof(m_imageHash), m_file);
                std::fwrite(code, 1, m_codeSize, m_file);
            }
            uint8_t fixed[kRunFixedSize]{};
            uint8_t *out = fixed;
            put(out, at->second.first);
            put(out, m_imageHash);
            put(out, startPC);
            put(out, top);
            put(out, itop);
            put(out, maxCycles);
            put(out, static_cast<uint8_t>(state.dBitEnabled ? 1u : 0u));
            put(out, static_cast<uint8_t>(state.tBitEnabled ? 1u : 0u));
            put(out, static_cast<uint8_t>(kind));
            uint8_t blob[kStateBlobSize]{};
            serializeState(state, blob);
            std::fputc(kRunRecord, m_file);
            std::fwrite(fixed, 1, sizeof(fixed), m_file);
            std::fwrite(blob, 1, sizeof(blob), m_file);
            std::fwrite(data, 1, m_dataSize, m_file);
        }

        const uint64_t now = steadyMs();
        if (now - m_lastCountsWrite >= kCountsIntervalMs)
            writeCountsLocked();
        return sampled;
    }

    void Writer::recordOutcome(const VU1State &after, const uint8_t *data, uint64_t cyclesTaken)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_file)
            return;
        uint8_t blob[kStateBlobSize]{};
        serializeState(after, blob);
        uint8_t fixed[kOutcomeFixedSize]{};
        uint8_t *out = fixed;
        put(out, after.pc);
        put(out, static_cast<uint8_t>(after.stoppedByD ? 1u : 0u));
        put(out, static_cast<uint8_t>(after.stoppedByT ? 1u : 0u));
        out += 2;
        put(out, cyclesTaken);
        put(out, hashImage(data, m_dataSize));
        std::fputc(kOutcomeRecord, m_file);
        std::fwrite(blob, 1, sizeof(blob), m_file);
        std::fwrite(fixed, 1, sizeof(fixed), m_file);
        std::fflush(m_file);
    }

    void Writer::recordUnrestartableResume()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_unrestartableResumes;
    }

    void Writer::writeCounts()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        writeCountsLocked();
    }

    void Writer::writeCountsLocked()
    {
        m_lastCountsWrite = steadyMs();
        std::vector<std::pair<uint64_t, ProgramCount>> rows(m_counts.begin(), m_counts.end());
        std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b)
                  { return a.second.mscal + a.second.mscnt > b.second.mscal + b.second.mscnt; });

        const std::string countsPath = m_path + ".tsv";
        const std::string temporary = countsPath + ".tmp";
        std::FILE *file = std::fopen(temporary.c_str(), "w");
        if (!file)
            return;
        std::fprintf(file, "program\tentry\tpairs\tmscal\tmscnt\tsamples\n");
        for (const auto &[program, count] : rows)
            std::fprintf(file, "%016llx\t0x%04x\t%u\t%llu\t%llu\t%u\n",
                         static_cast<unsigned long long>(program), count.entry, count.pairs,
                         static_cast<unsigned long long>(count.mscal),
                         static_cast<unsigned long long>(count.mscnt), count.samples);
        std::fprintf(file, "unrestartable\t-\t0\t0\t%llu\t0\n",
                     static_cast<unsigned long long>(m_unrestartableResumes));
        std::fclose(file);
        std::remove(countsPath.c_str());
        std::rename(temporary.c_str(), countsPath.c_str());
    }
}
