#include "emulator/core/iop_cpu.h"
#include "emulator/core/iop_kernel.h"
#include "emulator/core/iop_memory.h"
#include "emulator/imports/iop_cdvd.h"
#include "emulator/imports/iop_imports.h"
#include "emulator/imports/iop_loadcore.h"
#include "emulator/imports/iop_stdio.h"
#include "emulator/imports/iop_sysmem.h"
#include "emulator/imports/iop_timrman.h"
#include "emulator/imports/iop_vblank.h"
#include "emulator/services/iop_rpc.h"
#include "ps2x/iop/iop_host.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace ps2x::iop;
    using namespace ps2x::iop::detail;

    constexpr uint32_t kExportMagic = 0x41C00000u;
    constexpr int32_t kLibraryNotFound = -213;
    constexpr int32_t kIllegalLibrary = -214;

    class NullHost : public IopHost
    {
    public:
        bool readGuest(uint32_t, void *, size_t) const override { return false; }
        bool writeGuest(uint32_t, const void *, size_t) override { return false; }
        bool zeroGuest(uint32_t, size_t) override { return false; }
        bool normalizeGuestAddress(uint32_t, uint32_t &) const override { return false; }
        uint32_t allocateIopHandle(IopHandleKind) override { return 1u; }
        uint32_t allocateGuest(uint32_t, uint32_t) override { return 0u; }
        void freeGuest(uint32_t) override {}
        void audioCommand(uint32_t, uint32_t, GuestBuffer, GuestBuffer) override {}
        std::string hostPath(HostPathKind) const override { return {}; }
        std::string translateGuestPath(std::string_view path) const override { return std::string(path); }
        uint64_t openHostFile(std::string_view) override { return 0u; }
        bool hostFileSize(uint64_t, uint64_t &) const override { return false; }
        bool readHostFile(uint64_t, uint64_t, void *, size_t, size_t &) override { return false; }
        void closeHostFile(uint64_t) override {}
        int32_t memoryCard(const MemoryCardRequest &) override { return 0; }
        bool hasGuestFunction(uint32_t) const override { return false; }
        bool invokeGuestFunction(uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t *) override { return false; }
        void log(LogLevel, std::string_view message) override { logs.emplace_back(message); }

        std::vector<std::string> logs;
    };

    class CdRootHost final : public NullHost
    {
    public:
        explicit CdRootHost(std::filesystem::path rootPath)
            : root(std::move(rootPath))
        {
        }

        std::string hostPath(HostPathKind kind) const override
        {
            return kind == HostPathKind::CdRoot ? root.string() : std::string{};
        }

    private:
        std::filesystem::path root;
    };

    class RecordingExecutor final : public IopGuestExecutor
    {
    public:
        uint32_t executeGuestFunction(uint32_t address,
                                      uint32_t a0,
                                      uint32_t,
                                      uint32_t,
                                      uint32_t,
                                      uint32_t gp) override
        {
            ++calls;
            lastAddress = address;
            lastArgument = a0;
            lastGp = gp;
            return callbackResult;
        }

        uint32_t callbackResult = 0u;
        uint32_t calls = 0u;
        uint32_t lastAddress = 0u;
        uint32_t lastArgument = 0u;
        uint32_t lastGp = 0u;
    };

    bool expect(bool condition, std::string_view message)
    {
        if (condition)
            return true;
        std::cerr << "FAIL: " << message << '\n';
        return false;
    }

    bool testLoadcoreRebootLibraryMode()
    {
        IopMemory memory;
        IopImportRegistry imports(memory);
        IopLoadcore loadcore(memory, imports);

        IopCpuState cpu{};
        cpu.gpr[4] = 0u;
        cpu.gpr[5] = 2u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) == kIllegalLibrary,
                    "loadcore:27 did not reject a null export table"))
            return false;

        constexpr uint32_t table = 0x1000u;
        memory.write32(table, kExportMagic);
        memory.write16(table + 8u, 0x0101u);
        memory.write16(table + 10u, 0x1234u);
        const char name[8] = {'t', 'e', 's', 't', 'l', 'i', 'b', '\0'};
        (void)memory.writeRam(table + 12u, name, sizeof(name));
        memory.write32(table + 20u, 0u);

        cpu = {};
        cpu.gpr[4] = table;
        cpu.gpr[5] = 2u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 rejected a valid export table") ||
            !expect(cpu.gpr[2] == 0u, "loadcore:27 returned an error for a valid export table") ||
            !expect(memory.read16(table + 10u) == 0x1232u,
                    "loadcore:27 did not replace only export mode bits 1 and 2"))
            return false;

        constexpr uint32_t invalidTable = 0x1100u;
        memory.write32(invalidTable, 0xDEADBEEFu);
        cpu = {};
        cpu.gpr[4] = invalidTable;
        cpu.gpr[5] = 6u;
        if (!expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 did not consume an invalid-table call") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) == kLibraryNotFound,
                    "loadcore:27 returned the wrong invalid-table error"))
            return false;

        if (!expect(imports.registerExportTable(table), "test export table did not register"))
            return false;
        memory.write32(table, 0u);
        cpu = {};
        cpu.gpr[4] = table;
        cpu.gpr[5] = 6u;
        return expect(loadcore.dispatchImport(27u, cpu), "loadcore:27 rejected a registered table") &&
               expect(cpu.gpr[2] == 0u, "loadcore:27 returned an error for a registered table") &&
               expect(memory.read16(table + 10u) == 0x1236u,
                      "loadcore:27 did not update a registered table's mode");
    }

    bool pollEvent(IopKernel &kernel, int eventId, uint32_t bits, uint32_t resultAddress, int32_t expected)
    {
        IopCpuState cpu{};
        cpu.gpr[4] = static_cast<uint32_t>(eventId);
        cpu.gpr[5] = bits;
        cpu.gpr[6] = 0u; // WEF_AND
        cpu.gpr[7] = resultAddress;
        return expect(kernel.dispatchEventImport(11u, cpu), "PollEventFlag was not handled") &&
               expect(static_cast<int32_t>(cpu.gpr[2]) == expected, "PollEventFlag returned an unexpected result");
    }

    bool testCdvdSpecialControl()
    {
        NullHost host;
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();
        IopCdvd cdvd(host, memory, kernel);
        cdvd.reset();

        constexpr uint32_t param = 0x2000u;
        constexpr uint32_t eventResult = 0x2010u;
        IopCpuState cpu{};
        cpu.gpr[4] = static_cast<uint32_t>(-11); // sceCdSC: return cdvdman interrupt event flag
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "cdvdman:50 was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) > 0, "sceCdSC(-11) did not return a valid event flag"))
            return false;
        const int eventId = static_cast<int>(cpu.gpr[2]);

        if (!pollEvent(kernel, eventId, 0x29u, eventResult, 0) ||
            !expect(memory.read32(eventResult) == 0x29u, "cdvdman event flag did not start with bits 0x29"))
            return false;

        IopCpuState clear{};
        clear.gpr[4] = static_cast<uint32_t>(eventId);
        clear.gpr[5] = ~0x29u;
        if (!expect(kernel.dispatchEventImport(8u, clear), "ClearEventFlag was not handled") ||
            !pollEvent(kernel, eventId, 0x29u, eventResult, -418))
            return false;

        cpu = {};
        cpu.gpr[4] = 0x12345u;
        if (!expect(cdvd.dispatchImport(7u, cpu), "sceCdSeek was not handled") ||
            !pollEvent(kernel, eventId, 0x29u, eventResult, 0))
            return false;

        memory.write8(param, 0x30u);
        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-2);
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(-2) was not handled") ||
            !expect(cpu.gpr[2] == 0x30u, "sceCdSC(-2) did not store the low-byte error"))
            return false;

        memory.write32(param, 0u);
        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-1);
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(-1) was not handled") ||
            !expect(cpu.gpr[2] == 0u, "sceCdSC(-1) returned the wrong initial stream state") ||
            !expect(memory.read32(param) == 0x30u, "sceCdSC(-1) did not publish the last error"))
            return false;

        cpu = {};
        cpu.gpr[4] = 2u;
        cpu.gpr[5] = param;
        if (!expect(cdvd.dispatchImport(50u, cpu), "sceCdSC(2) was not handled") ||
            !expect(cpu.gpr[2] == 2u, "sceCdSC(2) did not update the stream state"))
            return false;

        cpu = {};
        cpu.gpr[4] = static_cast<uint32_t>(-1);
        cpu.gpr[5] = param;
        return expect(cdvd.dispatchImport(50u, cpu), "second sceCdSC(-1) was not handled") &&
               expect(cpu.gpr[2] == 2u, "sceCdSC(-1) did not preserve the stream state");
    }

    bool testCdvdSearchFile()
    {
        const auto suffix = std::to_string(
            static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()));
        const std::filesystem::path root =
            std::filesystem::temp_directory_path() / ("ps2x-iop-cdvd-search-" + suffix);
        const std::filesystem::path movieDirectory = root / "MOVIE";
        const std::filesystem::path moviePath = movieDirectory / "OPENING.PSS";
        std::error_code error;
        std::filesystem::create_directories(movieDirectory, error);
        if (!expect(!error, "could not create the temporary CD root"))
            return false;
        {
            std::ofstream movie(moviePath, std::ios::binary);
            movie.write("PSS!", 4);
        }

        CdRootHost host(root);
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();
        IopCdvd cdvd(host, memory, kernel);
        cdvd.reset();

        constexpr uint32_t resultAddress = 0x2400u;
        constexpr uint32_t pathAddress = 0x2480u;
        const char path[] = "cdrom0:\\movie\\opening.pss;1";
        (void)memory.writeRam(pathAddress, path, sizeof(path));

        IopCpuState cpu{};
        cpu.gpr[4] = resultAddress;
        cpu.gpr[5] = pathAddress;
        const bool handled = cdvd.dispatchImport(10u, cpu);
        const bool passed =
            expect(handled, "cdvdman:10 was not handled") &&
            expect(cpu.gpr[2] == 1u, "sceCdSearchFile did not find a case-insensitive ISO path") &&
            expect(memory.read32(resultAddress) >= 20u, "sceCdSearchFile returned an invalid LSN") &&
            expect(memory.read32(resultAddress + 4u) == 4u, "sceCdSearchFile returned the wrong size") &&
            expect(memory.readString(resultAddress + 8u, 16u) == "OPENING.PSS",
                   "sceCdSearchFile returned the wrong file name");

        std::filesystem::remove_all(root, error);
        return passed;
    }

    bool testVblankHandler()
    {
        IopMemory memory;
        IopKernel kernel(memory);
        IopVblank vblank(kernel);
        IopCpuState cpu{};
        cpu.gpr[4] = 0u; // vblank start
        cpu.gpr[5] = 0x10u;
        cpu.gpr[6] = 0x12340u;
        cpu.gpr[7] = 0x45670u;
        cpu.gpr[28] = 0x89AB0u;
        if (!expect(vblank.dispatchImport(8u, cpu, 100u) && cpu.gpr[2] == 0u, "RegisterVblankHandler failed"))
            return false;

        const uint64_t first = vblank.nextEventCycle(UINT64_MAX);
        RecordingExecutor executor;
        executor.callbackResult = 1u;
        vblank.serviceDue(first - 1u, executor);
        if (!expect(executor.calls == 0u, "vblank handler ran early"))
            return false;
        vblank.serviceDue(first, executor);
        if (!expect(executor.calls == 1u && executor.lastArgument == 0x45670u && executor.lastGp == 0x89AB0u,
                    "vblank handler was not delivered") ||
            !expect(vblank.nextEventCycle(UINT64_MAX) > first, "vblank handler was not rearmed"))
            return false;

        executor.callbackResult = 0u; // a handler returning zero unregisters itself
        vblank.serviceDue(vblank.nextEventCycle(UINT64_MAX), executor);
        return expect(vblank.nextEventCycle(UINT64_MAX) == UINT64_MAX, "zero return should unregister the handler");
    }

    bool testSpu2VoiceCursor()
    {
        IopMemory memory;
        uint64_t cycles = 0u;
        memory.setClock(&cycles);
        constexpr uint32_t spu = IopSpu2::Base;

        // Two ADPCM blocks at word 0x100: a loop start, then end and repeat.
        memory.write16(spu + 0x1A8u, 0u);
        memory.write16(spu + 0x1AAu, 0x100u);
        for (uint32_t word = 0u; word < 16u; ++word)
            memory.write16(spu + 0x1ACu, word == 0u ? 0x0400u : (word == 8u ? 0x0300u : 0u));

        memory.write16(spu + 0x004u, 0x1000u); // voice 0 at 48 kHz
        memory.write16(spu + 0x1C0u, 0u);      // SSA
        memory.write16(spu + 0x1C2u, 0x100u);
        memory.write16(spu + 0x1A0u, 1u);      // key on

        cycles = 28u * IopSpu2::IopCyclesPerSample;
        if (!expect(memory.read16(spu + 0x1CAu) == 0x109u, "NAX did not move to the second block") ||
            !expect(memory.read16(spu + 0x00Au) != 0u, "ENVX should show a playing voice"))
            return false;

        cycles *= 2u;
        if (!expect(memory.read16(spu + 0x1CAu) == 0x101u, "the voice did not loop") ||
            !expect((memory.read16(spu + 0x340u) & 1u) != 0u, "ENDX was not set at the loop end"))
            return false;

        memory.write16(spu + 0x1A4u, 1u); // key off
        if (!expect(memory.read16(spu + 0x00Au) != 0u,
                    "ADSR release should not stop the voice immediately"))
            return false;
        cycles += 4u * IopSpu2::IopCyclesPerSample;
        return expect(memory.read16(spu + 0x00Au) == 0u,
                      "ADSR release did not finish");
    }

    bool testSpu2AdpcmMixing()
    {
        IopSpu2 spu2;
        uint64_t cycles = 0u;
        spu2.setClock(&cycles);
        constexpr uint32_t spu = IopSpu2::Base;

        spu2.write16(spu + 0x1A8u, 0u);
        spu2.write16(spu + 0x1AAu, 0x200u);
        spu2.write16(spu + 0x1ACu, 0x0100u);
        for (uint32_t word = 0u; word < 7u; ++word)
            spu2.write16(spu + 0x1ACu, 0x1111u);

        spu2.write16(spu + 0x000u, 0x3FFFu);
        spu2.write16(spu + 0x002u, 0x3FFFu);
        spu2.write16(spu + 0x004u, 0x1000u);
        spu2.write16(spu + 0x006u, 0x000Fu);
        spu2.write16(spu + 0x1C0u, 0u);
        spu2.write16(spu + 0x1C2u, 0x200u);
        spu2.write16(spu + 0x1A0u, 1u);

        cycles = 32u * IopSpu2::IopCyclesPerSample;
        spu2.advance();
        const std::vector<int16_t> audio = spu2.takeAudio();
        if (!expect(audio.size() == 64u, "SPU2 did not render 32 stereo frames"))
            return false;

        const bool audible = std::any_of(audio.begin(), audio.end(), [](int16_t sample)
        {
            return sample != 0;
        });
        if (!expect(audible, "SPU2 ADPCM voice rendered only silence"))
            return false;
        for (size_t frame = 0u; frame < audio.size() / 2u; ++frame)
        {
            if (!expect(audio[frame * 2u] == audio[frame * 2u + 1u],
                        "equal voice volumes produced unequal stereo output"))
                return false;
        }
        return expect((spu2.read16(spu + 0x340u) & 1u) != 0u,
                      "non-repeating ADPCM end did not set ENDX");
    }

    bool testSpu2AutoDmaMixing()
    {
        IopSpu2 spu2;
        uint64_t cycles = 0u;
        spu2.setClock(&cycles);
        constexpr uint32_t spu = IopSpu2::Base;

        std::vector<uint8_t> block(1024u);
        for (size_t frame = 0u; frame < 256u; ++frame)
        {
            const int16_t left = 1000;
            const int16_t right = -1000;
            std::memcpy(block.data() + frame * sizeof(int16_t),
                        &left,
                        sizeof(left));
            std::memcpy(block.data() + 512u + frame * sizeof(int16_t),
                        &right,
                        sizeof(right));
        }

        spu2.write16(spu + 0x1B0u, 1u);
        spu2.dmaWrite(0u, block);
        cycles = 4u * IopSpu2::IopCyclesPerSample;
        spu2.advance();
        const std::vector<int16_t> audio = spu2.takeAudio();
        if (!expect(audio.size() == 8u, "AutoDMA did not render four stereo frames"))
            return false;
        for (size_t frame = 0u; frame < audio.size() / 2u; ++frame)
        {
            if (!expect(audio[frame * 2u] > 900,
                        "AutoDMA left channel was not mixed") ||
                !expect(audio[frame * 2u + 1u] < -900,
                        "AutoDMA right channel was not mixed"))
                return false;
        }
        return true;
    }

    bool testTimrmanPeriodicCallback()
    {
        IopTimrman timrman;
        timrman.reset();
        IopCpuState cpu{};

        cpu.gpr[4] = 1u; // SYSCLK
        cpu.gpr[5] = 32u;
        cpu.gpr[6] = 1u;
        if (!expect(timrman.dispatchImport(4u, cpu, 100u), "AllocHardTimer was not handled") ||
            !expect(static_cast<int32_t>(cpu.gpr[2]) > 0, "AllocHardTimer did not allocate a 32-bit timer"))
            return false;
        const uint32_t timerId = cpu.gpr[2];

        cpu = {};
        cpu.gpr[4] = timerId;
        cpu.gpr[5] = 100u;
        cpu.gpr[6] = 0x12340u;
        cpu.gpr[7] = 0x45670u;
        cpu.gpr[28] = 0x89AB0u;
        if (!expect(timrman.dispatchImport(20u, cpu, 100u), "SetTimerHandler was not handled") ||
            !expect(cpu.gpr[2] == 0u, "SetTimerHandler failed"))
            return false;

        cpu = {};
        cpu.gpr[4] = timerId;
        cpu.gpr[5] = 1u;
        cpu.gpr[6] = 0u;
        cpu.gpr[7] = 1u;
        if (!expect(timrman.dispatchImport(22u, cpu, 100u), "SetupHardTimer was not handled") ||
            !expect(cpu.gpr[2] == 0u, "SetupHardTimer failed"))
            return false;

        cpu = {};
        cpu.gpr[4] = timerId;
        if (!expect(timrman.dispatchImport(23u, cpu, 100u), "StartHardTimer was not handled") ||
            !expect(cpu.gpr[2] == 0u, "StartHardTimer failed") ||
            !expect(timrman.nextEventCycle(1000u) == 200u, "timer compare was scheduled at the wrong cycle"))
            return false;

        RecordingExecutor executor;
        executor.callbackResult = 100u;
        timrman.serviceDue(199u, executor);
        if (!expect(executor.calls == 0u, "timer callback ran too early"))
            return false;
        timrman.serviceDue(200u, executor);
        return expect(executor.calls == 1u, "timer callback did not run") &&
               expect(executor.lastAddress == 0x12340u, "timer called the wrong handler") &&
               expect(executor.lastArgument == 0x45670u, "timer passed the wrong common argument") &&
               expect(executor.lastGp == 0x89AB0u, "timer callback lost the registering module GP") &&
               expect(timrman.nextEventCycle(1000u) == 300u, "timer callback return did not rearm compare");
    }

    bool testStdioPrintfFormatting()
    {
        NullHost host;
        IopMemory memory;
        IopStdio stdio(host, memory);

        constexpr uint32_t formatAddress = 0x2000u;
        constexpr uint32_t stringAddress = 0x2100u;
        constexpr uint32_t stackAddress = 0x2200u;
        constexpr char format[] = "error %d -> %u, %08x, %s, %u";
        constexpr char text[] = "ready";
        (void)memory.writeRam(formatAddress, format, sizeof(format));
        (void)memory.writeRam(stringAddress, text, sizeof(text));
        memory.write32(stackAddress + 16u, stringAddress);
        memory.write32(stackAddress + 20u, 55u);

        IopCpuState cpu{};
        cpu.gpr[4] = formatAddress;
        cpu.gpr[5] = static_cast<uint32_t>(-7);
        cpu.gpr[6] = 12u;
        cpu.gpr[7] = 0xABCDu;
        cpu.gpr[29] = stackAddress;

        constexpr std::string_view expected =
            "[IOP printf] error -7 -> 12, 0000abcd, ready, 55";
        return expect(stdio.dispatchImport(4u, cpu), "stdio:4 was not handled") &&
               expect(host.logs.size() == 1u, "printf did not emit exactly one log") &&
               expect(host.logs.front() == expected, "printf did not format guest varargs") &&
               expect(cpu.gpr[2] == expected.size() - std::string_view("[IOP printf] ").size(),
                      "printf returned the wrong formatted length");
    }

    bool testDetachedSemaphoreWaitFailsExplicitly()
    {
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();

        constexpr uint32_t descriptor = 0x2300u;
        memory.write32(descriptor + 8u, 0u);
        memory.write32(descriptor + 12u, 1u);

        IopCpuState cpu{};
        cpu.gpr[4] = descriptor;
        if (!expect(kernel.dispatchSemaphoreImport(4u, cpu),
                    "CreateSema was not handled"))
            return false;
        const uint32_t semaphoreId = cpu.gpr[2];

        cpu = {};
        cpu.gpr[2] = 0x60000u;
        cpu.gpr[4] = semaphoreId;
        return expect(kernel.dispatchSemaphoreImport(8u, cpu),
                      "WaitSema was not handled") &&
               expect(cpu.gpr[2] == 0xFFFFFFFFu,
                      "detached WaitSema preserved a stale return value");
    }

    bool hasLogContaining(const NullHost &host, std::string_view text)
    {
        return std::any_of(host.logs.begin(), host.logs.end(),
                           [&](const std::string &line)
                           { return line.find(text) != std::string::npos; });
    }

    bool testIopHeapReusesFreedBlocks()
    {
        constexpr uint32_t kHeapSize = IopMemory::HeapLimit - IopMemory::HeapBase;
        IopMemory memory;

        // Transient blocks must not leak address space: churn far more than
        // the whole heap through allocate/free.
        const uint32_t first = memory.allocate(0x1Cu, 16u);
        if (!expect(first == IopMemory::HeapBase, "first heap block was not at HeapBase") ||
            !expect(memory.freeAllocation(first), "first heap block could not be freed"))
            return false;
        for (uint32_t i = 0u; i < 4u * kHeapSize / 0x20u; ++i)
        {
            const uint32_t address = memory.allocate(0x1Cu, 16u);
            if (!expect(address == first, "freed heap block was not reused") ||
                !expect(memory.freeAllocation(address), "churned heap block could not be freed"))
                return false;
        }
        if (!expect(memory.maxFreeMemory() == kHeapSize &&
                        memory.totalFreeMemory() == kHeapSize,
                    "empty heap did not report all memory free"))
            return false;

        // A hole left by a freed block is reused first fit.
        const uint32_t a = memory.allocate(0x10000u);
        const uint32_t b = memory.allocate(0x10000u);
        const uint32_t c = memory.allocate(0x10000u);
        if (!expect(a != 0u && b == a + 0x10000u && c == b + 0x10000u,
                    "sequential heap blocks were not contiguous") ||
            !expect(memory.freeAllocation(b), "middle heap block could not be freed"))
            return false;
        if (!expect(memory.totalFreeMemory() == kHeapSize - 0x20000u,
                    "QueryTotalFreeMemSize did not count the hole") ||
            !expect(memory.maxFreeMemory() == kHeapSize - 0x30000u,
                    "QueryMaxFreeMemSize did not report the largest gap"))
            return false;
        const uint32_t small = memory.allocate(0x8000u);
        if (!expect(small == b, "first fit did not reuse the freed hole"))
            return false;

        // ALLOC_LAST takes the top of the heap.
        const uint32_t top = memory.allocateLast(0x1000u);
        if (!expect(top == IopMemory::HeapLimit - 0x1000u,
                    "allocateLast did not take the top of the heap"))
            return false;

        // Exhaust the heap, then free one block: it must be allocatable again.
        std::vector<uint32_t> blocks;
        for (;;)
        {
            const uint32_t address = memory.allocate(0x4000u);
            if (address == 0u)
                break;
            blocks.push_back(address);
        }
        if (!expect(!blocks.empty(), "heap fill allocated nothing") ||
            !expect(memory.maxFreeMemory() < 0x4000u, "heap fill stopped early"))
            return false;
        const uint32_t released = blocks[blocks.size() / 2u];
        if (!expect(memory.freeAllocation(released), "filled heap block could not be freed") ||
            !expect(memory.allocate(0x4000u) == released,
                    "exhausted heap did not recover a freed block"))
            return false;

        // Fixed (ALLOC_ADDRESS) allocations reject overlaps and out-of-heap ranges.
        return expect(memory.allocate(0x10u, 16u, a) == 0u,
                      "fixed allocation overlapped a live block") &&
               expect(memory.allocate(0x10u, 16u, IopMemory::HeapLimit - 0x8u) == 0u,
                      "fixed allocation ran past HeapLimit") &&
               expect(memory.allocate(0xFFFFFFF0u) == 0u,
                      "oversized allocation did not fail");
    }

    bool testSysmemAllocationModes()
    {
        NullHost host;
        IopMemory memory;
        IopSysmem sysmem(host, memory);
        const auto call = [&](uint16_t ordinal, uint32_t a0, uint32_t a1 = 0u, uint32_t a2 = 0u)
        {
            IopCpuState cpu{};
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            cpu.gpr[6] = a2;
            return sysmem.dispatchImport(ordinal, cpu) ? cpu.gpr[2] : 0xDEADDEADu;
        };

        const uint32_t low = call(4u, 0u, 0x1000u);
        const uint32_t high = call(4u, 1u, 0x1000u);
        const uint32_t fixed = call(4u, 2u, 0x100u, 0x00150000u);
        if (!expect(low == IopMemory::HeapBase, "ALLOC_FIRST did not use the bottom of the heap") ||
            !expect(high == IopMemory::HeapLimit - 0x1000u, "ALLOC_LAST did not use the top of the heap") ||
            !expect(fixed == 0x00150000u, "ALLOC_ADDRESS did not use the requested address"))
            return false;

        // Fragment the heap so the largest and total free sizes differ.
        constexpr uint32_t kHeapSize = IopMemory::HeapLimit - IopMemory::HeapBase;
        const uint32_t expectedTotal = kHeapSize - 0x2100u;
        if (!expect(call(8u, 0u) == expectedTotal, "QueryTotalFreeMemSize mismatch") ||
            !expect(call(7u, 0u) < expectedTotal, "QueryMaxFreeMemSize counted fragmented space"))
            return false;
        if (!expect(call(5u, low) == 0u && call(5u, high) == 0u && call(5u, fixed) == 0u,
                    "FreeSysMemory failed") ||
            !expect(call(7u, 0u) == kHeapSize && call(8u, 0u) == kHeapSize,
                    "freed sysmem blocks were not returned to the heap"))
            return false;

        return expect(call(4u, 0u, kHeapSize + 0x10u) == 0u, "oversized AllocSysMemory succeeded") &&
               expect(hasLogContaining(host, "AllocSysMemory failed"),
                      "AllocSysMemory failure was not logged");
    }

    bool testSifCommandHeapChurnAndBuffers()
    {
        NullHost host;
        IopMemory memory;
        IopKernel kernel(memory);
        kernel.reset();
        IopRpcBridge rpc(host, memory, kernel);
        RecordingExecutor executor;
        const auto call = [&](uint16_t ordinal, uint32_t a0, uint32_t a1 = 0u, uint32_t a2 = 0u)
        {
            IopCpuState cpu{};
            cpu.gpr[4] = a0;
            cpu.gpr[5] = a1;
            cpu.gpr[6] = a2;
            return rpc.dispatchSifCmdImport(ordinal, cpu) ? cpu.gpr[2] : 0xDEADDEADu;
        };

        // sceSifSetCmdBuffer / sceSifSetSysCmdBuffer return the previous buffer.
        if (!expect(call(8u, 0x00010300u, 4u) == 0u, "first SetCmdBuffer did not return 0") ||
            !expect(call(8u, 0x00010400u, 4u) == 0x00010300u,
                    "SetCmdBuffer did not return the previous buffer") ||
            !expect(call(9u, 0x00010500u, 4u) == 0u, "first SetSysCmdBuffer did not return 0") ||
            !expect(call(9u, 0x00010600u, 4u) == 0x00010500u,
                    "SetSysCmdBuffer did not return the previous buffer"))
            return false;

        constexpr uint32_t handler = 0x00011000u;
        if (!expect(call(10u, 0u, handler, 0x1234u) == 0u, "AddCmdHandler failed"))
            return false;

        // Far more packets than fit in the heap without reuse.
        constexpr uint32_t kHeapSize = IopMemory::HeapLimit - IopMemory::HeapBase;
        const std::array<uint32_t, 7> packet{0x0000001Cu, 0x00138700u, 0u, 1u, 2u, 3u, 4u};
        uint32_t packetAddress = 0u;
        const size_t blocksBefore = memory.allocationCount();
        for (uint32_t i = 0u; i < 4u * kHeapSize / 0x20u; ++i)
        {
            if (!expect(rpc.handleSifCommand(0u, packet.data(), sizeof(packet), executor),
                        "SIF command failed during heap churn"))
                return false;
            if (i == 0u)
                packetAddress = executor.lastArgument;
            if (!expect(executor.lastAddress == handler && executor.lastArgument == packetAddress,
                        "SIF command packet block was not reused"))
                return false;
        }
        if (!expect(memory.allocationCount() == blocksBefore, "SIF command packets leaked heap blocks"))
            return false;

        // With the heap exhausted, the failure is reported as an allocation failure.
        std::vector<uint32_t> blocks;
        while (const uint32_t address = memory.allocate(0x100u))
            blocks.push_back(address);
        while (const uint32_t address = memory.allocate(0x10u))
            blocks.push_back(address);
        if (!expect(!rpc.handleSifCommand(0u, packet.data(), sizeof(packet), executor),
                    "SIF command succeeded on an exhausted heap") ||
            !expect(hasLogContaining(host, "reason=packet-alloc-failed"),
                    "exhausted-heap SIF failure was not reported as an allocation failure"))
            return false;
        for (const uint32_t address : blocks)
            static_cast<void>(memory.freeAllocation(address));

        // A removed handler is reported separately, and ExitCmd is logged.
        if (!expect(call(11u, 0u) == 0u, "RemoveCmdHandler failed") ||
            !expect(!rpc.handleSifCommand(0u, packet.data(), sizeof(packet), executor),
                    "removed SIF command handler was dispatched") ||
            !expect(hasLogContaining(host, "reason=no-handler"),
                    "missing SIF handler was not reported"))
            return false;
        static_cast<void>(call(10u, 0u, handler, 0u));
        static_cast<void>(call(5u, 0u));
        return expect(hasLogContaining(host, "sceSifExitCmd cleared 1 command handler"),
                      "ExitCmd clearing the handler table was not logged");
    }
}

int main()
{
    if (!testLoadcoreRebootLibraryMode() || !testCdvdSpecialControl() || !testCdvdSearchFile() ||
        !testTimrmanPeriodicCallback() || !testVblankHandler() || !testSpu2VoiceCursor() ||
        !testSpu2AdpcmMixing() || !testSpu2AutoDmaMixing() ||
        !testStdioPrintfFormatting() ||
        !testDetachedSemaphoreWaitFailsExplicitly() ||
        !testIopHeapReusesFreedBlocks() ||
        !testSysmemAllocationModes() ||
        !testSifCommandHeapChurnAndBuffers())
        return 1;
    std::cout << "ps2xIOP import tests passed\n";
    return 0;
}
