using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32;
using Microsoft.Win32.SafeHandles;

namespace NeuralTelemetry.Core;

/// <summary>
/// Samples GPU + RAM + CPU every 50 ms on a dedicated thread and raises <see cref="Sampled"/> from it.
/// The monitored GPU is read through NVML if it is an NVIDIA card, else through the Windows counters (<see cref="GpuCounters"/>).
/// Slow reads (Windows counters, the other GPUs, PCIe throughput, which blocks ~40 ms, fan speed, LLM process memory) run on a
/// second thread and the fast loop reuses their latest values.
/// NEURAL_GPU_SOURCE=windows skips NVML, NEURAL_GPU_SOURCE=none simulates a PC without a GPU.
/// </summary>
public sealed class HardwareSampler : IDisposable
{
    public const int PeriodMs = 50;

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length, MemoryLoad;
        public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll")] private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);
    [DllImport("kernel32.dll")] private static extern bool GetSystemTimes(out long idle, out long kernel, out long user);
    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessMemoryCounters
    {
        public uint Cb, PageFaultCount;
        public nuint PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage,
            QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage, PagefileUsage, PeakPagefileUsage;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private unsafe struct ProcessEntry32
    {
        public uint Size, Usage, ProcessId;
        public nuint DefaultHeapId;
        public uint ModuleId, Threads, ParentProcessId;
        public int PriClassBase;
        public uint Flags;
        public fixed char ExeFile[260];
    }

    private const uint SnapProcess = 0x2;
    [DllImport("kernel32.dll")] private static extern nint CreateToolhelp32Snapshot(uint flags, uint pid);
    [DllImport("kernel32.dll")] private static extern bool Process32FirstW(nint snap, ref ProcessEntry32 e);
    [DllImport("kernel32.dll")] private static extern bool Process32NextW(nint snap, ref ProcessEntry32 e);
    [DllImport("kernel32.dll")] private static extern bool CloseHandle(nint h);

    private const uint ProcessQueryLimitedInformation = 0x1000;
    [DllImport("kernel32.dll", SetLastError = true)] private static extern SafeProcessHandle OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll")] private static extern bool K32GetProcessMemoryInfo(SafeProcessHandle process, ref ProcessMemoryCounters counters, uint cb);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern unsafe bool QueryFullProcessImageNameW(SafeProcessHandle process, uint flags, char* path, ref uint size);
    [DllImport("winmm.dll")] private static extern uint timeBeginPeriod(uint ms);
    [DllImport("winmm.dll")] private static extern uint timeEndPeriod(uint ms);

    private readonly Func<double> _clock;
    private readonly Nvml _nvml;
    private readonly GpuCounters? _counters;
    private readonly GpuAdapter? _monitored; // null if there is no GPU
    private readonly ManualResetEvent _stop = new(false);
    private readonly Thread _fast, _slow;
    private int _started, _disposed;

    // Written by the slow thread, read by the fast one.
    private double _pcieRx = double.NaN, _pcieTx = double.NaN, _llmRamGb, _powerLimitW = double.NaN, _fanPct = double.NaN;
    private double _countersUsedGb = double.NaN, _countersUtil = double.NaN;
    private volatile IReadOnlyList<GpuProc> _gpuProcs = [];
    private volatile IReadOnlyList<GpuInfo> _gpus = [];

    private long _prevIdle, _prevKernel, _prevUser;
    private double _cpuPct;

    public event Action<HwSample>? Sampled;

    public string GpuName { get; }
    public string GpuSource { get; }
    public string CpuName { get; } = "Unknown CPU";
    public IReadOnlyList<GpuInfo> Gpus => _gpus;
    public IReadOnlyList<GpuProc> GpuProcs => _gpuProcs;
    public long TickCount { get; private set; }
    public double LastTickMs { get; private set; }
    public double MaxTickMs { get; private set; }

    /// <param name="gpu">Name of the GPU to monitor. Empty or unknown: the one with the most dedicated memory.</param>
    public HardwareSampler(Func<double> clock, string gpu)
    {
        _clock = clock;
        string? forced = Environment.GetEnvironmentVariable("NEURAL_GPU_SOURCE")?.Trim().ToLowerInvariant();
        if (forced != "none")
        {
            _counters = new GpuCounters();
            var all = _counters.Adapters;
            if (forced != "windows") AttachNvml(all);
            all.Sort((a, b) => a.Bus.CompareTo(b.Bus)); // DXGI order follows the primary display, " #2" must not
            foreach (var twins in all.GroupBy(a => a.Name).ToList())
                foreach (var (n, a) in twins.Index().Skip(1)) a.Name += $" #{n + 1}";
            _monitored = all.Find(a => a.Name.Equals(gpu?.Trim(), StringComparison.OrdinalIgnoreCase)) ?? all.MaxBy(a => a.TotalGb);
        }
        _nvml = _monitored?.Nvml ?? Nvml.None;
        GpuName = _monitored?.Name ?? "No GPU detected";
        GpuSource = _monitored == null ? "NONE" : _nvml.Ok ? "NVML" : "WINDOWS";
        RefreshGpus(); // names and sizes are known before the first slow read
        try
        {
            if (Registry.GetValue(@"HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", null) is string cpu)
                CpuName = cpu.Trim();
        }
        catch (Exception) { }
        _fast = new Thread(FastLoop) { IsBackground = true, Priority = ThreadPriority.AboveNormal, Name = "HwSampler" };
        _slow = new Thread(SlowLoop) { IsBackground = true, Name = "HwSampler.Slow" };
    }

    private static void AttachNvml(List<GpuAdapter> all)
    {
        for (uint i = 0; ; i++)
        {
            var nvml = new Nvml(i);
            if (!nvml.Ok) return;
            // shortcut: the PCI domain is ignored, compare it too if a multi-domain workstation ever mixes up its cards
            var a = all.Find(a => a.Vendor == "NVIDIA" && !a.Nvml.Ok && (a.Bus < 0 || nvml.Bus < 0 ? a.Name == nvml.Name : a.Bus == nvml.Bus));
            if (a == null)
            {
                nvml.TryGetMemory(out _, out double total);
                all.Add(a = new GpuAdapter { Name = nvml.Name, Vendor = "NVIDIA", Bus = nvml.Bus, TotalGb = total });
            }
            a.Nvml = nvml;
        }
    }

    public void Start()
    {
        if (Interlocked.Exchange(ref _started, 1) != 0) return;
        _fast.Start();
        _slow.Start();
    }

    private void FastLoop()
    {
        timeBeginPeriod(1); // default 15.6 ms timer resolution would make 50 ms waits jitter badly
        try
        {
            GetSystemTimes(out _prevIdle, out _prevKernel, out _prevUser);
            long period = Stopwatch.Frequency * PeriodMs / 1000;
            long next = Stopwatch.GetTimestamp();
            while (true)
            {
                long t0 = Stopwatch.GetTimestamp();
                HwSample? s = null;
                try { s = Sample(); } catch (Exception) { }
                double ms = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
                LastTickMs = ms;
                if (TickCount > 0 && ms > MaxTickMs) MaxTickMs = ms; // first tick pays JIT
                TickCount++;
                if (s != null)
                    try { Sampled?.Invoke(s); } catch (Exception) { }

                next += period;
                long now = Stopwatch.GetTimestamp();
                if (now - next > period) next = now; // fell behind (sleep/suspend): resync instead of bursting
                int waitMs = (int)((next - now) * 1000 / Stopwatch.Frequency);
                if (_stop.WaitOne(Math.Max(waitMs, 0))) return;
            }
        }
        finally { timeEndPeriod(1); }
    }

    private HwSample Sample()
    {
        _nvml.TryGetMemory(out double vramUsed, out double vramTotal);
        _nvml.TryGetUtilization(out double gpu, out double memCtrl);
        if (GpuSource == "WINDOWS")
        {
            vramUsed = Volatile.Read(ref _countersUsedGb);
            vramTotal = _monitored!.TotalGb;
            gpu = Volatile.Read(ref _countersUtil);
        }

        var ms = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        double ramTotal = double.NaN, ramUsed = double.NaN;
        if (GlobalMemoryStatusEx(ref ms))
        {
            ramTotal = ms.TotalPhys / 1073741824.0;
            ramUsed = (ms.TotalPhys - ms.AvailPhys) / 1073741824.0;
        }

        if (GetSystemTimes(out long idle, out long kernel, out long user))
        {
            long total = (kernel - _prevKernel) + (user - _prevUser); // kernel time includes idle
            if (total > 0) _cpuPct = Math.Clamp(100.0 * (total - (idle - _prevIdle)) / total, 0, 100);
            _prevIdle = idle; _prevKernel = kernel; _prevUser = user;
        }

        return new HwSample(
            _clock(),
            vramUsed, vramTotal, gpu, memCtrl,
            _nvml.TempC(), _nvml.PowerW(), Volatile.Read(ref _powerLimitW),
            _nvml.ClockMhz(Nvml.ClockSm), _nvml.ClockMhz(Nvml.ClockMem),
            Volatile.Read(ref _pcieRx), Volatile.Read(ref _pcieTx),
            Volatile.Read(ref _fanPct),
            ramUsed, ramTotal,
            _cpuPct,
            Volatile.Read(ref _llmRamGb));
    }

    // ~4 Hz: PCIe (2 x ~20 ms blocking), fan, Windows counters if they are the source, LLM working set;
    // process lists + power limit once per second.
    private void SlowLoop()
    {
        var handles = new List<SafeProcessHandle>();
        int i = 0;
        do
        {
            try
            {
                Volatile.Write(ref _pcieRx, _nvml.PcieMBs(Nvml.PcieRx));
                Volatile.Write(ref _pcieTx, _nvml.PcieMBs(Nvml.PcieTx));
                Volatile.Write(ref _fanPct, _nvml.FanPct()); // costs 0.5-4 ms per call, too slow for the fast tick
                bool everySecond = i++ % 4 == 0;
                if (_monitored != null && (everySecond || GpuSource == "WINDOWS"))
                {
                    _counters!.Collect(_monitored);
                    Volatile.Write(ref _countersUsedGb, _monitored.UsedGb);
                    Volatile.Write(ref _countersUtil, _monitored.Utilization);
                }
                if (everySecond)
                {
                    RefreshGpus();
                    Volatile.Write(ref _powerLimitW, _nvml.PowerLimitW());
                    RefreshProcesses(handles);
                }
                // Process.Refresh()+WorkingSet64 snapshots every process on the system (tens of KB per read);
                // GetProcessMemoryInfo on a held handle is allocation-free.
                long bytes = 0;
                var pmc = new ProcessMemoryCounters { Cb = (uint)Marshal.SizeOf<ProcessMemoryCounters>() };
                foreach (var h in handles)
                    if (K32GetProcessMemoryInfo(h, ref pmc, pmc.Cb)) bytes += (long)pmc.WorkingSetSize;
                Volatile.Write(ref _llmRamGb, bytes / 1073741824.0);
            }
            catch (Exception) { }
        } while (!_stop.WaitOne(200));
        foreach (var h in handles) h.Dispose();
    }

    private void RefreshGpus()
    {
        if (_counters == null) return;
        _gpus = _counters.Adapters.Select(a =>
        {
            if (!a.Nvml.TryGetMemory(out double used, out double total)) (used, total) = (a.UsedGb, a.TotalGb);
            if (!a.Nvml.TryGetUtilization(out double util, out _)) util = a.Utilization;
            return new GpuInfo(a.Name, a.Vendor, used, total, util, a.Nvml.TempC(), a.Nvml.PowerW(), a == _monitored);
        }).OrderByDescending(g => g.Monitored).ThenByDescending(g => g.VramTotalGb).ToList();
    }

    // Toolhelp snapshot instead of Process.GetProcesses(), which allocates ~0.5 MB per call.
    private unsafe void RefreshProcesses(List<SafeProcessHandle> handles)
    {
        var procs = new List<GpuProc>();
        foreach (var h in handles) h.Dispose();
        handles.Clear();
        nint snap = CreateToolhelp32Snapshot(SnapProcess, 0);
        if (snap == -1) return;
        try
        {
            var e = new ProcessEntry32 { Size = (uint)sizeof(ProcessEntry32) };
            for (bool ok = Process32FirstW(snap, ref e); ok; ok = Process32NextW(snap, ref e))
            {
                var exe = MemoryMarshal.CreateReadOnlySpanFromNullTerminated(e.ExeFile);
                if (_counters != null && _counters.VramByPid.TryGetValue(e.ProcessId, out double bytes) && bytes >= 1048576
                    && !(bytes > _monitored?.UsedGb * 1073741824.0)) // Windows sometimes keeps counting memory that was freed: nobody uses more than is in use
                    procs.Add(new GpuProc { Pid = (int)e.ProcessId, Name = exe.ToString(), VramMb = bytes / 1048576 });

                bool maybeGpt4All = exe.Equals("chat.exe", StringComparison.OrdinalIgnoreCase);
                if (!maybeGpt4All && !IsLlmServer(exe)) continue;
                var h = OpenProcess(ProcessQueryLimitedInformation, false, e.ProcessId);
                if (h.IsInvalid || (maybeGpt4All && !PathContains(h, "gpt4all"))) h.Dispose(); // access denied: skip it
                else handles.Add(h);
            }
            procs.Sort((a, b) => b.VramMb.CompareTo(a.VramMb));
            _gpuProcs = procs;
        }
        finally { CloseHandle(snap); }
    }

    // "llama" covers llama-server.exe, which also holds the weights for Ollama 0.40+ and Jan.
    // "jan.exe" is the whole name because a "jan" prefix would match unrelated programs.
    private static readonly string[] LlmPrefixes =
        ["ollama", "llama", "LM Studio", "koboldcpp", "jan.exe", "gpt4all", "local-ai", "vllm"];

    /// <summary>Names of the engines found by the backend: their processes count as LLM servers even if this program never heard of them.</summary>
    public string[] Engines { get; set; } = [];

    private bool IsLlmServer(ReadOnlySpan<char> exe)
    {
        foreach (string p in Engines)
            if (exe.StartsWith(p, StringComparison.OrdinalIgnoreCase)) return true;
        foreach (string p in LlmPrefixes)
            if (exe.StartsWith(p, StringComparison.OrdinalIgnoreCase)) return true;
        return exe.Contains(".llamafile", StringComparison.OrdinalIgnoreCase); // shipped as "<model>.llamafile.exe"
    }

    // GPT4All's executable is called just chat.exe, so its install folder has to identify it.
    private static unsafe bool PathContains(SafeProcessHandle process, string text)
    {
        char* path = stackalloc char[1024];
        uint size = 1024;
        return QueryFullProcessImageNameW(process, 0, path, ref size)
            && new ReadOnlySpan<char>(path, (int)size).Contains(text, StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _stop.Set();
        bool joined = (!_fast.IsAlive || _fast.Join(1000)) & (!_slow.IsAlive || _slow.Join(1000));
        if (!joined) return; // a thread is stuck in a driver call: leaking beats a use-after-shutdown
        foreach (var a in _counters?.Adapters ?? []) a.Nvml.Dispose();
        _counters?.Dispose();
        _stop.Dispose();
    }
}
