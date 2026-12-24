using System.Globalization;
using System.Runtime.InteropServices;

namespace NeuralTelemetry.Core;

/// <summary>One physical GPU and its latest Windows counter values (NaN when unavailable).</summary>
public sealed class GpuAdapter
{
    public string Name = "", Vendor = "OTHER";
    public string? Luid;      // as written in counter instance names; null if Windows does not list the GPU (NVIDIA TCC mode)
    public int Bus = -1;      // PCI bus, -1 if unknown
    public double TotalGb = double.NaN, UsedGb = double.NaN, Utilization = double.NaN;
    public Nvml Nvml = Nvml.None;
}

/// <summary>
/// Vendor-neutral GPU source: DXGI lists the adapters, PDH performance counters (what Task Manager shows) give their load.
/// Unavailable values are NaN and nothing throws. <see cref="Collect"/> is slow and must stay on one background thread.
/// </summary>
public sealed unsafe class GpuCounters : IDisposable
{
    private const uint VendorMicrosoft = 0x1414, FlagSoftware = 2, AdapterAddress = 6;
    private const uint FmtDoubleNoCap = 0x200 | 0x8000, MoreData = 0x800007D2;

    [StructLayout(LayoutKind.Sequential)]
    private struct AdapterDesc1
    {
        public fixed char Description[128];
        public uint VendorId, DeviceId, SubSysId, Revision;
        public nuint DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public uint LuidLow;
        public int LuidHigh;
        public uint Flags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct CounterValue { public uint Status; public double Value; }

    [StructLayout(LayoutKind.Sequential)]
    private struct CounterItem { public char* Name; public CounterValue Value; }

    [StructLayout(LayoutKind.Sequential)]
    private struct OpenAdapter { public uint LuidLow; public int LuidHigh; public uint Adapter; }

    [StructLayout(LayoutKind.Sequential)]
    private struct QueryAdapter { public uint Adapter, Type; public void* Data; public uint Size; }

    [DllImport("gdi32.dll")] private static extern int D3DKMTOpenAdapterFromLuid(OpenAdapter* open);
    [DllImport("gdi32.dll")] private static extern int D3DKMTQueryAdapterInfo(QueryAdapter* query);
    [DllImport("gdi32.dll")] private static extern int D3DKMTCloseAdapter(uint* adapter);
    [DllImport("dxgi.dll")] private static extern int CreateDXGIFactory1(in Guid iid, out nint factory);
    [DllImport("pdh.dll")] private static extern uint PdhOpenQueryW(nint source, nint user, out nint query);
    // English names work on every Windows language, unlike PdhAddCounterW.
    [DllImport("pdh.dll", CharSet = CharSet.Unicode)] private static extern uint PdhAddEnglishCounterW(nint query, string path, nint user, out nint counter);
    [DllImport("pdh.dll")] private static extern uint PdhCollectQueryData(nint query);
    [DllImport("pdh.dll")] private static extern uint PdhGetFormattedCounterArrayW(nint counter, uint format, ref uint size, out uint count, byte* items);
    [DllImport("pdh.dll")] private static extern uint PdhCloseQuery(nint query);

    private nint _query, _memory, _engines, _processes;
    private byte[] _buf = new byte[64 * 1024];

    public List<GpuAdapter> Adapters { get; } = [];
    /// <summary>Dedicated bytes per process id on the monitored adapter.</summary>
    public Dictionary<uint, double> VramByPid { get; } = new();

    public GpuCounters()
    {
        try
        {
            if (CreateDXGIFactory1(new Guid("770aae78-f26f-4dba-a829-253c83d1b387"), out nint factory) < 0) return;
            // Vtable slots: IUnknown.Release = 2, IDXGIFactory1.EnumAdapters1 = 12, IDXGIAdapter1.GetDesc1 = 10
            var enumAdapters = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)(*(nint**)factory)[12];
            nint adapter;
            for (uint i = 0; enumAdapters(factory, i, &adapter) >= 0; i++)
            {
                AdapterDesc1 d;
                int hr = ((delegate* unmanaged[Stdcall]<nint, AdapterDesc1*, int>)(*(nint**)adapter)[10])(adapter, &d);
                Release(adapter);
                // Microsoft adapters are the software renderer and the remote desktop display.
                if (hr < 0 || (d.Flags & FlagSoftware) != 0 || d.VendorId == VendorMicrosoft) continue;

                Adapters.Add(new GpuAdapter
                {
                    Name = new string(d.Description).Trim(),
                    Vendor = d.VendorId switch { 0x10DE => "NVIDIA", 0x1002 => "AMD", 0x8086 => "INTEL", _ => "OTHER" },
                    TotalGb = d.DedicatedVideoMemory > 0 ? d.DedicatedVideoMemory / 1073741824.0 : double.NaN,
                    Luid = $"luid_0x{d.LuidHigh:X8}_0x{d.LuidLow:X8}_",
                    Bus = PciBus(d.LuidLow, d.LuidHigh),
                });
            }
            Release(factory);
        }
        catch (Exception) { }
    }

    private static int PciBus(uint luidLow, int luidHigh)
    {
        var open = new OpenAdapter { LuidLow = luidLow, LuidHigh = luidHigh };
        if (D3DKMTOpenAdapterFromLuid(&open) != 0) return -1;
        uint* address = stackalloc uint[3]; // bus, device, function
        var query = new QueryAdapter { Adapter = open.Adapter, Type = AdapterAddress, Data = address, Size = 12 };
        int status = D3DKMTQueryAdapterInfo(&query);
        D3DKMTCloseAdapter(&open.Adapter);
        return status == 0 ? (int)address[0] : -1;
    }

    private static void Release(nint com) => ((delegate* unmanaged[Stdcall]<nint, uint>)(*(nint**)com)[2])(com);

    public void Collect(GpuAdapter monitored)
    {
        if (_query == 0)
        {
            if (PdhOpenQueryW(0, 0, out _query) != 0) { _query = 0; return; }
            PdhAddEnglishCounterW(_query, @"\GPU Process Memory(*)\Dedicated Usage", 0, out _processes);
            PdhAddEnglishCounterW(_query, @"\GPU Adapter Memory(*)\Dedicated Usage", 0, out _memory);
            PdhAddEnglishCounterW(_query, @"\GPU Engine(*)\Utilization Percentage", 0, out _engines);
        }
        bool ok = PdhCollectQueryData(_query) == 0;

        VramByPid.Clear();
        if (ok && Read(_processes, monitored.Luid, beforeLuid: true) is { } procs)
            foreach (var (key, bytes) in procs) // "pid_1234_"
                if (uint.TryParse(key.AsSpan(4).TrimEnd('_'), NumberStyles.None, CultureInfo.InvariantCulture, out uint pid))
                    VramByPid[pid] = bytes;

        foreach (var a in Adapters)
        {
            var memory = ok ? Read(_memory, a.Luid, beforeLuid: false) : null;
            a.UsedGb = memory is { Count: > 0 } ? memory.Values.Sum() / 1073741824.0 : double.NaN;
            // Engines (3D, copy, video...) run in parallel, so like Task Manager the busiest one is the GPU load.
            var engines = ok ? Read(_engines, a.Luid, beforeLuid: false) : null;
            a.Utilization = engines == null ? double.NaN : Math.Clamp(engines.Values.DefaultIfEmpty(0).Max(), 0, 100);
        }
    }

    /// <summary>
    /// Sums one adapter's instances of a counter by the part of the instance name before ("pid_1_") or after
    /// ("phys_0_eng_0_engtype_3D") the LUID. Null if the counter has no data, as rates do on the first collection.
    /// </summary>
    private Dictionary<string, double>? Read(nint counter, string? luid, bool beforeLuid)
    {
        if (counter == 0 || luid == null) return null;
        while (true)
        {
            uint size = (uint)_buf.Length;
            fixed (byte* p = _buf)
            {
                uint status = PdhGetFormattedCounterArrayW(counter, FmtDoubleNoCap, ref size, out uint count, p);
                if (status == 0)
                {
                    var sums = new Dictionary<string, double>();
                    var items = (CounterItem*)p;
                    for (uint i = 0; i < count; i++)
                    {
                        if (items[i].Value.Status > 1) continue; // 0 = valid, 1 = new data
                        var name = MemoryMarshal.CreateReadOnlySpanFromNullTerminated(items[i].Name);
                        int at = name.IndexOf(luid, StringComparison.OrdinalIgnoreCase);
                        if (at < 0) continue;
                        var part = beforeLuid ? name[..at] : name[(at + luid.Length)..];
                        int dup = part.IndexOf('#'); // PDH appends "#1" to repeated instance names
                        string key = (dup < 0 ? part : part[..dup]).ToString();
                        sums[key] = sums.GetValueOrDefault(key) + items[i].Value.Value;
                    }
                    return sums;
                }
                if (status != MoreData || size <= _buf.Length) return null;
            }
            _buf = new byte[size * 2];
        }
    }

    public void Dispose()
    {
        if (_query != 0) PdhCloseQuery(_query);
        _query = 0;
    }
}
