using System.Runtime.InteropServices;
using System.Text;

namespace NeuralTelemetry.Core;

/// <summary>Minimal NVML wrapper for one NVIDIA GPU. Every read returns NaN (or false) on failure and never throws.</summary>
public sealed unsafe class Nvml : IDisposable
{
    private const string Dll = "nvml.dll";
    public const uint ClockSm = 1, ClockMem = 2;
    public const uint PcieTx = 0, PcieRx = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryV1 { public ulong Total, Free, Used; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryV2 { public uint Version; public ulong Total, Reserved, Free, Used; }

    [StructLayout(LayoutKind.Sequential)]
    private struct Utilization { public uint Gpu, Memory; }

    [StructLayout(LayoutKind.Sequential)]
    private struct PciInfo
    {
        public fixed byte BusIdLegacy[16];
        public uint Domain, Bus, Device, PciDeviceId, PciSubSystemId;
        public fixed byte BusId[32];
    }

    [DllImport(Dll)] private static extern int nvmlInit_v2();
    [DllImport(Dll)] private static extern int nvmlShutdown();
    [DllImport(Dll)] private static extern int nvmlDeviceGetHandleByIndex_v2(uint index, out nint device);
    [DllImport(Dll)] private static extern int nvmlDeviceGetPciInfo_v3(nint device, PciInfo* pci);
    [DllImport(Dll)] private static extern int nvmlDeviceGetName(nint device, byte* name, uint length);
    [DllImport(Dll)] private static extern int nvmlDeviceGetMemoryInfo(nint device, MemoryV1* mem);
    [DllImport(Dll)] private static extern int nvmlDeviceGetMemoryInfo_v2(nint device, MemoryV2* mem);
    [DllImport(Dll)] private static extern int nvmlDeviceGetUtilizationRates(nint device, Utilization* util);
    [DllImport(Dll)] private static extern int nvmlDeviceGetTemperature(nint device, uint sensor, uint* temp);
    [DllImport(Dll)] private static extern int nvmlDeviceGetPowerUsage(nint device, uint* mw);
    [DllImport(Dll)] private static extern int nvmlDeviceGetEnforcedPowerLimit(nint device, uint* mw);
    [DllImport(Dll)] private static extern int nvmlDeviceGetClockInfo(nint device, uint type, uint* mhz);
    [DllImport(Dll)] private static extern int nvmlDeviceGetPcieThroughput(nint device, uint counter, uint* kbs);
    [DllImport(Dll)] private static extern int nvmlDeviceGetFanSpeed(nint device, uint* pct);

    private readonly nint _dev;
    private int _memApi = 2; // 2 = try v2, 1 = v1 only, 0 = memory info unavailable
    private int _disposed;

    public bool Ok { get; }
    public string Name { get; } = "NVIDIA GPU";
    public int Bus { get; } = -1;

    /// <summary>Stands in when there is no NVIDIA GPU: every read is NaN.</summary>
    public static readonly Nvml None = new();
    private Nvml() { }

    /// <summary><see cref="Ok"/> is false past the last GPU. NVML counts init/shutdown pairs, so each instance owns one.</summary>
    public Nvml(uint index)
    {
        try
        {
            if (nvmlInit_v2() != 0) return;
            if (nvmlDeviceGetHandleByIndex_v2(index, out _dev) != 0) { nvmlShutdown(); return; }
            Ok = true;
            byte* buf = stackalloc byte[96];
            if (nvmlDeviceGetName(_dev, buf, 96) == 0)
            {
                var span = new ReadOnlySpan<byte>(buf, 96);
                int n = span.IndexOf((byte)0);
                Name = Encoding.UTF8.GetString(n >= 0 ? span[..n] : span);
            }
            PciInfo pci;
            if (nvmlDeviceGetPciInfo_v3(_dev, &pci) == 0) Bus = (int)pci.Bus;
        }
        catch (Exception) { } // DllNotFound: no NVIDIA driver. EntryPointNotFound after Ok: old driver, Bus stays unknown
    }

    public bool TryGetMemory(out double usedGb, out double totalGb)
    {
        usedGb = totalGb = double.NaN;
        if (!Ok) return false;
        try
        {
            if (_memApi == 2)
            {
                MemoryV2 m2 = default;
                m2.Version = (uint)sizeof(MemoryV2) | (2u << 24);
                if (nvmlDeviceGetMemoryInfo_v2(_dev, &m2) == 0)
                {
                    usedGb = m2.Used / 1073741824.0; totalGb = m2.Total / 1073741824.0;
                    return true;
                }
                _memApi = 1;
            }
            if (_memApi == 1)
            {
                MemoryV1 m1;
                if (nvmlDeviceGetMemoryInfo(_dev, &m1) == 0)
                {
                    usedGb = m1.Used / 1073741824.0; totalGb = m1.Total / 1073741824.0;
                    return true;
                }
            }
        }
        catch (EntryPointNotFoundException) { _memApi = _memApi == 2 ? 1 : 0; }
        catch (Exception) { }
        return false;
    }

    public bool TryGetUtilization(out double gpu, out double mem)
    {
        gpu = mem = double.NaN;
        if (!Ok) return false;
        try
        {
            Utilization u;
            if (nvmlDeviceGetUtilizationRates(_dev, &u) != 0) return false;
            gpu = u.Gpu; mem = u.Memory;
            return true;
        }
        catch (Exception) { return false; }
    }

    public double TempC()
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetTemperature(_dev, 0, &v) == 0 ? v : double.NaN; } catch (Exception) { return double.NaN; }
    }

    public double PowerW()
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetPowerUsage(_dev, &v) == 0 ? v / 1000.0 : double.NaN; } catch (Exception) { return double.NaN; }
    }

    public double PowerLimitW()
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetEnforcedPowerLimit(_dev, &v) == 0 ? v / 1000.0 : double.NaN; } catch (Exception) { return double.NaN; }
    }

    public double FanPct()
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetFanSpeed(_dev, &v) == 0 ? v : double.NaN; } catch (Exception) { return double.NaN; }
    }

    public double ClockMhz(uint type)
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetClockInfo(_dev, type, &v) == 0 ? v : double.NaN; } catch (Exception) { return double.NaN; }
    }

    /// <summary>MB/s. Blocks ~20 ms inside the driver.</summary>
    public double PcieMBs(uint counter)
    {
        if (!Ok) return double.NaN;
        try { uint v; return nvmlDeviceGetPcieThroughput(_dev, counter, &v) == 0 ? v / 1024.0 : double.NaN; } catch (Exception) { return double.NaN; }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0 || !Ok) return;
        try { nvmlShutdown(); } catch (Exception) { }
    }
}
