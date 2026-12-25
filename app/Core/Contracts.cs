using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NeuralTelemetry.Core;

/// <summary>One hardware sample, taken locally (NVML or Windows counters + Win32) every ~50 ms.</summary>
public sealed record HwSample(
    double T,              // hub clock seconds (TelemetryHub.Now) when sampled. Any unavailable metric is NaN.
    double VramUsedGb, double VramTotalGb,
    double GpuUtil,        // 0..100
    double MemCtrlUtil,    // 0..100 (VRAM bandwidth utilisation)
    double TempC, double PowerW, double PowerLimitW,
    double SmClockMhz, double MemClockMhz,
    double PcieRxMBs, double PcieTxMBs,
    double FanPct,
    double RamUsedGb, double RamTotalGb,
    double CpuPct,
    double LlmRamGb);   // summed working set of the local LLM server processes

/// <summary>Thread-safe ring buffer of (t, v). Writer: background thread; reader: UI thread.</summary>
public sealed class SeriesBuffer
{
    private readonly double[] _t, _v;
    private int _head, _count;
    private readonly object _lock = new();
    public SeriesBuffer(int capacity) { _t = new double[capacity]; _v = new double[capacity]; }
    public int Capacity => _t.Length;

    public void Add(double t, double v)
    {
        lock (_lock)
        {
            _t[_head] = t; _v[_head] = v;
            _head = (_head + 1) % _t.Length;
            if (_count < _t.Length) _count++;
        }
    }

    public double LastValue { get { lock (_lock) return _count == 0 ? 0 : _v[(_head - 1 + _t.Length) % _t.Length]; } }

    /// <summary>Copies points with t >= tFrom (oldest first) into the caller's lists (cleared first).</summary>
    public void CopySince(double tFrom, List<double> ts, List<double> vs)
    {
        ts.Clear(); vs.Clear();
        lock (_lock)
        {
            int start = (_head - _count + _t.Length) % _t.Length;
            for (int i = 0; i < _count; i++)
            {
                int k = (start + i) % _t.Length;
                if (_t[k] < tFrom) continue;
                ts.Add(_t[k]); vs.Add(_v[k]);
            }
        }
    }
}

public static class Series
{
    // Keys for ITelemetryHub.Get(key). All sampled at hardware rate (~20 Hz), 10 minutes kept.
    public const string Vram = "vram_gb", Ram = "ram_gb", LlmRam = "llm_ram_gb",
        Tps = "tps", GpuUtil = "gpu_util", MemCtrl = "mem_ctrl", Cpu = "cpu",
        Power = "power_w", Temp = "temp_c", PcieRx = "pcie_rx", PcieTx = "pcie_tx", SmClock = "sm_clock";
    public static readonly string[] All = { Vram, Ram, LlmRam, Tps, GpuUtil, MemCtrl, Cpu, Power, Temp, PcieRx, PcieTx, SmClock };
}

// ---------- Backend (backend/server.py, /ws) DTOs. JSON is snake_case: use Json.Options. ----------
public static class Json
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        PropertyNameCaseInsensitive = true,
        NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowReadingFromString,
    };

    /// <summary>Engines started with a file can use its path as the model name, which would show the user's folders. Same rule as shown_name in library.py.</summary>
    public static string ShownName(string? name) =>
        name is { Length: > 2 } && (name.Contains('\\') || name[0] is '/' or '~' or '.' || (name[1] == ':' && name[2] == '/') || name.StartsWith("file:", StringComparison.Ordinal))
            ? name.TrimEnd('/', '\\') is var n ? n[(n.LastIndexOfAny(['/', '\\']) + 1)..] : "" : name ?? "";
}

public sealed class LoadedModel
{
    public string Url { get; set; } = "";   // server that holds it
    public string Name { get => _name; set => _name = Json.ShownName(value); } private string _name = "";
    public double SizeGb { get; set; }
    public double VramGb { get; set; }
    public double RamGb { get; set; }       // size - vram (offloaded to system RAM)
    public double GpuPct { get; set; }
    public double CpuPct { get; set; }
    public int ContextLength { get; set; }
    public string ExpiresAt { get; set; } = "";
    public string Family { get; set; } = "";
    public string Params { get; set; } = "";
    public string Quant { get; set; } = "";
    public string Provider { get; set; } = "";
    public bool SplitKnown { get; set; }    // false when the provider does not report its VRAM/RAM split
    public bool CanManage { get; set; }     // provider supports unload through the backend
}

/// <summary>Static inventory, read once by the backend. Empty until it is ready.</summary>
public sealed class HardwareInfo
{
    public string Cpu { get; set; } = "";
    public int Cores { get; set; }
    public int Threads { get; set; }
    public int CpuMhz { get; set; }
    public int RamModules { get; set; }
    public string RamType { get; set; } = "";
    public int RamMts { get; set; }
    public string Board { get; set; } = "";
    public List<string> Gpus { get; set; } = new();
    public string Npu { get; set; } = "";
    public List<string> Disks { get; set; } = new();
    public string Os { get; set; } = "";
}

public sealed class ProviderInfo
{
    public string Id { get; set; } = "";
    public string Name { get; set; } = "";
    public string Url { get; set; } = "";
    public int Models { get; set; }
}

public sealed class InstalledModel
{
    public string Url { get; set; } = "";   // server that has it, "" for a file on disk
    public string Name { get => _name; set => _name = Json.ShownName(value); } private string _name = "";
    public double SizeGb { get; set; }
    public string Quant { get; set; } = "";
    public string Params { get; set; } = "";
    public string Family { get; set; } = "";
    public bool Active { get; set; }
    public string Fit { get; set; } = "";
    public string Provider { get; set; } = "";   // provider name, or where the file was found when no server owns it
    public bool CanManage { get; set; }          // load/unload supported
    public string Format { get; set; } = "";     // "GGUF", "SAFETENSORS", "ONNX"... "" when not known
    public string Task { get; set; } = "";       // chat, embedding, rerank, vision, audio, image. "" when not known
    public int ContextMax { get; set; }          // longest context the model was made for, 0 when not known
}

/// <summary>One physical GPU. Metrics the driver does not expose are NaN.</summary>
public sealed record GpuInfo(string Name, string Vendor, double VramUsedGb, double VramTotalGb, double Utilization, double TempC, double PowerW, bool Monitored);

public sealed class GpuProc { public int Pid { get; set; } public string Name { get; set; } = ""; public double VramMb { get; set; } }
public sealed class MachineGpu { private string _name = ""; public string Name { get => _name; set => _name = System.Text.RegularExpressions.Regex.Replace(value ?? "", @" #\d+$", ""); } /* equal cards are counted, not numbered */ public double VramUsedGb { get; set; } public double VramTotalGb { get; set; } public double Load { get; set; } = -1; public double TempC { get; set; } = -1; }

/// <summary>A PC on the user's network, this one included. Figures it does not share are -1 (0 for memory sizes).</summary>
public sealed class MachineInfo
{
    public string Id { get; set; } = "";
    public string Name { get; set; } = "";
    public string Address { get; set; } = "";
    public bool Self { get; set; }
    public bool Online { get; set; }
    public string Source { get; set; } = "";      // "app" = runs this program and shares its figures, "engine" = only its LLM server is visible, "worker" = lends its hardware to an engine here
    public string Cpu { get; set; } = "";
    public double CpuPct { get; set; } = -1;
    public double RamUsedGb { get; set; }
    public double RamTotalGb { get; set; }
    public List<MachineGpu> Gpus { get; set; } = new();
    public List<string> Engines { get; set; } = new();
    public List<string> Models { get; set; } = new();   // in memory
    public int Installed { get; set; }                  // models available
    public double Tps { get; set; }                     // tok/s being written right now
    public double LatencyMs { get; set; } = -1;
}

/// <summary>"MY NETWORK": off until the user turns it on. PCs with the same code see each other.</summary>
public sealed class NetworkInfo { public bool Enabled { get; set; } public string Code { get; set; } = ""; public string Problem { get; set; } = ""; }

/// <summary>The most useful sentence right now, chosen by the backend.</summary>
public sealed class AssistantLine { public string Headline { get; set; } = ""; public string Detail { get; set; } = ""; public string Level { get; set; } = "ok"; }
/// <summary>Something the assistant noticed by itself. Newest first in the state.</summary>
public sealed class AgentEvent { public long Id { get; set; } public double Ts { get; set; } public string Level { get; set; } = "info"; public string Title { get; set; } = ""; public string Detail { get; set; } = ""; }
public sealed class Diagnostic { public string Level { get; set; } = "ok"; public string Title { get; set; } = ""; public string Detail { get; set; } = ""; }

public sealed class GenRecord
{
    public long Id { get; set; }
    public double Ts { get; set; }          // unix epoch seconds
    public string Model { get => _model; set => _model = Json.ShownName(value); } private string _model = "";
    public string Endpoint { get; set; } = "";
    public int PromptTokens { get; set; }
    public int CompletionTokens { get; set; }
    public double TtftMs { get; set; }
    public double DurationS { get; set; }
    public double TokPerS { get; set; }
    public double PeakTokPerS { get; set; }
    public double PrefillTokPerS { get; set; }
}

public sealed class ModelStat
{
    public string Model { get => _model; set => _model = Json.ShownName(value); } private string _model = "";
    public int Runs { get; set; }
    public double AvgTps { get; set; }
    public double BestTps { get; set; }
    public double AvgTtftMs { get; set; }
    public double AvgPrefillTps { get; set; }
    public long TotalTokens { get; set; }
}

public sealed class SessionStats
{
    public long TotalTokens { get; set; }
    public int TotalRequests { get; set; }
    public double AvgTps { get; set; }      // tokens / generation time this session
    public double PeakTps { get; set; }
    public double StartedAt { get; set; }   // unix epoch
}

/// <summary>{"type":"state"} — sent on connect and every 1 s.</summary>
public sealed class BackendState
{
    public string Status { get; set; } = "IDLE";   // IDLE | GENERATING
    public int ActiveRequests { get; set; }
    public bool LlmOnline { get; set; }
    public List<ProviderInfo> Providers { get; set; } = new();
    public string CurrentModel { get; set; } = "-";
    public List<LoadedModel> LoadedModels { get; set; } = new();
    public List<InstalledModel> InstalledModels { get; set; } = new();
    public List<Diagnostic> Diagnostics { get; set; } = new();
    public AssistantLine Assistant { get; set; } = new();
    public List<MachineInfo> Machines { get; set; } = new();   // this PC first
    public NetworkInfo Network { get; set; } = new();
    public List<AgentEvent> Events { get; set; } = new();
    public List<GenRecord> Recent { get; set; } = new();
    public List<ModelStat> ModelStats { get; set; } = new();
    public SessionStats Session { get; set; } = new();
    public HardwareInfo Hardware { get; set; } = new();
    public GenRecord? Last { get; set; }
}

/// <summary>{"type":"tok"} — sent at most every ~33 ms while generating.</summary>
public sealed class TokTick
{
    public double T { get; set; }            // unix epoch
    public string Req { get; set; } = "";
    public string Model { get => _model; set => _model = Json.ShownName(value); } private string _model = "";
    public int Tokens { get; set; }          // completion tokens so far in this request
    public int PromptTokens { get; set; }    // if known (0 otherwise)
    public double LiveTps { get; set; }      // sliding-window tok/s
    public double AvgTps { get; set; }       // tokens / time since first token
    public double TtftMs { get; set; }
    public int Active { get; set; }          // active requests
}

/// <summary>Everything the UI needs. Implemented by TelemetryHub and DemoHub.</summary>
public interface ITelemetryHub : IDisposable
{
    double Now { get; }                      // monotonic seconds since hub start (Stopwatch)
    SeriesBuffer Get(string seriesKey);      // see Series.*
    HwSample? LatestHw { get; }
    string GpuName { get; }
    string GpuSource { get; }                // "NVML", "WINDOWS" (performance counters) or "NONE"
    string CpuName { get; }
    IReadOnlyList<GpuInfo> Gpus { get; }     // every GPU in the PC, refreshed about once per second
    IReadOnlyList<GpuProc> GpuProcs { get; } // per-process dedicated VRAM, refreshed about once per second

    BackendState Backend { get; }            // last "state" message (never null)
    TokTick? LiveGen { get; }                // last tok tick of the running generation, null when idle
    bool BackendConnected { get; }
    string BackendProblem { get; }           // why the backend cannot start, "" when there is nothing to report
    double CurrentTps { get; }               // smoothed live tok/s right now (0 when idle)

    // Events are raised on BACKGROUND threads — UI must marshal with Dispatcher.BeginInvoke.
    event Action<BackendState>? BackendStateChanged;
    event Action<GenRecord>? GenerationFinished;
    event Action<bool>? ConnectionChanged;

    void Start();                            // starts sampler + backend client (launches the backend if down)
    System.Threading.Tasks.Task<(bool ok, string message)> PostActionAsync(string path, object payload);
}
