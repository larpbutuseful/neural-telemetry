using System.Diagnostics;
using System.Globalization;

namespace NeuralTelemetry.Core;

/// <summary>Fake hub with realistic animated data (--demo). Same threading model as the real hub:
/// samples on a background thread at 20 Hz, events raised off the UI thread.</summary>
public sealed class DemoHub : ITelemetryHub
{
    private const double Dt = 0.05;

    /// <summary>A simulated PC. ModelVram is the total across Cards identical GPUs.</summary>
    private sealed record Pc(string Gpu, string Vendor, int Cards, double CardGb, string? Integrated, double RamGb, double BaseRam, HardwareInfo Info,
        string Model, string Params, string Quant, string Family, double ModelVram, double ModelRam, double Tps, ProviderInfo[] Servers, Diagnostic[] Notes);

    private static HardwareInfo Hw(string cpu, int cores, int threads, int mhz, int modules, string type, int mts, string board, string npu, params string[] disks) => new()
    { Cpu = cpu, Cores = cores, Threads = threads, CpuMhz = mhz, RamModules = modules, RamType = type, RamMts = mts, Board = board, Npu = npu, Disks = disks.ToList(), Os = "Microsoft Windows 11 Pro" };
    private static ProviderInfo Srv(string name, int port, int models) => new() { Id = name.ToLowerInvariant(), Name = name, Url = "http://127.0.0.1:" + port, Models = models };
    private static Diagnostic Note(string level, string title, string detail) => new() { Level = level, Title = title, Detail = detail };

    // other PCs of the simulated network (--demo=cluster): name, address, source, GPUs, RAM, engine, model, tok/s
    private static readonly (string Name, string Address, string Source, string Gpu, int Cards, double CardGb, double RamGb, string Engine, string Model, double Tps)[] Peers =
    [
        ("WORKSTATION", "192.168.1.21", "app", "NVIDIA GeForce RTX 3090", 2, 24, 128, "vLLM", "org/Example-32B-Instruct", 58),
        ("RENDER-NODE", "192.168.1.22", "app", "AMD Radeon RX 7900 XTX", 1, 24, 64, "LM Studio", "gemma3:27b", 34),
        ("LAPTOP", "192.168.1.35", "app", "Intel(R) Arc(TM) Graphics", 1, 0.13, 16, "Ollama", "gemma3:4b", 13),
        ("192.168.1.40", "192.168.1.40", "engine", "", 0, 0, 0, "llama.cpp", "llama3.3:8b", 0),
    ];
    private readonly bool _cluster;

    private List<MachineInfo> Machines(double t)
    {
        var all = new List<MachineInfo> { new() { Id = "self", Name = "THIS-PC", Address = "192.168.1.10", Self = true, Online = true, Source = "app", Cpu = CpuName, CpuPct = _hw?.CpuPct ?? 0,
            RamUsedGb = _hw?.RamUsedGb ?? 0, RamTotalGb = _pc.RamGb, Engines = _pc.Servers.Select(p => p.Name).ToList(), Models = _loaded ? [ModelName] : [], Installed = 6, Tps = CurrentTps, LatencyMs = 0,
            Gpus = Gpus.Select(g => new MachineGpu { Name = g.Name, VramUsedGb = g.VramUsedGb, VramTotalGb = g.VramTotalGb, Load = g.Utilization, TempC = double.IsFinite(g.TempC) ? g.TempC : -1 }).ToList() } };
        if (!_cluster) return all;
        for (int i = 0; i < Peers.Length; i++)
        {
            var p = Peers[i];
            bool app = p.Source == "app", busy = app && Math.Sin(t / (5 + i * 2) + i * 2) > 0;
            double load = busy ? 82 + 6 * Math.Sin(t + i) : 3;
            all.Add(new MachineInfo { Id = "peer" + i, Name = p.Name, Address = p.Address, Online = true, Source = p.Source, CpuPct = app ? 6 + load / 5 : -1, RamTotalGb = p.RamGb, RamUsedGb = p.RamGb * 0.4,
                Engines = [p.Engine], Models = [p.Model], Installed = 3 + i, Tps = busy ? p.Tps * (1 + 0.06 * Math.Sin(t * 2 + i)) : 0, LatencyMs = 1.5 + i,
                Gpus = Enumerable.Range(0, p.Cards).Select(g => new MachineGpu { Name = p.Gpu, VramTotalGb = p.CardGb, VramUsedGb = p.CardGb * 0.8, Load = load, TempC = p.CardGb > 1 ? 45 + load / 4 : -1 }).ToList() });
        }
        return all;
    }

    private static Pc Profile(string key) => key.ToLowerInvariant() switch
    {
        "lab" => new("NVIDIA GeForce RTX 3090", "NVIDIA", 4, 24, null, 255.6, 38, Hw("AMD Threadripper 7970X", 32, 64, 4001, 8, "DDR5", 5200, "Example TRX50", "", "Example SSD 4.0 TB", "Example SSD 4.0 TB", "Example HDD 16.0 TB"),
            "org/Example-70B-Instruct", "70B", "Q8_0", "llama", 78, 0, 31, new[] { Srv("vLLM", 8000, 1), Srv("Custom server", 9000, 2), Srv("Ollama", 11434, 5) },
            new[] { Note("ok", "100% GPU RESIDENT", "org/Example-70B-Instruct runs entirely in VRAM."), Note("info", "WHAT THIS PC CAN RUN", "At Q4, models up to about 158B fit in 96 GB of VRAM.") }),
        "amd" => new("AMD Radeon RX 7900 XTX", "AMD", 1, 24, "AMD Radeon(TM) Graphics", 31.2, 11, Hw("AMD Ryzen 7 7800X3D", 8, 16, 4200, 2, "DDR5", 6000, "Example B650", "", "Example SSD 2.0 TB"),
            "qwen3-coder:30b", "30.5B", "Q4_K_M", "qwen3moe", 18.6, 0, 62, new[] { Srv("LM Studio", 1234, 4), Srv("Ollama", 11434, 5) },
            new[] { Note("ok", "100% GPU RESIDENT", "qwen3-coder:30b runs entirely in VRAM."), Note("info", "WHAT THIS PC CAN RUN", "At Q4, models up to about 38B fit in 24 GB of VRAM.") }),
        "laptop" => new("Intel(R) Arc(TM) Graphics", "INTEL", 1, 0.13, null, 15.6, 7.2, Hw("Intel Core Ultra 7 155H", 16, 22, 3800, 2, "LPDDR5", 7467, "Example Laptop", "Intel(R) AI Boost", "Example SSD 1.0 TB"),
            "gemma3:4b", "4.3B", "Q4_K_M", "gemma3", 0, 3.3, 14, new[] { Srv("Ollama", 11434, 5) },
            new[] { Note("info", "RUNNING ON THE CPU", "gemma3:4b is in system RAM: this PC has no dedicated GPU."), Note("info", "WHAT THIS PC CAN RUN", "Up to about 17B fits in RAM at Q4; 4B or smaller stays responsive.") }),
        _ => new("NVIDIA GeForce RTX 5080", "NVIDIA", 1, 15.92, "AMD Radeon(TM) Graphics", 63.7, 21, Hw("AMD Ryzen 9 7900X", 12, 24, 4701, 2, "DDR5", 6000, "Example B650", "", "Example SSD 2.0 TB"),
            "qwen4-35b-a3b-ud-q3_k_xl:latest", "35B", "Q3_K_XL", "qwen3moe", 12.3, 17, 35, new[] { Srv("Ollama", 11434, 5), Srv("LM Studio", 1234, 1) },
            new[] { Note("warn", "RAM OFFLOAD (58% CPU / 42% GPU)", "qwen4-35b-a3b-ud-q3_k_xl:latest (29.3 GB) is partly in system RAM, which limits its speed."), Note("info", "MOE: 3B ACTIVE PARAMETERS", "Only active experts are read per token, so CPU offload is tolerable.") }),
    };

    private readonly Pc _pc;
    private string ModelName => _pc.Model;
    private bool HasCard => _pc.CardGb >= 2;
    private bool Nvidia => _pc.Vendor == "NVIDIA"; // the others report only memory and load

    private readonly Stopwatch _sw = new();
    private readonly Dictionary<string, SeriesBuffer> _series = new();
    private readonly Random _rng = new(7);
    private readonly object _lock = new();
    private Thread? _thread;
    private volatile bool _stop;

    private volatile HwSample? _hw;
    private volatile BackendState _backend = new();
    private volatile TokTick? _live;
    private double _tps;

    // simulation state (sim thread only, or under _lock)
    private bool _loaded = true, _gen;
    private double _genStart, _genDur, _ttft, _target, _nextGen = 3, _tokens, _peak, _temp = 52;
    private int _promptTokens;
    private long _id = 1000;
    private string _req = "";
    private readonly List<GenRecord> _recent = new();
    private readonly List<AgentEvent> _events = new();
    private readonly Dictionary<string, ModelStat> _stats = new();
    private readonly SessionStats _session = new() { StartedAt = Unix() - 3600 };
    private TaskCompletionSource<GenRecord>? _bench;

    public DemoHub(string profile)
    {
        _pc = Profile(profile);
        _cluster = profile.Equals("cluster", StringComparison.OrdinalIgnoreCase);
        foreach (var k in Series.All) _series[k] = new SeriesBuffer(12500);
        Notice("ok", "PC READY", $"{_pc.Servers.Length} engines, {_pc.Servers.Sum(p => p.Models)} models, {_pc.Cards + (_pc.Integrated == null ? 0 : 1)} GPUs (simulated)");
        _stats["gemma3:27b"] = new ModelStat { Model = "gemma3:27b", Runs = 14, AvgTps = 21.4, BestTps = 24.9, AvgTtftMs = 690, AvgPrefillTps = 820, TotalTokens = 9120 };
        _stats["qwen3-coder:30b"] = new ModelStat { Model = "qwen3-coder:30b", Runs = 9, AvgTps = 52.8, BestTps = 61.2, AvgTtftMs = 310, AvgPrefillTps = 1640, TotalTokens = 7311 };
        _stats["llama3.3:8b"] = new ModelStat { Model = "llama3.3:8b", Runs = 22, AvgTps = 118.6, BestTps = 131.0, AvgTtftMs = 120, AvgPrefillTps = 4100, TotalTokens = 15400 };
    }

    public double Now => _sw.Elapsed.TotalSeconds;
    public SeriesBuffer Get(string seriesKey) => _series[seriesKey];
    public HwSample? LatestHw => _hw;
    public string GpuName => _pc.Gpu;
    public string GpuSource => Nvidia ? "NVML" : "WINDOWS";
    public string CpuName => _pc.Info.Cpu;
    public IReadOnlyList<GpuInfo> Gpus => _hw is not { } h ? Array.Empty<GpuInfo>()
        : Enumerable.Range(0, _pc.Cards).Select(i => new GpuInfo(GpuName + (i > 0 ? $" #{i + 1}" : ""), _pc.Vendor, h.VramUsedGb - i * 0.4, h.VramTotalGb,
                Math.Max(0, h.GpuUtil - i * 3), h.TempC + i * 2, h.PowerW - i * 9, i == 0))
            .Concat(_pc.Integrated == null ? [] : [new GpuInfo(_pc.Integrated, "AMD", 0.1, 0.5, 1, double.NaN, double.NaN, false)]).ToArray();
    public string BackendProblem => "";
    public IReadOnlyList<GpuProc> GpuProcs => new[]
    {
        new GpuProc { Pid = 18244, Name = "ollama.exe", VramMb = _loaded && HasCard ? _pc.ModelVram / _pc.Cards * 1024 : 2 },
        new GpuProc { Pid = 9120, Name = "dwm.exe", VramMb = 412 },
        new GpuProc { Pid = 14408, Name = "chrome.exe", VramMb = 286 },
        new GpuProc { Pid = 21876, Name = "Code.exe", VramMb = 154 },
    };
    public BackendState Backend => _backend;
    public TokTick? LiveGen => _live;
    public bool BackendConnected => true;
    public double CurrentTps => Volatile.Read(ref _tps);

    public event Action<BackendState>? BackendStateChanged;
    public event Action<GenRecord>? GenerationFinished;
    public event Action<bool>? ConnectionChanged;

    public void Start()
    {
        _sw.Start();
        // Pre-fill 10 minutes of history so charts are populated immediately.
        lock (_lock) { _nextGen = -598; for (double t = -600; t < 0; t += Dt) Step(t, false); }
        PublishState();
        _thread = new Thread(Loop) { IsBackground = true, Name = "DemoHub" };
        _thread.Start();
        ConnectionChanged?.Invoke(true);
    }

    private void Loop()
    {
        double next = Now, nextState = Now + 1;
        while (!_stop)
        {
            double now = Now;
            if (now >= next)
            {
                lock (_lock) Step(now, true);
                next += Dt;
                if (now - next > 1) next = now + Dt; // fell behind (sleep/suspend)
            }
            if (now >= nextState) { nextState += 1; PublishState(); }
            Thread.Sleep(Math.Max(1, (int)((next - Now) * 1000)));
        }
    }

    private double N(double a = 1) => (_rng.NextDouble() * 2 - 1) * a;

    private void Step(double t, bool live)
    {
        // ---- generation scheduling ----
        if (!_gen && _loaded && t >= _nextGen)
        {
            _gen = true; _genStart = t;
            _genDur = 3 + _rng.NextDouble() * 5;
            _ttft = 0.25 + _rng.NextDouble() * 0.6;
            _target = _pc.Tps * (0.72 + _rng.NextDouble() * 0.56);
            _tokens = 0; _peak = 0;
            _promptTokens = 200 + _rng.Next(2400);
            _req = "req-" + (++_id);
        }

        double tps = 0, gpu, memc, power, vramExtra = 0, rx, tx, cpu;
        if (_gen)
        {
            double el = t - _genStart;
            if (el < _ttft) // prefill: compute bound, PCIe traffic for offloaded experts
            {
                gpu = 97 + N(2); memc = 45 + N(5); power = 330 + N(10); rx = 2400 + N(300); tx = 900 + N(100); cpu = 35 + N(5);
                vramExtra = 0.25 * el / _ttft;
            }
            else
            {
                double g = el - _ttft;
                tps = _target * (1 - Math.Exp(-g / 0.5)) * (1 + 0.04 * Math.Sin(t * 9)) + N(1.6);
                if (g > _genDur - 0.6) tps *= 0.92;
                tps = Math.Max(0, tps);
                _tokens += tps * Dt; _peak = Math.Max(_peak, tps);
                gpu = 82 + N(8); memc = 68 + N(7); power = 280 + N(18); rx = 300 + N(80); tx = 80 + N(20); cpu = 22 + N(4);
                vramExtra = 0.25 + Math.Min(0.15, _tokens / 4000);
                if (g >= _genDur) FinishGen(t, live);
            }
            if (live && _gen)
            {
                double g = Math.Max(0.001, t - _genStart - _ttft);
                _live = new TokTick
                {
                    T = Unix(), Req = _req, Model = ModelName, Tokens = (int)_tokens, PromptTokens = _promptTokens,
                    LiveTps = tps, AvgTps = t - _genStart > _ttft ? _tokens / g : 0, TtftMs = _ttft * 1000, Active = 1,
                };
            }
        }
        else
        {
            gpu = _loaded ? 3 + N(2) : 1 + N(1); memc = 2 + N(1.5); power = 38 + N(3);
            rx = 3 + N(2); tx = 2 + N(1); cpu = 4 + N(2);
        }

        _temp += ((_gen ? 68 : 48) - _temp) * Dt / 18 + N(0.05);
        if (!HasCard) { gpu = 3 + N(2); cpu = _gen ? 78 + N(6) : cpu; }
        double vramBase = HasCard ? _loaded ? _pc.ModelVram / _pc.Cards + 0.75 : 1.1 : 0.05;
        double vram = HasCard ? vramBase + vramExtra + 0.03 * Math.Sin(t / 23) + N(0.004) : vramBase;
        double ollamaRam = _loaded ? _pc.ModelRam + 0.8 + 0.06 * Math.Sin(t / 31) : 0.4;
        double ram = _pc.BaseRam + ollamaRam + 0.25 * Math.Sin(t / 47) + 0.12 * Math.Sin(t / 7.3) + N(0.01);
        double sm = _gen ? 2745 + N(30) : 210 + N(20);
        Volatile.Write(ref _tps, _tps + (tps - _tps) * 0.35);

        var s = new HwSample(t, vram, _pc.CardGb, Clamp(gpu), Nv(Clamp(memc)), Nv(_temp), Nv(Math.Max(10, power)), Nv(360),
            Nv(sm), Nv(_gen ? 15000 : 405), Nv(Math.Max(0, rx)), Nv(Math.Max(0, tx)), Nv(_gen ? 52 : 30), ram, _pc.RamGb, Clamp(cpu), ollamaRam);
        _hw = s;
        Add(Series.Vram, t, vram); Add(Series.Ram, t, ram); Add(Series.LlmRam, t, ollamaRam);
        Add(Series.Tps, t, tps); Add(Series.GpuUtil, t, s.GpuUtil); Add(Series.MemCtrl, t, s.MemCtrlUtil);
        Add(Series.Cpu, t, s.CpuPct); Add(Series.Power, t, s.PowerW); Add(Series.Temp, t, s.TempC);
        Add(Series.PcieRx, t, s.PcieRxMBs); Add(Series.PcieTx, t, s.PcieTxMBs); Add(Series.SmClock, t, s.SmClockMhz);
    }

    private void FinishGen(double t, bool live)
    {
        _gen = false; _live = null;
        double genTime = Math.Max(0.1, t - _genStart - _ttft);
        var rec = new GenRecord
        {
            Id = _id, Ts = Unix() + (live ? 0 : t), Model = ModelName,
            Endpoint = _rng.NextDouble() < 0.6 ? "/v1/chat/completions" : "/api/chat",
            PromptTokens = _promptTokens, CompletionTokens = (int)_tokens, TtftMs = Math.Round(_ttft * 1000),
            DurationS = t - _genStart, TokPerS = _tokens / genTime, PeakTokPerS = _peak,
            PrefillTokPerS = _promptTokens / _ttft,
        };
        _recent.Insert(0, rec);
        if (_recent.Count > 40) _recent.RemoveAt(_recent.Count - 1);
        if (!_stats.TryGetValue(ModelName, out var st)) _stats[ModelName] = st = new ModelStat { Model = ModelName };
        st.AvgTps = (st.AvgTps * st.Runs + rec.TokPerS) / (st.Runs + 1);
        st.AvgTtftMs = (st.AvgTtftMs * st.Runs + rec.TtftMs) / (st.Runs + 1);
        st.AvgPrefillTps = (st.AvgPrefillTps * st.Runs + rec.PrefillTokPerS) / (st.Runs + 1);
        st.BestTps = Math.Max(st.BestTps, rec.TokPerS); st.Runs++; st.TotalTokens += rec.CompletionTokens;
        _session.AvgTps = (_session.AvgTps * _session.TotalRequests + rec.TokPerS) / (_session.TotalRequests + 1);
        _session.TotalRequests++; _session.TotalTokens += rec.PromptTokens + rec.CompletionTokens;
        _session.PeakTps = Math.Max(_session.PeakTps, rec.PeakTokPerS);
        _nextGen = t + 4 + _rng.NextDouble() * 9;
        if (live)
        {
            GenerationFinished?.Invoke(rec);
            _bench?.TrySetResult(rec); _bench = null;
        }
    }

    private void PublishState()
    {
        BackendState st;
        lock (_lock)
        {
            var exp = DateTimeOffset.Now.AddMinutes(_loaded ? 30 - (Now % 60) / 10 : 0);
            st = new BackendState
            {
                Status = _gen ? "GENERATING" : "IDLE",
                ActiveRequests = _gen ? 1 : 0,
                LlmOnline = true, Hardware = _pc.Info,
                Providers = _pc.Servers.ToList(),
                CurrentModel = _loaded ? ModelName : "-",
                LoadedModels = _loaded
                    ? new() { new LoadedModel { Name = ModelName, SizeGb = Size, VramGb = _pc.ModelVram, RamGb = _pc.ModelRam, GpuPct = _pc.ModelVram / Size * 100, CpuPct = _pc.ModelRam / Size * 100,
                        ContextLength = 32768, ExpiresAt = exp.ToString("o"), Family = _pc.Family, Params = _pc.Params, Quant = _pc.Quant, Provider = _pc.Servers[0].Name, SplitKnown = true, CanManage = _pc.Servers[0].Name == "Ollama" } }
                    : new(),
                InstalledModels = new List<InstalledModel>
                {
                    M(ModelName, Size, _pc.Quant, _pc.Params, _pc.Family, _pc.Servers[0].Name),
                    M("qwen3-coder:30b", 18.6, "Q4_K_M", "30.5B", "qwen3moe"),
                    M("gemma3:27b", 17.4, "Q4_K_M", "27.4B", "gemma3"),
                    M("deepseek-r1-14b", 9.0, "Q4_K_M", "14.8B", "qwen2", "LM Studio"),
                    M("llama3.3:8b", 4.9, "Q4_K_M", "8.0B", "llama"),
                    M("nomic-embed-text:latest", 0.27, "F16", "137M", "nomic-bert"),
                }.DistinctBy(m => m.Name).ToList(),
                Diagnostics = _loaded ? _pc.Notes.ToList() : new() { Note("info", "NO MODEL IN VRAM", "Load a model or send a prompt.") },
                Assistant = !_loaded ? new() { Level = "info", Headline = "No model in memory.", Detail = "Load a model or send a prompt." }
                    : new() { Headline = _gen ? $"{ModelName} is writing." : $"{ModelName} is ready.",
                        Detail = $"{_pc.Servers[0].Name} // {_pc.Quant} // {_pc.Params} // " + (_pc.ModelRam > 0.05 ? string.Create(CultureInfo.InvariantCulture, $"{_pc.ModelVram / Size * 100:0}% on the GPU") : "entirely on the GPU") },
                Events = new(_events),
                Machines = Machines(Now), Network = new() { Enabled = _cluster, Code = _cluster ? "DEMO-DEMO-DEMO" : "" },
                Recent = new(_recent),
                ModelStats = _stats.Values.Select(Copy).OrderByDescending(m => m.Runs).ToList(),
                Session = new SessionStats { TotalTokens = _session.TotalTokens, TotalRequests = _session.TotalRequests, AvgTps = _session.AvgTps, PeakTps = _session.PeakTps, StartedAt = _session.StartedAt },
                Last = _recent.Count > 0 ? _recent[0] : null,
            };
        }
        _backend = st;
        BackendStateChanged?.Invoke(st);
    }

    private void Notice(string level, string title, string detail) => _events.Insert(0, new AgentEvent { Id = _events.Count + 1, Ts = Unix(), Level = level, Title = title, Detail = detail });
    private double Size => _pc.ModelVram + _pc.ModelRam;
    private InstalledModel M(string n, double gb, string q, string p, string f, string provider = "Ollama") => new()
    {
        Name = n, SizeGb = gb, Quant = q, Params = p, Family = f, Provider = provider, CanManage = provider == "Ollama",
        Active = _loaded && n == ModelName, Fit = gb + 1.5 <= _pc.CardGb * _pc.Cards ? "100% VRAM" : gb + 5.5 > _pc.CardGb * _pc.Cards + _pc.RamGb ? "TOO LARGE" : HasCard ? "HYBRID RAM" : "CPU RAM",
    };
    private static ModelStat Copy(ModelStat m) => new() { Model = m.Model, Runs = m.Runs, AvgTps = m.AvgTps, BestTps = m.BestTps, AvgTtftMs = m.AvgTtftMs, AvgPrefillTps = m.AvgPrefillTps, TotalTokens = m.TotalTokens };

    public async Task<(bool ok, string message)> PostActionAsync(string path, object payload)
    {
        await Task.Delay(450);
        switch (path)
        {
            case "/api/monitor/unload":
                lock (_lock) { _loaded = false; Notice("info", "MODEL UNLOADED", ModelName); if (_gen) FinishGen(Now, true); }
                PublishState();
                return (true, "Model unloaded from memory");
            case "/api/monitor/load":
                await Task.Delay(1500);
                lock (_lock) { _loaded = true; Notice("ok", "MODEL LOADED", $"{ModelName}, {_pc.Quant}"); _nextGen = Now + 3; }
                PublishState();
                return (true, "Model loaded");
            case "/api/monitor/benchmark":
                TaskCompletionSource<GenRecord> tcs;
                lock (_lock)
                {
                    if (!_loaded) return (false, "No model currently loaded in VRAM (load one first)");
                    if (_gen) return (false, "Inference already active — measuring live passively");
                    tcs = _bench = new(TaskCreationOptions.RunContinuationsAsynchronously);
                    _nextGen = Now;
                }
                var r = await tcs.Task;
                return (true, string.Create(CultureInfo.InvariantCulture, $"Benchmark complete: {r.TokPerS:0.0} tok/s · TTFT {r.TtftMs:0} ms · {r.CompletionTokens} tokens"));
            case "/api/monitor/ask":
                return (true, "{\"answer\":\"This is demo mode: the figures are simulated, so there is no real model to answer.\",\"model\":\"demo\"}");
            default:
                return (false, "Action not supported in demo mode");
        }
    }

    private double Nv(double v) => Nvidia ? v : double.NaN;
    private void Add(string k, double t, double v) { if (!double.IsNaN(v)) _series[k].Add(t, v); }
    private static double Clamp(double v) => Math.Clamp(v, 0, 100);
    private static double Unix() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    public void Dispose() { _stop = true; _thread?.Join(500); }
}
