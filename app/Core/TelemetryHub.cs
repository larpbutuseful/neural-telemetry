using System.Diagnostics;

namespace NeuralTelemetry.Core;

public sealed class TelemetryHub : ITelemetryHub
{
    public const int SeriesCapacity = 12000; // 10 min at 20 Hz
    private const double TokStaleS = 1.2, TpsTauS = 0.12;

    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly Dictionary<string, SeriesBuffer> _series = new();
    private readonly SeriesBuffer _vram, _ram, _llm, _tps, _gpu, _memCtrl, _cpu, _power, _temp, _rx, _tx, _sm;
    private readonly HardwareSampler _sampler;
    private readonly BackendClient _backend = new();
    private int _started, _disposed;

    private volatile HwSample? _latestHw;
    private volatile BackendState _state = new();
    private volatile TokTick? _liveGen;
    private double _lastTokAt = double.NegativeInfinity;
    private Timer? _sensors;
    private int _sharing;
    private double _tpsSmooth, _lastSampleT = double.NaN;

    public event Action<BackendState>? BackendStateChanged;
    public event Action<GenRecord>? GenerationFinished;
    public event Action<bool>? ConnectionChanged;

    /// <param name="gpu">Name of the GPU to monitor, "" for automatic.</param>
    public TelemetryHub(string gpu)
    {
        foreach (var k in Series.All) _series[k] = new SeriesBuffer(SeriesCapacity);
        _vram = _series[Series.Vram]; _ram = _series[Series.Ram]; _llm = _series[Series.LlmRam];
        _tps = _series[Series.Tps]; _gpu = _series[Series.GpuUtil]; _memCtrl = _series[Series.MemCtrl];
        _cpu = _series[Series.Cpu]; _power = _series[Series.Power]; _temp = _series[Series.Temp];
        _rx = _series[Series.PcieRx]; _tx = _series[Series.PcieTx]; _sm = _series[Series.SmClock];

        _sampler = new HardwareSampler(() => Now, gpu);
        _sampler.Sampled += OnSample;
        _backend.StateReceived += s => { _state = s; _sampler.Engines = s.Providers.Select(p => p.Name).Where(n => n.Length > 2 && n is not ("Docker" or "WSL")).ToArray(); BackendStateChanged?.Invoke(s); };
        _backend.TokReceived += t => { Volatile.Write(ref _lastTokAt, Now); _liveGen = t; };
        _backend.GenEndReceived += g => GenerationFinished?.Invoke(g);
        _backend.ConnectionChanged += c => ConnectionChanged?.Invoke(c);
    }

    public double Now => _clock.Elapsed.TotalSeconds;
    public SeriesBuffer Get(string seriesKey) => _series[seriesKey];
    public HwSample? LatestHw => _latestHw;
    public string GpuName => _sampler.GpuName;
    public string GpuSource => _sampler.GpuSource;
    public string CpuName => _sampler.CpuName;
    public IReadOnlyList<GpuInfo> Gpus => _sampler.Gpus;
    public IReadOnlyList<GpuProc> GpuProcs => _sampler.GpuProcs;
    public string BackendProblem => _backend.Problem;
    public BackendState Backend => _state;
    public TokTick? LiveGen => _liveGen;
    public bool BackendConnected => _backend.Connected;
    public double CurrentTps => Volatile.Read(ref _tpsSmooth);

    /// <summary>Diagnostics: fast sampler ticks taken and the worst tick cost (ms, excluding the first).</summary>
    public long SamplerTicks => _sampler.TickCount;
    public double SamplerMaxTickMs => _sampler.MaxTickMs;

    public void Start()
    {
        if (Interlocked.Exchange(ref _started, 1) != 0) return;
        _sampler.Start();
        _backend.Start();
        _sensors = new Timer(_ => ShareSensors(), null, 2000, 1000);
    }

    /// <summary>The backend cannot read the GPU sensors: it needs them for the list of machines and, if the user turned it on, for their other PCs.</summary>
    private async void ShareSensors()
    {
        if (!_backend.Connected || Interlocked.Exchange(ref _sharing, 1) != 0) return;
        try
        {
            static double Known(double v) => double.IsFinite(v) ? Math.Round(v, 2) : -1;
            await PostActionAsync("/api/monitor/sensors", new
            {
                cpu = CpuName, cpu_pct = Known(_latestHw?.CpuPct ?? double.NaN),
                gpus = Gpus.Select(g => new { name = g.Name, vram_used_gb = Math.Max(0, Known(g.VramUsedGb)), vram_total_gb = Math.Max(0, Known(g.VramTotalGb)), load = Known(g.Utilization), temp_c = Known(g.TempC) }),
            });
        }
        finally { Volatile.Write(ref _sharing, 0); }
    }

    public Task<(bool ok, string message)> PostActionAsync(string path, object payload) => BackendClient.PostActionAsync(path, payload);

    private void OnSample(HwSample s)
    {
        _latestHw = s;
        double t = s.T;

        var gen = _liveGen;
        double target = 0;
        if (gen != null)
        {
            if (t - Volatile.Read(ref _lastTokAt) > TokStaleS || gen.Active == 0) _liveGen = null;
            else target = gen.LiveTps;
        }
        double dt = double.IsNaN(_lastSampleT) ? 0 : t - _lastSampleT;
        _lastSampleT = t;
        double tps = _tpsSmooth + (target - _tpsSmooth) * (1 - Math.Exp(-dt / TpsTauS));
        if (target == 0 && tps < 0.05) tps = 0; // let the exponential tail actually reach zero
        Volatile.Write(ref _tpsSmooth, tps);

        Put(_vram, t, s.VramUsedGb);
        Put(_ram, t, s.RamUsedGb);
        Put(_llm, t, s.LlmRamGb);
        Put(_tps, t, tps);
        Put(_gpu, t, s.GpuUtil);
        Put(_memCtrl, t, s.MemCtrlUtil);
        Put(_cpu, t, s.CpuPct);
        Put(_power, t, s.PowerW);
        Put(_temp, t, s.TempC);
        Put(_rx, t, s.PcieRxMBs);
        Put(_tx, t, s.PcieTxMBs);
        Put(_sm, t, s.SmClockMhz);
    }

    // a missing sensor (NaN) leaves its series empty instead of drawing a fake zero
    private static void Put(SeriesBuffer b, double t, double v) { if (!double.IsNaN(v)) b.Add(t, v); }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _sensors?.Dispose();
        _backend.Dispose();
        _sampler.Dispose();
    }
}
