using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shell;
using System.Windows.Media.Animation;
using System.Windows.Threading;
using NeuralTelemetry.Controls;
using NeuralTelemetry.Controls.Neural;
using NeuralTelemetry.Core;

namespace NeuralTelemetry;

// Row view-models for the list pages (plain immutable data; rebuilt only when the content key changes).
public sealed record ModelRow(string Name, string Params, string Quant, string Size, string Fit, Brush FitBg, Brush FitFg, Visibility ActiveVis, string Action, bool IsActive, bool Enabled, string AutoName, string Provider, Visibility ActionVis, string Url, string About);
public sealed record StatRow(string Model, string Runs, string Avg, GridLength Bar, GridLength Rest, string Best, string Ttft, string Prefill);
public sealed record RecRow(string Time, string Model, string Endpoint, string Prompt, string Completion, string Ttft, string Tps, string Prefill, string Duration);
public sealed record ProcRow(int Pid, string PidText, string Name, string Vram, GridLength Bar, GridLength Rest);
public sealed record MachineRow(string Name, string Gpu, string Vram, string Runs, string Tps, string State, string About);
public sealed record GpuRow(string Name, string Vram, GridLength Bar, GridLength Rest, string Load, string Temp, string Power, string Action, bool CanSelect);
public sealed record DiagRow(Brush Dot, string Title, string Detail);

public partial class MainWindow : Window
{
    private static readonly int[] WindowSecs = { 30, 60, 300, 600 };
    private static readonly string[] WindowLabels = { "30S", "1M", "5M", "10M" };

    private readonly ITelemetryHub _hub = App.Hub;
    private readonly List<ILive> _live = new();
    private readonly List<NumText> _nums = new();
    private readonly List<LiveChart> _charts = new();
    private readonly Dictionary<LiveChart, StackPanel> _chartSegs = new();
    private TimeSpan _lastRender;
    private bool _init;

    // live number displays
    private readonly NumText _heroRead, _tpsBig, _tpsAvg, _tpsLast, _tpsPeak, _tpsTtft, _tpsPrefill, _tpsTokens;
    private readonly NumText _vramModel, _vramOther, _vramFree, _vramPct, _ramLlm, _ramModel, _ramFree, _ramPct;
    private readonly NumText _gpuTemp, _gpuPower, _gpuClock, _genTokens, _genElapsed, _genTps, _genFourth;

    // backend-derived state
    private double _modelVram, _modelRam, _modelSize;
    private bool _splitUnknown;
    private DateTimeOffset? _expires;
    private string _genReq = "";
    private double _genSeen;
    private bool? _genShown;
    private double _lastVramTotal = -1, _lastRamTotal = -1, _lastPowerLimit = -1;
    private long _pcieKey = -1;
    private int _lastSecond = -1, _frames, _tempLevel = -1;
    private bool _blinkOn;
    private string _modelsKey = "", _statsKey = "", _recentKey = "", _procsKey = "", _diagKey = "", _chipsKey = "", _systemKey = "";
    private TaskCompletionSource<bool>? _dialog;
    private readonly HashSet<string> _modelBusy = new();
    private double _lastLiveAt = -10;
    private GenPhase? _phaseShown;

    // agent.log feed state
    private bool _logSeeded;
    private bool? _logConn;
    private double _logEventTs;
    private readonly List<(string role, string content)> _chat = new(); // questions and answers of this session, so follow-ups make sense

    private static readonly Brush OkB = Pal.WhiteB, WarnB = Pal.B(Pal.C("#BDBDBD")), CritB = Pal.CritB, DimB = Pal.DimB, IdleB = Pal.B(Pal.C("#9A9A9A"));

    public MainWindow()
    {
        InitializeComponent();
        var st = App.Settings;
        Topmost = st.AlwaysOnTop;
        PinBtn.IsChecked = st.AlwaysOnTop;

        // ---- charts: series differ by luminance + line style only ----
        MemChart.Series.Add(new ChartSeries(Series.Vram, "VRAM", Pal.Vram, "GB"));
        MemChart.Series.Add(new ChartSeries(Series.Ram, "RAM", Pal.Ram, "GB") { Fill = false, Line = Pal.DashKind.Dash, Thickness = 1.6 });
        MemChart.Series.Add(new ChartSeries(Series.LlmRam, "LLM", Pal.C("#7A7A7A"), "GB") { Fill = false, Line = Pal.DashKind.Dot, Thickness = 1.6 });
        MemChart.RefLines.Add(new RefLine("VRAM TOTAL", Pal.C("#BDBDBD"), () => _hub.LatestHw?.VramTotalGb ?? 0));
        MemChart.RefLines.Add(new RefLine("MODEL", Pal.C("#8A8A8A"), () => _modelSize));
        MemChart.MinMax = 8;

        TpsChart.Series.Add(new ChartSeries(Series.Tps, "WRITE", Pal.Tps, "tok/s"));
        TpsChart.Average = () => _hub.LiveGen?.AvgTps ?? _hub.Backend.Last?.TokPerS ?? 0;
        TpsChart.AverageLabel = "AVG WRITE";
        TpsChart.MinMax = 10;
        TpsChart.EmptyText = $"NO DATA FROM PROXY :{BackendClient.ProxyPort}";

        GpuChart.Series.Add(new ChartSeries(Series.GpuUtil, "UTIL", Pal.Gpu, "%", 0));
        GpuChart.Series.Add(new ChartSeries(Series.MemCtrl, "MEM", Pal.Ram, "%", 0) { Fill = false, Line = Pal.DashKind.Dash, Thickness = 1.4 });
        GpuChart.Series.Add(new ChartSeries(Series.Power, "PWR", Pal.C("#7A7A7A"), "%", 0)
        {
            Fill = false, Line = Pal.DashKind.Dot, Thickness = 1.6,
            Transform = w => { var lim = _hub.LatestHw?.PowerLimitW ?? 0; return lim > 0 ? w / lim * 100 : 0; },
        });

        foreach (var (chart, seg) in new[] { (MemChart, SegMem), (TpsChart, SegTps), (GpuChart, SegGpu) })
        {
            _charts.Add(chart);
            _chartSegs[chart] = seg;
            chart.WindowSeconds = st.ChartWindow;
            var c = chart;
            BuildSeg(seg, Windows_(), st.ChartWindow, v => c.WindowSeconds = v);
        }
        BuildSeg(SegFps, (new[] { 30, 60, 0 }, new[] { "30", "60", "MAX" }), st.MaxFps, v => { App.Settings.MaxFps = Live.MaxFps = v; App.Settings.Save(); });
        BuildSeg(SegDefault, Windows_(), st.ChartWindow, v =>
        {
            App.Settings.ChartWindow = v; App.Settings.Save();
            foreach (var c in _charts) { c.WindowSeconds = v; SelectSeg(_chartSegs[c], v); }
        });

        ModelSplit.SetBrushes(Pal.WhiteB, Pal.HatchB);

        // ---- animated numbers ----
        _tpsBig = new NumText(s => TpsBig.Text = s, 1, "") { Omega = 14, MaxHz = 30 };
        _nums.Add(_tpsBig);
        _heroRead = new NumText(HeroRead, 0); _nums.Add(_heroRead);
        _tpsAvg = N(TpsAvg, 1); _tpsLast = N(TpsLast, 1); _tpsPeak = N(TpsPeak, 1);
        _tpsTtft = N(TpsTtft, 0, " MS"); _tpsPrefill = N(TpsPrefill, 0); _tpsTokens = N(TpsTokens, 0);
        _vramModel = N(VramModel, 1, " GB"); _vramOther = N(VramOther, 1, " GB"); _vramFree = N(VramFree, 1, " GB"); _vramPct = N(VramPct, 0, "% USED");
        _ramLlm = N(RamLlm, 1, " GB"); _ramModel = N(RamModel, 1, " GB"); _ramFree = N(RamFree, 1, " GB"); _ramPct = N(RamPct, 0, "% USED");
        _gpuTemp = N(GpuTemp, 0); _gpuPower = N(GpuPower, 0); _gpuClock = N(GpuClock, 0);
        _genTokens = N(GenTokens, 0); _genElapsed = N(GenElapsed, 1, " S"); _genTps = N(GenTps, 1); _genFourth = N(GenFourth, 0);

        // ---- settings page ----
        OptSmooth.IsChecked = st.Smooth; OptFill.IsChecked = st.ShowFill; OptTop.IsChecked = st.AlwaysOnTop; OptWidget.IsChecked = st.WidgetAtStartup;
        OptOpacity.Value = st.WidgetOpacity; OptOpacityText.Text = Fmt.Num(st.WidgetOpacity * 100, 0) + "%";
        SettingsPath.Text = "FILE: " + System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "NeuralTelemetry", "settings.json");
        GpuNameText.Text = _hub.GpuName.Replace("NVIDIA ", "").ToUpperInvariant();
        GpuShort.Text = _hub.GpuName.Replace("NVIDIA ", "").Replace("GeForce ", "").Replace("(TM)", "").Replace("(R)", "").ToUpperInvariant();
        NvmlText.Text = _hub.GpuSource switch { "NVML" => "NVML 20HZ", "WINDOWS" => "WIN COUNTERS", _ => "NO GPU SENSOR" };
        ProxyPortText.Text = ":" + BackendClient.ProxyPort; BackendPortText.Text = ":" + BackendClient.MonitorPort;
        for (int i = 0; i < SceneList.All.Length; i++)
        {
            int n = i;
            var tab = new RadioButton { Content = SceneList.All[i].Name, GroupName = "scene", Style = (Style)FindResource("Seg") };
            tab.Checked += (_, _) => { if (_scene != n) SetScene(n); }; // Checked, not Click: screen readers select without clicking
            SceneTabs.Children.Add(tab);
        }
        AutoSceneBox.IsChecked = st.AutoScene;
        SetScene(SceneList.IndexOf(st.Scene), false);

        _hub.BackendStateChanged += OnBackendState;
        _hub.ConnectionChanged += OnConnection;
        _hub.GenerationFinished += OnGenFinished;
        Loaded += OnLoaded;
        Closed += OnClosed;
        SizeChanged += (_, _) => ApplyResponsive();
        _init = true;
    }

    private NumText N(TextBlock tb, int dec, string suffix = "") { var n = new NumText(tb, dec, suffix); _nums.Add(n); return n; }

    protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi)
    {
        base.OnDpiChanged(oldDpi, newDpi);
        Deck.Scene = new DeckScene { Dpi = (float)newDpi.DpiScaleX };
    }

    private void OnLoaded(object? sender, RoutedEventArgs e)
    {
        Deck.Scene = new DeckScene { Dpi = (float)VisualTreeHelper.GetDpi(this).DpiScaleX };
        _live.AddRange(Live.Descendants<ILive>(this));
        Log("SYS", "neural telemetry online // " + (_hub is DemoHub ? "DEMO HUB (simulated data)" : "LIVE HUB"), true);
        Log("GPU", _hub.GpuName + " // source: " + _hub.GpuSource.ToLowerInvariant());
        ApplyBackend(_hub.Backend);
        ApplyDwm();
        HwndSource.FromHwnd(new WindowInteropHelper(this).Handle)?.AddHook(WndProc);
        CompositionTarget.Rendering += OnRendering;
    }

    private void OnClosed(object? sender, EventArgs e)
    {
        CompositionTarget.Rendering -= OnRendering;
        _hub.BackendStateChanged -= OnBackendState;
        _hub.ConnectionChanged -= OnConnection;
        _hub.GenerationFinished -= OnGenFinished;
    }

    // Hub events arrive on background threads: marshal asynchronously, never block the producer.
    private void OnBackendState(BackendState s) => Dispatcher.BeginInvoke(() => ApplyBackend(s));
    private void OnConnection(bool c) => Dispatcher.BeginInvoke(() => ApplyBackend(_hub.Backend));
    private void OnGenFinished(GenRecord r) { if (Sane(r)) Dispatcher.BeginInvoke(() => Log("GEN", GenLine(r), true)); }

    /// <summary>Legacy DB rows from the old server recorded buffered replies as absurd speeds: hide them everywhere.</summary>
    private static bool Sane(GenRecord? r) => r != null && r.TokPerS < 5000;

    // =====================================================================
    // Frame loop: the ONLY per-frame work in this window.
    // =====================================================================
    private void OnRendering(object? sender, EventArgs e)
    {
        var rt = ((RenderingEventArgs)e).RenderingTime;
        if (!Live.Commit(rt, ref _lastRender, out double dt)) return;
        if (WindowState == WindowState.Minimized || !IsVisible) return;
        _frames++;

        double now = _hub.Now;
        bool dash = PageDash.IsVisible;
        if (dash)
        {
            UpdateTargets(now);
            foreach (var n in _nums) n.Tick(dt);
        }
        foreach (var l in _live) if (((UIElement)l).IsVisible) l.Tick(now, dt);

        // 2 Hz blink while generating (a cached title bar re-rasterises only on the flip)
        bool blink = _hub.LiveGen != null && ((int)(now * 4) & 1) == 0;
        if (blink != _blinkOn)
        {
            _blinkOn = blink;
            StatusGlow.Opacity = blink ? 0.9 : 0;
            if (_genShown == true) StatusDot.Fill = blink ? OkB : DimB;
        }

        int sec = (int)now;
        if (sec != _lastSecond) { _lastSecond = sec; EverySecond(now); }
    }

    private void EverySecond(double now)
    {
        UpdateCountdown();
        ClockText.Text = Fmt.Time(DateTime.Now);
        var up = TimeSpan.FromSeconds(now);
        UptimeText.Text = string.Create(Fmt.Inv, $"{(int)up.TotalHours:00}:{up.Minutes:00}:{up.Seconds:00}");
        FpsText.Text = _frames + " FPS";
        _frames = 0;
        if (PageDash.IsVisible) HeroCost.Text = string.Create(Fmt.Inv, $"{(Stage.IsVisible ? Stage.CostMs : Field.CostMs):0.0} MS");
        if (PageNeural.IsVisible)
            NeuralPanel.Meta = PageStage.IsVisible ? string.Create(Fmt.Inv, $"{PageStage.BufferWidth}x{PageStage.BufferHeight} PX  //  {PageStage.CostMs:0.0} MS/FRAME") : string.Create(Fmt.Inv, $"{PageField.CostMs:0.0} MS/FRAME");
        if (App.Settings.AutoScene && (PageDash.IsVisible || PageNeural.IsVisible) && ++_sceneSecs >= 20) SetScene(_scene + 1, false);
    }

    // =====================================================================
    // Animations: the dashboard and the NEURAL page show the same scene
    // =====================================================================
    private int _scene, _sceneSecs;

    private async void SetScene(int index, bool save = true)
    {
        _scene = (index + SceneList.All.Length) % SceneList.All.Length;
        _sceneSecs = 0;
        var (name, create) = SceneList.All[_scene];
        Stage.Visibility = PageStage.Visibility = create != null ? Visibility.Visible : Visibility.Collapsed;
        Field.Visibility = PageField.Visibility = HeroPill.Visibility = create == null ? Visibility.Visible : Visibility.Collapsed;
        HeroPanel.Title = NeuralPanel.Title = "NEURAL // " + name;
        HeroScene.Text = string.Create(Fmt.Inv, $"{name} {_scene + 1:00}/{SceneList.All.Length}");
        if (create == null) HeroFoot.Text = NeuralFoot.Text = "1 PULSE = 1 TOKEN  //  BRIDGE = PCIe RX/TX  //  LIT THREADS = MEMORY USED  //  GPU PULSES = UTIL";
        ((RadioButton)SceneTabs.Children[_scene]).IsChecked = true;
        if (save) { App.Settings.Scene = name; App.Settings.Save(); }
        if (create == null) return;
        int mine = _scene;
        var (small, big) = await Task.Run(() => (create(), create())); // building thousands of nodes takes a moment; one instance per stage
        if (mine != _scene) return;
        Stage.Scene = small; PageStage.Scene = big;
        HeroFoot.Text = NeuralFoot.Text = small.Legend;
    }

    private void PrevScene_Click(object sender, RoutedEventArgs e) => SetScene(_scene - 1);
    private void NextScene_Click(object sender, RoutedEventArgs e) => SetScene(_scene + 1);
    private void Expand_Click(object sender, RoutedEventArgs e) => NavNeural.IsChecked = true;
    private void AutoScene_Click(object sender, RoutedEventArgs e) { App.Settings.AutoScene = AutoSceneBox.IsChecked == true; _sceneSecs = 0; App.Settings.Save(); }

    private void UpdateTargets(double now)
    {
        var hw = _hub.LatestHw;
        var b = _hub.Backend;
        if (hw != null)
        {
            double used = hw.VramUsedGb, total = Math.Max(hw.VramTotalGb, 0.1);
            double model = Math.Min(_modelVram, used);
            VramRing.Total = total; VramRing.Primary = model; VramRing.Secondary = Math.Max(0, used - model);
            _vramModel.Target = model; _vramModel.Blank = _ramModel.Blank = _splitUnknown; _vramOther.Target = Math.Max(0, used - model); _vramFree.Target = Math.Max(0, total - used);
            _vramPct.Target = used / total * 100;
            if (Math.Abs(total - _lastVramTotal) > 0.01) { _lastVramTotal = total; VramRing.Unit = "/ " + Fmt.Num(total, 1) + " GB"; }

            double ru = hw.RamUsedGb, rtot = Math.Max(hw.RamTotalGb, 0.1), oll = Math.Min(hw.LlmRamGb, ru);
            RamRing.Total = rtot; RamRing.Primary = oll; RamRing.Secondary = Math.Max(0, ru - oll);
            _ramLlm.Target = oll; _ramModel.Target = _modelRam; _ramFree.Target = Math.Max(0, rtot - ru);
            _ramPct.Target = ru / rtot * 100;
            if (Math.Abs(rtot - _lastRamTotal) > 0.01) { _lastRamTotal = rtot; RamRing.Unit = "/ " + Fmt.Num(rtot, 1) + " GB"; }

            GpuRing.Primary = hw.GpuUtil;
            _gpuTemp.Target = hw.TempC; _gpuPower.Target = hw.PowerW; _gpuClock.Target = hw.SmClockMhz;
            if (Math.Abs(hw.PowerLimitW - _lastPowerLimit) > 0.5) { _lastPowerLimit = hw.PowerLimitW; GpuPowerLimit.Text = "/" + Fmt.Num(hw.PowerLimitW, 0) + " W"; }
            int tl = hw.TempC >= 83 ? 2 : hw.TempC >= 75 ? 1 : 0;
            if (tl != _tempLevel) { _tempLevel = tl; TempDot.Visibility = tl > 0 ? Visibility.Visible : Visibility.Collapsed; TempDot.Fill = tl == 2 ? CritB : WarnB; }
            long pk = (long)Math.Round(hw.PcieRxMBs / 10) * 100000 + (long)Math.Round(hw.PcieTxMBs / 10);
            if (pk != _pcieKey) { _pcieKey = pk; GpuPcie.Text = double.IsNaN(hw.PcieRxMBs) ? "–" : "RX " + Fmt.Num(Math.Round(hw.PcieRxMBs / 10) * 10, 0) + " TX " + Fmt.Num(Math.Round(hw.PcieTxMBs / 10) * 10, 0); }
        }

        var g = _hub.LiveGen;
        var last = Sane(b.Last) ? b.Last : null;
        _tpsBig.Target = g != null ? _hub.CurrentTps : last?.TokPerS ?? 0;
        _tpsLast.Target = last?.TokPerS ?? 0; _tpsLast.Blank = last == null;
        double peak = Math.Max(b.Session.PeakTps, g?.LiveTps ?? 0);
        _tpsPeak.Target = peak; _tpsPeak.Blank = peak <= 0;
        if (g != null)
        {
            if (g.Req != _genReq)
            {
                _genReq = g.Req;
                _genSeen = now - (g.TtftMs / 1000 + (g.AvgTps > 0 ? g.Tokens / g.AvgTps : 0));
                Log("STRM", g.Req + " -> " + Short(g.Model) + (g.PromptTokens > 0 ? " // prompt " + Fmt.Num(g.PromptTokens, 0) + " tok" : ""));
            }
            _tpsAvg.Target = g.AvgTps; _tpsAvg.Blank = g.AvgTps <= 0;
            _tpsTtft.Target = g.TtftMs; _tpsTtft.Blank = g.TtftMs <= 0;
            double pre = g.PromptTokens > 0 && g.TtftMs > 0 ? g.PromptTokens / (g.TtftMs / 1000) : 0;
            _tpsPrefill.Target = pre; _tpsPrefill.Blank = pre <= 0;
            _tpsTokens.Target = g.Tokens; _tpsTokens.Blank = false;
            _genTokens.Target = g.Tokens; _genElapsed.Target = now - _genSeen; _genTps.Target = g.LiveTps; _genFourth.Target = g.Active;
            _genTokens.Blank = _genElapsed.Blank = _genTps.Blank = _genFourth.Blank = false;
        }
        else
        {
            _tpsAvg.Target = last?.TokPerS ?? 0; _tpsAvg.Blank = last == null;
            _tpsTtft.Target = last?.TtftMs ?? 0; _tpsTtft.Blank = last is not { TtftMs: > 0 };
            _tpsPrefill.Target = last?.PrefillTokPerS ?? 0; _tpsPrefill.Blank = last == null || last.PrefillTokPerS <= 0;
            _tpsTokens.Target = last?.CompletionTokens ?? 0; _tpsTokens.Blank = last == null;
            _genTokens.Target = last?.CompletionTokens ?? 0; _genElapsed.Target = last?.DurationS ?? 0;
            _genTps.Target = last?.TokPerS ?? 0; _genFourth.Target = last?.TtftMs ?? 0;
            _genTokens.Blank = _genElapsed.Blank = _genTps.Blank = last == null; _genFourth.Blank = _tpsTtft.Blank;
        }
        _heroRead.Target = _tpsPrefill.Target; _heroRead.Blank = _tpsPrefill.Blank; // same READ figure as the stats card
        var ph = SignalField.PhaseOf(_hub, now, ref _lastLiveAt);
        if (ph != _phaseShown)
        {
            _phaseShown = ph;
            HeroState.Text = ph switch { GenPhase.Prefill => "● PREFILL", GenPhase.Write => "● GENERATING", _ => "IDLE" };
            HeroState.Foreground = ph == GenPhase.Idle ? DimB : OkB;
            HeroReadLabel.Text = ph == GenPhase.Prefill ? "READ LAST" : "READ";
        }
        bool isGen = g != null;
        if (_genShown != isGen)
        {
            _genShown = isGen;
            _genTokens.Snap(); _genElapsed.Snap(); _genTps.Snap(); _genFourth.Snap(); _tpsBig.Snap();
            GenPanel.Title = isGen ? "GEN // LIVE" : "GEN // LAST";
            GenPanel.Active = isGen;
            HeroPanel.Active = isGen;
            GenFourthLabel.Text = isGen ? "ACTIVE REQ" : "TTFT (MS)";
            GenPillText.Text = isGen ? "● GENERATING" : "IDLE";
            GenPillText.Foreground = isGen ? Pal.BlackB : IdleB;
            GenPill.Background = isGen ? Pal.WhiteB : Pal.BlackB;
            HeroTpsLabel.Text = isGen ? "WRITE // LIVE" : "WRITE // LAST";
            TpsBig.Foreground = isGen ? Pal.WhiteB : IdleB;
            TpsBig.Glow = isGen ? 1 : 0.2;
            StatusDot.Fill = isGen ? OkB : _hub.BackendConnected ? IdleB : CritB;
            UpdateGenFoot();
        }
    }

    private void UpdateGenFoot()
    {
        var g = _hub.LiveGen;
        var last = _hub.Backend.Last;
        if (g != null) GenFoot.Text = g.Model + (g.PromptTokens > 0 ? " // PROMPT " + Fmt.Num(g.PromptTokens, 0) + " TOK" : "");
        else if (last != null) GenFoot.Text = $"{last.Model} // {last.Endpoint} // {FormatTime(last.Ts)}";
        else GenFoot.Text = "NO GENERATION RECORDED YET.";
    }

    private void UpdateCountdown()
    {
        if (_expires is not { } exp) { ExpireBadge.Visibility = Visibility.Collapsed; return; }
        ExpireBadge.Visibility = Visibility.Visible;
        var left = exp - DateTimeOffset.Now;
        ExpireText.Text = left.TotalDays > 30 ? "PINNED"
            : left.TotalSeconds <= 0 ? "EXPIRING"
            : left.TotalHours >= 1 ? string.Create(Fmt.Inv, $"{(int)left.TotalHours}H {left.Minutes:00}M")
            : string.Create(Fmt.Inv, $"{left.Minutes:00}:{left.Seconds:00}");
    }

    // =====================================================================
    // agent.log: real events only (what the assistant noticed, generations, streams, actions)
    // =====================================================================
    private void Log(string tag, string text, bool hi = false, DateTime? at = null)
    {
        AgentLogView.Add(tag, text, hi, at);
        LogPanel.Meta = AgentLogView.Count.ToString("000", Fmt.Inv) + " EVT  //  TAIL -F";
    }

    private static string Short(string model) => model.EndsWith(":latest", StringComparison.Ordinal) ? model[..^7] : model;

    private static string GenLine(GenRecord r) =>
        Short(r.Model) + " write " + Fmt.Num(r.TokPerS, 1) + " t/s // read " + (r.PrefillTokPerS > 0 ? Fmt.Num(r.PrefillTokPerS, 0) + " t/s" : "–") + " // " + Fmt.Num(r.CompletionTokens, 0) + " tok // ttft " + Fmt.Ms(r.TtftMs).ToLowerInvariant() + " // " + Fmt.Num(r.DurationS, 1) + " s";

    private void LogBackend(BackendState s, bool conn)
    {
        if (_logConn != conn) { _logConn = conn; Log("LINK", conn ? $"backend :{BackendClient.MonitorPort} connected" : $"backend :{BackendClient.MonitorPort} offline // starting server…", !conn); }
        if (!conn) return;
        if (!_logSeeded)
        {
            _logSeeded = true;
            foreach (var r in s.Recent.Where(Sane).Take(8).Reverse())
                Log("GEN", GenLine(r), false, DateTimeOffset.FromUnixTimeMilliseconds((long)(r.Ts * 1000)).LocalDateTime);
        }
        foreach (var e in s.Events.Where(e => e.Ts > _logEventTs).Reverse())
            Log(e.Level switch { "ok" => "OK", "warn" => "WARN", "crit" => "CRIT", _ => "INFO" }, e.Title + " // " + e.Detail, e.Level is "warn" or "crit",
                DateTimeOffset.FromUnixTimeMilliseconds((long)(e.Ts * 1000)).LocalDateTime);
        _logEventTs = Math.Max(_logEventTs, s.Events.Count > 0 ? s.Events[0].Ts : 0);
        AssistantLineBar.Say(s.Assistant);
    }

    // =====================================================================
    // Backend state (1 Hz). Lists are rebuilt only when their content key changes.
    // =====================================================================
    private void ApplyBackend(BackendState s)
    {
        bool conn = _hub.BackendConnected;
        SetChip(DotBackend, ChipBackend, conn, "Backend", true);
        SetChip(DotProxy, ChipProxy, conn, "Measuring proxy: point your clients here", true);
        BuildProviderChips(conn ? s.Providers : new());
        UpdateSystem(s);
        LogBackend(s, conn);

        if (!conn) ShowBanner(_hub.BackendProblem.Length > 0 ? _hub.BackendProblem : "BACKEND OFFLINE — STARTING…", _hub.BackendProblem.Length > 0);
        else if (!s.LlmOnline) ShowBanner("NO LLM SERVER FOUND — START OLLAMA, LM STUDIO, LLAMA.CPP… IT IS DETECTED AUTOMATICALLY.", false);
        else Banner.Visibility = Visibility.Collapsed;
        if (_genShown == false) StatusDot.Fill = conn ? IdleB : CritB;

        // active model
        var lm = s.LoadedModels.FirstOrDefault();
        _modelVram = s.LoadedModels.Sum(m => m.VramGb);
        _modelRam = s.LoadedModels.Sum(m => m.RamGb);
        _modelSize = s.LoadedModels.Sum(m => m.SizeGb);
        _splitUnknown = s.LoadedModels.Any(m => !m.SplitKnown);
        ModelChipText.Text = lm?.Name ?? "NO MODEL";
        HeroModel.Text = lm != null ? Short(lm.Name) : !conn ? "BACKEND OFFLINE" : s.LlmOnline ? "NO MODEL LOADED" : "NO LLM SERVER";
        ModelPanel.Visibility = lm != null ? Visibility.Visible : Visibility.Collapsed;
        ModelEmpty.Visibility = lm != null ? Visibility.Collapsed : Visibility.Visible;
        if (lm != null)
        {
            ModelName.Text = lm.Name;
            ModelFamily.Text = Or(lm.Family, "FAMILY ?").ToUpperInvariant();
            ModelParams.Text = Or(lm.Params, "PARAMS ?").ToUpperInvariant();
            ModelQuant.Text = Or(lm.Quant, "QUANT ?").ToUpperInvariant();
            ModelSize.Text = lm.SizeGb > 0 ? Fmt.Gb(lm.SizeGb) + " GB" : "SIZE ?";
            ModelProvider.Text = lm.Provider;
            SplitPanel.Visibility = lm.SplitKnown ? Visibility.Visible : Visibility.Collapsed;
            double tot = Math.Max(lm.SizeGb, lm.VramGb + lm.RamGb);
            ModelSplit.Total = Math.Max(tot, 0.01);
            ModelSplit.Set(0, lm.VramGb); ModelSplit.Set(1, lm.RamGb);
            SplitGpu.Text = Fmt.Gb(lm.VramGb) + " GB // " + Fmt.Num(tot > 0 ? lm.VramGb / tot * 100 : 0, 0) + "%";
            SplitRam.Text = Fmt.Gb(lm.RamGb) + " GB // " + Fmt.Num(tot > 0 ? lm.RamGb / tot * 100 : 0, 0) + "%";
            ModelCtx.Text = lm.ContextLength > 0 ? Fmt.Num(lm.ContextLength, 0) + " TOK" : "–";
            _expires = DateTimeOffset.TryParse(lm.ExpiresAt, Fmt.Inv, System.Globalization.DateTimeStyles.None, out var exp) ? exp : null;
        }
        else _expires = null;
        UpdateCountdown();
        UnloadBtn.IsEnabled = lm is { CanManage: true } && conn;
        BenchBtn.IsEnabled = lm != null && conn;
        if (_genShown == false) UpdateGenFoot();

        // diagnostics
        var diags = s.Diagnostics.ToList();
        if (_hub.LatestHw?.TempC >= 83) diags.Insert(0, new Diagnostic { Level = "warn", Title = "HIGH GPU TEMPERATURE", Detail = "Above 83 °C the GPU may lower its clocks." });
        if (s.LoadedModels.Count == 0 && _hub.LatestHw is { VramTotalGb: >= 2 } vr && vr.VramUsedGb > vr.VramTotalGb * 0.3)
        {
            var top = _hub.GpuProcs.FirstOrDefault(p => p.VramMb <= vr.VramUsedGb * 1024);
            diags.Insert(0, new Diagnostic { Level = "warn", Title = $"{Fmt.Gb(vr.VramUsedGb)} GB OF VRAM ALREADY IN USE",
                Detail = $"Other programs leave {Fmt.Gb(vr.VramTotalGb - vr.VramUsedGb)} GB for models" + (top != null ? $". The largest is {top.Name}." : ".") });
        }
        // the driver then moves memory to system RAM without telling anyone: the model looks fine but crawls
        if (_modelVram > 0 && _hub.LatestHw is { VramTotalGb: >= 2 } full && full.VramUsedGb > full.VramTotalGb * 0.95)
            diags.Insert(0, new Diagnostic { Level = "warn", Title = $"VRAM FULL ({Fmt.Gb(full.VramUsedGb)} OF {Fmt.Gb(full.VramTotalGb)} GB)",
                Detail = "Generation can become very slow. Close other programs that use the GPU" + (lm?.ContextLength > 8192 ? $", or load the model with a context smaller than {Fmt.Num(lm.ContextLength, 0)}." : ".") });
        string dk = string.Join("|", diags.Select(d => d.Level + d.Title + d.Detail));
        if (dk != _diagKey)
        {
            _diagKey = dk;
            DiagList.ItemsSource = diags.Count == 0
                ? new[] { new DiagRow(Pal.LevelBrush("ok"), "ALL CLEAR", "No issues detected.") }
                : diags.Select(d => new DiagRow(Pal.LevelBrush(d.Level), d.Title, d.Detail)).ToArray();
        }

        // installed models
        string mk = conn + string.Join("|", s.InstalledModels.Select(m => m.Name + m.Provider + m.Active + _modelBusy.Contains(m.Name) + m.Fit + m.SizeGb + m.Quant + m.Params + m.Task + m.Format));
        if (mk != _modelsKey)
        {
            _modelsKey = mk;
            ModelsList.ItemsSource = s.InstalledModels.Select(m =>
            {
                bool busy = _modelBusy.Contains(m.Name);
                bool hybrid = m.Fit.Length > 0 && !m.Fit.Contains("100%");
                return new ModelRow(m.Name, Or(m.Params, "–"), Or(m.Quant, Or(m.Format, "–")), m.SizeGb > 0 ? Fmt.Gb(m.SizeGb) + " GB" : "–",
                    m.Fit.Length == 0 ? "–" : m.Fit.ToUpperInvariant(),
                    Pal.BlackB, hybrid ? Pal.B(Pal.C("#8A8A8A")) : Pal.WhiteB,
                    m.Active ? Visibility.Visible : Visibility.Hidden,
                    busy ? (m.Active ? "UNLOADING…" : "LOADING…") : m.Active ? "UNLOAD" : "LOAD", m.Active, !busy && conn,
                    (m.Active ? "Unload " : "Load ") + m.Name, m.Provider,
                    m.CanManage ? Visibility.Visible : Visibility.Hidden, m.Url,
                        string.Join("  //  ", new[] { m.Name, m.Task, m.Family, m.Format, m.ContextMax > 0 ? Fmt.Num(m.ContextMax, 0) + " tokens of context" : "" }.Where(x => x.Length > 0)));
            }).ToArray();
            ModelsSubtitle.Text = $"{s.InstalledModels.Count} models served by your local servers or found on disk. FIT is estimated for this PC.";
            ModelsEmpty.Visibility = s.InstalledModels.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        // per-model stats
        string sk = string.Join("|", s.ModelStats.Select(m => m.Model + m.Runs + Math.Round(m.AvgTps, 1)));
        if (sk != _statsKey)
        {
            _statsKey = sk;
            double best = Math.Max(1, s.ModelStats.Select(m => m.AvgTps).DefaultIfEmpty(1).Max());
            StatsList.ItemsSource = s.ModelStats.Select(m => new StatRow(m.Model, Fmt.Num(m.Runs, 0), Fmt.Num(m.AvgTps, 1),
                new GridLength(Math.Max(0.001, m.AvgTps / best), GridUnitType.Star), new GridLength(Math.Max(0.001, 1 - m.AvgTps / best), GridUnitType.Star),
                Fmt.Num(m.BestTps, 1), Fmt.Ms(m.AvgTtftMs), m.AvgPrefillTps > 0 ? Fmt.Num(m.AvgPrefillTps, 0) + " t/s" : "–")).ToArray();
            StatsEmpty.Visibility = s.ModelStats.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        // recent generations + session
        string rk = s.Recent.Count + ":" + (s.Recent.Count > 0 ? s.Recent[0].Id : 0);
        if (rk != _recentKey)
        {
            _recentKey = rk;
            var recent = s.Recent.Where(Sane).ToArray();
            RecentList.ItemsSource = recent.Select(r => new RecRow(FormatTime(r.Ts), r.Model, r.Endpoint, Fmt.Num(r.PromptTokens, 0), Fmt.Num(r.CompletionTokens, 0),
                Fmt.Ms(r.TtftMs), Fmt.Num(r.TokPerS, 1), r.PrefillTokPerS > 0 ? Fmt.Num(r.PrefillTokPerS, 0) + " t/s" : "–", Fmt.Num(r.DurationS, 1) + " s")).ToArray();
            RecentEmpty.Visibility = recent.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
            var chrono = recent.Take(40).Reverse().ToArray();
            HistBars.SetData(chrono.Select(r => r.TokPerS).ToArray(),
                chrono.Select(r => $"WRITE {Fmt.Num(r.TokPerS, 1)} TOK/S // READ {(r.PrefillTokPerS > 0 ? Fmt.Num(r.PrefillTokPerS, 0) : "–")} TOK/S // {FormatTime(r.Ts)}\n{Fmt.Num(r.CompletionTokens, 0)} TOKENS // TTFT {Fmt.Ms(r.TtftMs).ToUpperInvariant()}").ToArray(),
                s.Session.AvgTps);
            BarsCaption.Text = chrono.Length == 0 ? "" : $"LAST {chrono.Length} REQUESTS  //  DASHED = SESSION AVG";
        }
        SessTokens.Text = Fmt.Num(s.Session.TotalTokens, 0);
        SessReq.Text = Fmt.Num(s.Session.TotalRequests, 0);
        SessAvg.Text = s.Session.TotalRequests > 0 ? Fmt.Num(s.Session.AvgTps, 1) : "–";
        SessPeak.Text = s.Session.PeakTps > 0 ? Fmt.Num(s.Session.PeakTps, 1) : "–";

        // GPU processes
        // Windows reports impossible figures for some processes (more than the whole card): leave them out
        double totalGb = _hub.LatestHw?.VramTotalGb ?? double.NaN, totalMb = totalGb > 0 ? totalGb * 1024 : double.MaxValue;
        var procs = _hub.GpuProcs.Where(p => p.VramMb <= totalMb).ToArray();
        string pk = string.Join("|", procs.Select(p => p.Pid + p.Name + Math.Round(p.VramMb / 16)));
        if (pk != _procsKey)
        {
            _procsKey = pk;
            ProcList.ItemsSource = procs.Select(p => new ProcRow(p.Pid, p.Pid.ToString(Fmt.Inv), p.Name,
                p.VramMb >= 1024 ? Fmt.Num(p.VramMb / 1024, 2) + " GB" : Fmt.Num(p.VramMb, 0) + " MB",
                new GridLength(Math.Clamp(p.VramMb / totalMb, 0.001, 1), GridUnitType.Star), new GridLength(Math.Clamp(1 - p.VramMb / totalMb, 0.001, 1), GridUnitType.Star))).ToArray();
            ProcsEmpty.Visibility = procs.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
            ProcsSubtitle.Text = procs.Length == 0 ? "Video memory used by each process."
                : $"{procs.Length} processes // {Fmt.Num(_hub.LatestHw?.VramUsedGb ?? double.NaN, 1)} of {Fmt.Num(totalGb, 1)} GB in use. Per-process figures come from Windows and can overlap.";
        }
    }

    private static string PortOf(ProviderInfo p) => Uri.TryCreate(p.Url, UriKind.Absolute, out var u) ? (u.IsLoopback ? "" : u.Host) + ":" + u.Port : "";

    /// <summary>One title-bar chip per server found; from the third on they share a "+N" chip.</summary>
    private void BuildProviderChips(List<ProviderInfo> ps)
    {
        string key = string.Join("|", ps.Select(p => p.Url + p.Name + p.Models));
        if (key == _chipsKey && ProviderChips.Children.Count > 0) return;
        _chipsKey = key;
        ProviderChips.Children.Clear();
        if (ps.Count == 0) { AddChip("NO LLM SERVER", "", "Start a local LLM server: it is detected automatically", false); return; }
        foreach (var p in ps.Take(2)) AddChip(p.Name.ToUpperInvariant(), PortOf(p), $"{p.Name} — {p.Url} — {p.Models} models", true);
        if (ps.Count > 2) AddChip("+" + (ps.Count - 2), "", string.Join("\n", ps.Skip(2).Select(p => $"{p.Name} — {p.Url}")), true);
    }

    private void AddChip(string name, string port, string tip, bool on)
    {
        var row = new StackPanel { Orientation = Orientation.Horizontal };
        row.Children.Add(new System.Windows.Shapes.Ellipse { Width = 6, Height = 6, Fill = on ? OkB : CritB, VerticalAlignment = VerticalAlignment.Center });
        row.Children.Add(new TextBlock { Text = name, FontSize = 10.5, FontWeight = FontWeights.Bold, Margin = new Thickness(7, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
        if (port.Length > 0) row.Children.Add(new TextBlock { Text = port, FontSize = 10, Foreground = DimB, Margin = new Thickness(4, 0, 0, 0), VerticalAlignment = VerticalAlignment.Center });
        var chip = new Border { Style = (Style)FindResource("Chip"), Margin = new Thickness(6, 0, 0, 0), Child = row, ToolTip = tip };
        WindowChrome.SetIsHitTestVisibleInChrome(chip, true);
        ProviderChips.Children.Add(chip);
    }

    private void UpdateSystem(BackendState s)
    {
        var gpus = _hub.Gpus;
        GpusEmpty.Visibility = gpus.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        if (gpus.Count > 1) { GpuShort.ToolTip = string.Join("\n", gpus.Select(g => g.Name)); GpuTotal.Text = $"{gpus.Count} GPUS  //  "; }
        if (PageSystem.IsVisible)
            GpuList.ItemsSource = gpus.Select(g =>
            {
                double part = g.VramTotalGb > 0 && g.VramUsedGb >= 0 ? Math.Clamp(g.VramUsedGb / g.VramTotalGb, 0.001, 0.999) : 0.001;
                return new GpuRow(g.Name, $"{Fmt.Gb(g.VramUsedGb)} / {Fmt.Gb(g.VramTotalGb)} GB", new GridLength(part, GridUnitType.Star), new GridLength(1 - part, GridUnitType.Star),
                    Fmt.Num(g.Utilization, 0) + "%", Fmt.Num(g.TempC, 0) + " °C", Fmt.Num(g.PowerW, 0) + " W", g.Monitored ? "ON DASHBOARD" : "MONITOR", !g.Monitored);
            }).ToArray();

        MachinesHint.Visibility = s.Machines.Count < 2 ? Visibility.Visible : Visibility.Collapsed;
        MachinesHint.Text = s.Network.Enabled ? "Looking for other PCs: turn on MY NETWORK there too, with the same code." : "Other PCs appear here when you turn on MY NETWORK in SETTINGS.";
        if (PageSystem.IsVisible) MachineList.ItemsSource = s.Machines.Select(Row).ToArray();
        UpdateNetwork(s.Network);

        var pc = s.Hardware;
        double ram = _hub.LatestHw?.RamTotalGb ?? double.NaN;
        var rows = new (string Key, string Value)[]
        {
            ("CPU", _hub.CpuName + (pc.Cores > 0 ? $" // {pc.Cores} cores, {pc.Threads} threads, {Fmt.Num(pc.CpuMhz / 1000.0, 1)} GHz" : "")),
            ("RAM", Fmt.Gb(ram) + " GB" + (pc.RamModules > 0 ? $" // {pc.RamModules} x {pc.RamType} {pc.RamMts} MT/s".Replace("  ", " ") : "")),
            ("BOARD", pc.Board), ("NPU", pc.Npu), ("DISKS", string.Join(", ", pc.Disks)), ("SYSTEM", pc.Os), ("DRIVERS", string.Join(", ", pc.Gpus)),
            ("SENSORS", _hub.GpuSource switch { "NVML" => "NVIDIA NVML, all metrics", "WINDOWS" => "Windows counters, VRAM and load only", _ => "CPU and RAM only" }),
            ("SERVERS", s.Providers.Count == 0 ? "none running" : string.Join(", ", s.Providers.Select(p => $"{p.Name} {PortOf(p)} ({p.Models} models)"))),
        };
        string text = string.Join("\n", rows.Where(r => r.Value.Length > 0).Select(r => r.Key.PadRight(10) + r.Value));
        if (text != _systemKey) SystemText.Text = _systemKey = text;
    }

    private static MachineRow Row(MachineInfo m)
    {
        double total = m.Gpus.Sum(g => g.VramTotalGb), used = m.Gpus.Sum(g => g.VramUsedGb), load = m.Gpus.Count > 0 ? m.Gpus.Max(g => g.Load) : -1;
        string gpu = string.Join(", ", m.Gpus.GroupBy(g => g.Name).Select(g => (g.Count() > 1 ? g.Count() + " x " : "") + g.Key));
        var about = new[] { m.Address, m.Cpu, m.CpuPct >= 0 ? "CPU " + Fmt.Num(m.CpuPct, 0) + "%" : "", load >= 0 ? "GPU " + Fmt.Num(load, 0) + "%" : "",
            m.RamTotalGb > 0 ? $"RAM {Fmt.Gb(m.RamUsedGb)} / {Fmt.Gb(m.RamTotalGb)} GB" : "", m.Installed > 0 ? m.Installed + " models" : "", m.LatencyMs > 0 ? Fmt.Num(m.LatencyMs, 1) + " ms away" : "",
            m.Source switch { "engine" => "Only its LLM server is visible: run this program there to see its hardware", "worker" => "Lends its hardware to an engine on this PC", _ => "" } };
        return new MachineRow(m.Name + (m.Self ? " (this PC)" : ""), Or(gpu, "–"), total > 0 ? $"{Fmt.Gb(used)} / {Fmt.Gb(total)} GB" : "–",
            Or(string.Join(", ", m.Engines) + (m.Models.Count > 0 ? " // " + string.Join(", ", m.Models.Select(Short)) : ""), "–"), m.Tps >= 0.05 ? Fmt.Num(m.Tps, 1) : "–",
            !m.Online ? "OFFLINE" : m.Tps >= 0.05 ? "WRITING" : m.Source == "worker" ? "WORKER" : "ONLINE", string.Join("\n", about.Where(x => x.Length > 0)));
    }

    // =====================================================================
    // My network: the backend owns the switch and the code
    // =====================================================================
    private string _networkShown = "?";

    private void UpdateNetwork(NetworkInfo n)
    {
        OptNetwork.IsChecked = n.Enabled;
        NetworkCodeRow.Visibility = n.Enabled ? Visibility.Visible : Visibility.Collapsed;
        NetworkText.Text = n.Problem.Length > 0 ? n.Problem : n.Enabled ? "Write this code in the same place on your other PCs, or paste theirs here."
            : "Shows your other PCs that run this program, and looks for LLM servers near you. Off: nothing is sent or received.";
        if (n.Code == _networkShown || NetworkCode.IsKeyboardFocused) return; // do not overwrite what is being typed
        NetworkCode.Text = _networkShown = n.Code;
    }

    private async void Network_Click(object sender, RoutedEventArgs e) => await SetNetwork(OptNetwork.IsChecked == true, null);
    private async void NetworkCode_Click(object sender, RoutedEventArgs e) { _networkShown = "?"; await SetNetwork(true, NetworkCode.Text.Trim()); }

    private async Task SetNetwork(bool on, string? code)
    {
        var (ok, msg) = await _hub.PostActionAsync("/api/monitor/network", code == null ? new { enabled = on } : new { enabled = on, code });
        if (!ok) { Toast(msg, false); UpdateNetwork(_hub.Backend.Network); }
    }

    private static string Or(string s, string fallback) => string.IsNullOrWhiteSpace(s) ? fallback : s;
    private static string FormatTime(double unix) =>
        unix <= 0 ? "–" : DateTimeOffset.FromUnixTimeMilliseconds((long)(unix * 1000)).ToLocalTime().ToString("HH:mm:ss", Fmt.Inv);

    private void SetChip(System.Windows.Shapes.Ellipse dot, Border chip, bool on, string name, bool required)
    {
        dot.Fill = on ? OkB : required ? CritB : DimB;
        chip.BorderBrush = on ? Pal.B(Pal.C("#4A4A4A")) : Pal.B(Pal.C("#262626"));
        chip.ToolTip = name + (on ? " — online" : " — offline");
    }

    private void ShowBanner(string text, bool crit)
    {
        BannerText.Text = text;
        BannerIcon.Text = crit ? "CRIT" : "WARN";
        BannerDot.Visibility = crit ? Visibility.Visible : Visibility.Collapsed;
        Banner.Visibility = Visibility.Visible;
    }

    // =====================================================================
    // Segmented controls
    // =====================================================================
    private static (int[] values, string[] labels) Windows_() => (WindowSecs, WindowLabels);

    private void BuildSeg(StackPanel host, (int[] values, string[] labels) opts, int selected, Action<int> onSelect)
    {
        string group = "seg_" + host.Name;
        for (int i = 0; i < opts.values.Length; i++)
        {
            int v = opts.values[i];
            var rb = new RadioButton { Content = opts.labels[i], Tag = v, GroupName = group, Style = (Style)FindResource("Seg"), IsChecked = v == selected,
                ToolTip = host == SegFps ? (v == 0 ? "Monitor refresh rate" : v + " frames per second") : "Show the last " + opts.labels[i].ToLowerInvariant() };
            rb.Checked += (_, _) => { if (_init) onSelect(v); };
            host.Children.Add(rb);
        }
    }
    private static void SelectSeg(StackPanel host, int v)
    {
        foreach (var rb in host.Children.OfType<RadioButton>()) rb.IsChecked = (int)rb.Tag == v;
    }

    // =====================================================================
    // Navigation / layout
    // =====================================================================
    private void Nav_Checked(object sender, RoutedEventArgs e)
    {
        if (PageDash is null) return; // during InitializeComponent
        PageDash.Visibility = NavDash.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageModels.Visibility = NavModels.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageHistory.Visibility = NavHistory.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageProcs.Visibility = NavProcs.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageSystem.Visibility = NavSystem.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageAdvisor.Visibility = NavAdvisor.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        if (NavAdvisor.IsChecked == true) AskBox.Focus();
        PageNeural.Visibility = NavNeural.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        PageSettings.Visibility = NavSettings.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
    }

    private void ApplyResponsive()
    {
        bool compact = ActualWidth < 1300;
        RightCol.Width = new GridLength(compact ? 290 : 320);
        TpsBig.FontSize = compact ? 38 : 46;
        GpuPcie.FontSize = compact ? 9 : 11;
        HeroFoot.Visibility = compact ? Visibility.Collapsed : Visibility.Visible; // the NEURAL page shows it in full
        SysTag.Visibility = compact ? Visibility.Collapsed : Visibility.Visible;
        ModelChipText.MaxWidth = compact ? 200 : 300;
        NavFooter.Visibility = ActualWidth < 1150 ? Visibility.Collapsed : Visibility.Visible;
        foreach (var rows in new[] { VramRows, RamRows, GpuRows }) // no room for the labels: the marks, units and tooltips stay
        {
            ((Grid)rows.Parent).ColumnDefinitions[0].Width = new GridLength(compact ? 82 : 104);
            rows.Margin = new Thickness(compact ? 3 : 12, 0, 0, 0);
            foreach (var row in rows.Children.OfType<DockPanel>()) row.Children[^1].Visibility = compact ? Visibility.Collapsed : Visibility.Visible;
        }
    }

    protected override void OnStateChanged(EventArgs e)
    {
        base.OnStateChanged(e);
        bool max = WindowState == WindowState.Maximized;
        // WM_GETMINMAXINFO pins the maximized rect to the work area; pad any residual frame overhang back in.
        Root.Margin = max ? MaximizedInset() : new Thickness(0);
        MaxBtn.Content = max ? "" : "";
        MaxBtn.ToolTip = max ? "Restore" : "Maximize";
    }

    private Thickness MaximizedInset()
    {
        // Compare the actual window rect with the monitor work area (both in device pixels).
        var hwnd = new WindowInteropHelper(this).Handle;
        if (!GetWindowRect(hwnd, out var wr)) return new Thickness(0);
        var mi = new MONITORINFO { cbSize = Marshal.SizeOf<MONITORINFO>() };
        if (!GetMonitorInfo(MonitorFromWindow(hwnd, 2), ref mi)) return new Thickness(0);
        var dpi = VisualTreeHelper.GetDpi(this);
        return new Thickness(Math.Max(0, mi.rcWork.L - wr.L) / dpi.DpiScaleX, Math.Max(0, mi.rcWork.T - wr.T) / dpi.DpiScaleY,
                             Math.Max(0, wr.R - mi.rcWork.R) / dpi.DpiScaleX, Math.Max(0, wr.B - mi.rcWork.B) / dpi.DpiScaleY);
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == 0x0024) // WM_GETMINMAXINFO: a borderless window would otherwise maximize over the taskbar
        {
            var mi = new MONITORINFO { cbSize = Marshal.SizeOf<MONITORINFO>() };
            if (GetMonitorInfo(MonitorFromWindow(hwnd, 2), ref mi))
            {
                var mmi = Marshal.PtrToStructure<MINMAXINFO>(lParam);
                mmi.ptMaxPosition.X = mi.rcWork.L - mi.rcMonitor.L;
                mmi.ptMaxPosition.Y = mi.rcWork.T - mi.rcMonitor.T;
                mmi.ptMaxSize.X = mi.rcWork.R - mi.rcWork.L;
                mmi.ptMaxSize.Y = mi.rcWork.B - mi.rcWork.T;
                Marshal.StructureToPtr(mmi, lParam, false);
            }
        }
        return IntPtr.Zero;
    }

    [StructLayout(LayoutKind.Sequential)] private struct RECT { public int L, T, R, B; }
    [StructLayout(LayoutKind.Sequential)] private struct POINT { public int X, Y; }
    [StructLayout(LayoutKind.Sequential)] private struct MINMAXINFO { public POINT ptReserved, ptMaxSize, ptMaxPosition, ptMinTrackSize, ptMaxTrackSize; }
    [StructLayout(LayoutKind.Sequential)] private struct MONITORINFO { public int cbSize; public RECT rcMonitor, rcWork; public int dwFlags; }
    [DllImport("user32.dll")] private static extern IntPtr MonitorFromWindow(IntPtr hwnd, int flags);
    [DllImport("user32.dll")] private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MONITORINFO info);
    [DllImport("user32.dll")] private static extern bool GetWindowRect(IntPtr hwnd, out RECT rect);

    private void ApplyDwm()
    {
        var hwnd = new WindowInteropHelper(this).Handle;
        int square = 1, dark = 1, border = 0x003A3A3A; // COLORREF 0x00BBGGRR → #3A3A3A
        DwmSetWindowAttribute(hwnd, 33, ref square, 4); // DWMWA_WINDOW_CORNER_PREFERENCE = do not round (HUD: sharp corners)
        DwmSetWindowAttribute(hwnd, 20, ref dark, 4);   // DWMWA_USE_IMMERSIVE_DARK_MODE
        DwmSetWindowAttribute(hwnd, 34, ref border, 4); // DWMWA_BORDER_COLOR
    }

    [DllImport("dwmapi.dll")] private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

    // =====================================================================
    // Title bar actions
    // =====================================================================
    private void Min_Click(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    private void Max_Click(object sender, RoutedEventArgs e) => WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    private void Close_Click(object sender, RoutedEventArgs e) => Close();
    private void WidgetBtn_Click(object sender, RoutedEventArgs e) => App.ToggleWidget();
    private void PinBtn_Click(object sender, RoutedEventArgs e) => SetTopmost(PinBtn.IsChecked == true);

    private void SetTopmost(bool on)
    {
        Topmost = on;
        PinBtn.IsChecked = on;
        OptTop.IsChecked = on;
        App.Settings.AlwaysOnTop = on;
        App.Settings.Save();
    }

    // =====================================================================
    // Settings
    // =====================================================================
    private void Opt_Click(object sender, RoutedEventArgs e)
    {
        var st = App.Settings;
        if (sender == OptTop) { SetTopmost(OptTop.IsChecked == true); return; }
        st.Smooth = Live.Smooth = OptSmooth.IsChecked == true;
        st.ShowFill = Live.ShowFill = OptFill.IsChecked == true;
        st.WidgetAtStartup = OptWidget.IsChecked == true;
        st.Save();
    }

    private void Opacity_Changed(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!_init) return;
        App.Settings.WidgetOpacity = Math.Round(OptOpacity.Value, 2);
        OptOpacityText.Text = Fmt.Num(OptOpacity.Value * 100, 0) + "%";
        foreach (var w in Application.Current.Windows.OfType<WidgetWindow>()) w.Opacity = App.Settings.WidgetOpacity;
        App.Settings.Save();
    }

    // =====================================================================
    // Backend actions
    // =====================================================================
    private void MonitorGpu_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name }) return;
        App.Settings.Gpu = name;
        App.Settings.Save();
        Toast($"{name} will be on the dashboard the next time the app starts.", true);
    }

    /// <summary>The backend reads this file again every few seconds.</summary>
    private void EditCustom_Click(object sender, RoutedEventArgs e)
    {
        string file = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "NeuralTelemetry", "custom.txt");
        try
        {
            if (!System.IO.File.Exists(file))
            {
                System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(file)!);
                System.IO.File.WriteAllText(file, """
                    # Your own servers and model folders, one per line. Save the file: changes apply in a few seconds.
                    # Servers on this PC are found automatically. Add the ones on other PCs, or those that need an API key.
                    # Examples (remove the # to use a line):
                    # http://192.168.1.20:8000
                    # http://127.0.0.1:8000  key=YOUR-API-KEY
                    # D:\Models

                    """);
            }
            Process.Start(new ProcessStartInfo("notepad.exe", $"\"{file}\"") { UseShellExecute = true });
        }
        catch (Exception ex) { Toast("Cannot open " + file + ": " + ex.Message, false); }
    }

    private async void Ask_Click(object sender, RoutedEventArgs e)
    {
        string q = AskBox.Text.Trim();
        if (q.Length == 0) return;
        AskBtn.IsEnabled = false;
        AskBox.Clear();
        AddAsk("YOU", q);
        var reply = AddAsk("···", "THINKING…");
        var (ok, msg) = await _hub.PostActionAsync("/api/monitor/ask", new { question = q, live = LiveSummary(), history = _chat.TakeLast(8).Select(m => new { m.role, m.content }) });
        string text = msg, who = "AI";
        if (ok)
            try { using var doc = System.Text.Json.JsonDocument.Parse(msg); text = doc.RootElement.GetProperty("answer").GetString() ?? ""; who = "ASSISTANT // " + Short(Json.ShownName(doc.RootElement.GetProperty("model").GetString())); }
            catch (Exception ex) when (ex is System.Text.Json.JsonException or KeyNotFoundException) { }
        if (ok) { _chat.Add(("user", q)); _chat.Add(("assistant", text)); }
        reply.Tag.Text = ok ? who : "ERR";
        reply.Body.Text = text;
        AskBtn.IsEnabled = true;
        AskScroll.ScrollToEnd();
    }

    private (TextBlock Tag, TextBox Body) AddAsk(string tag, string text)
    {
        var t = new TextBlock { Text = tag, FontSize = 10, FontWeight = FontWeights.Bold, Foreground = Pal.MutedB, Margin = new Thickness(0, 14, 0, 3) };
        // a read-only text box, so answers can be selected and copied
        var b = new TextBox { Text = text, IsReadOnly = true, TextWrapping = TextWrapping.Wrap, BorderThickness = new Thickness(0), Background = Brushes.Transparent,
            Foreground = tag == "YOU" ? Pal.WhiteB : Pal.TextB, FontFamily = FontFamily, FontSize = 12.5, Padding = new Thickness(0) };
        AskLog.Children.Add(t); AskLog.Children.Add(b);
        AskScroll.ScrollToEnd();
        return (t, b);
    }

    /// <summary>Sensor readings only this process has, for the advisor.</summary>
    private string LiveSummary()
    {
        var hw = _hub.LatestHw;
        var parts = _hub.Gpus.Select(g => $"{g.Name}: {Fmt.Gb(g.VramTotalGb - g.VramUsedGb)} GB VRAM free, {Fmt.Gb(g.VramUsedGb)} used of {Fmt.Gb(g.VramTotalGb)}, load {Fmt.Num(g.Utilization, 0)}%, {Fmt.Num(g.TempC, 0)} °C, {Fmt.Num(g.PowerW, 0)} W").ToList();
        if (hw != null) parts.Add($"CPU load {Fmt.Num(hw.CpuPct, 0)}%, {Fmt.Gb(hw.RamTotalGb - hw.RamUsedGb)} GB RAM free, {Fmt.Gb(hw.RamUsedGb)} used of {Fmt.Gb(hw.RamTotalGb)}");
        double cap = hw?.VramTotalGb > 0 ? hw.VramTotalGb * 1024 : 0;
        parts.Add("Programs using VRAM: " + string.Join(", ", _hub.GpuProcs.Where(p => p.VramMb <= cap).Take(6).Select(p => $"{p.Name} {Fmt.Num(p.VramMb, 0)} MB")));
        return string.Join("\n", parts);
    }

    private async void Unload_Click(object sender, RoutedEventArgs e)
    {
        if (_hub.Backend.LoadedModels.FirstOrDefault() is not { } m) return;
        UnloadBtn.IsEnabled = false;
        await ModelAction(m.Name, m.Url, false);
    }

    private async void ModelAction_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: ModelRow row }) return;
        await ModelAction(row.Name, row.Url, !row.IsActive);
    }

    private async void Bench_Click(object sender, RoutedEventArgs e)
    {
        BenchBtn.IsEnabled = false;
        await RunAction("/api/monitor/benchmark", new { }, "Benchmark started on the loaded model…", BenchText);
        BenchBtn.IsEnabled = _hub.Backend.LoadedModels.Count > 0;
    }

    private async Task ModelAction(string name, string url, bool load)
    {
        if (!_modelBusy.Add(name)) return;
        _modelsKey = ""; ApplyBackend(_hub.Backend); // show LOADING… now
        try { await RunAction(load ? "/api/monitor/load" : "/api/monitor/unload", new { model = name, url }, (load ? "Loading " : "Unloading ") + name + "…", _ => (load ? "LOADED " : "UNLOADED ") + Short(name)); }
        finally { _modelBusy.Remove(name); _modelsKey = ""; ApplyBackend(_hub.Backend); }
    }

    /// <summary>Benchmark reply {model,tokens,ttft_ms,duration_s,tok_per_s,prefill_tok_per_s} → one line; falls back to the
    /// newest generation record when the hub only reports success.</summary>
    private string BenchText(string msg)
    {
        double write = 0, read = 0, ttft = 0; long tok = 0;
        if (msg.TrimStart().StartsWith('{'))
        {
            try
            {
                using var doc = System.Text.Json.JsonDocument.Parse(msg);
                var r = doc.RootElement;
                double D(string k) => r.TryGetProperty(k, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.Number ? v.GetDouble() : 0;
                write = D("tok_per_s"); read = D("prefill_tok_per_s"); ttft = D("ttft_ms"); tok = (long)D("tokens");
            }
            catch (System.Text.Json.JsonException) { }
        }
        else if (Sane(_hub.Backend.Last) && msg.Length == 0)
        {
            var l = _hub.Backend.Last!;
            write = l.TokPerS; read = l.PrefillTokPerS; ttft = l.TtftMs; tok = l.CompletionTokens;
        }
        if (write <= 0) return msg.Length > 0 ? msg : "BENCHMARK // DONE";
        return "BENCHMARK // WRITE " + Fmt.Num(write, 1) + " TOK/S // READ " + (read > 0 ? Fmt.Num(read, 1) + " TOK/S" : "–") + " // " + Fmt.Num(tok, 0) + " TOK // TTFT " + Fmt.Ms(ttft).ToUpperInvariant();
    }

    private async Task RunAction(string path, object payload, string startMsg, Func<string, string>? success = null)
    {
        Toast(startMsg, null);
        try
        {
            var (ok, msg) = await _hub.PostActionAsync(path, payload);
            msg ??= "";
            // on success msg is the raw reply body: only formatters (success) may show it
            Toast(ok ? (success != null ? success(msg) : "Done") : string.IsNullOrWhiteSpace(msg) ? "Failed" : msg, ok);
        }
        catch (Exception ex) { Toast("Error: " + ex.Message, false); }
    }

    private async void Kill_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: ProcRow row }) return;
        bool ok = await Confirm("TERMINATE PROCESS?",
            $"“{row.Name}” (PID {row.Pid}) will be force-closed and its VRAM freed. Any unsaved data will be lost.", "KILL");
        if (!ok) return;
        if (_hub is DemoHub) { Toast($"Demo mode: {row.Name} was not terminated.", null); return; }
        try
        {
            using var p = Process.GetProcessById(row.Pid);
            // Guard against PID reuse since the list was built.
            string expected = System.IO.Path.GetFileNameWithoutExtension(row.Name);
            if (!string.Equals(p.ProcessName, expected, StringComparison.OrdinalIgnoreCase))
            { Toast($"PID {row.Pid} now belongs to “{p.ProcessName}”: aborted.", false); return; }
            p.Kill();
            Toast($"{row.Name} (PID {row.Pid}) terminated.", true);
        }
        catch (Exception ex) { Toast($"Could not terminate {row.Name}: {ex.Message}", false); }
    }

    // =====================================================================
    // Confirm dialog (in-window overlay)
    // =====================================================================
    private Task<bool> Confirm(string title, string text, string okText)
    {
        _dialog?.TrySetResult(false);
        _dialog = new TaskCompletionSource<bool>();
        DialogTitle.Text = title; DialogText.Text = text; DialogOk.Content = okText;
        Dialog.Visibility = Visibility.Visible;
        DialogCancel.Focus();
        return _dialog.Task;
    }
    private void CloseDialog(bool result) { Dialog.Visibility = Visibility.Collapsed; _dialog?.TrySetResult(result); _dialog = null; }
    private void DialogCancel_Click(object sender, RoutedEventArgs e) { if (Dialog.IsVisible) CloseDialog(false); }
    private void DialogOk_Click(object sender, RoutedEventArgs e) => CloseDialog(true);

    // =====================================================================
    // Toasts (also echoed to agent.log)
    // =====================================================================
    public void Toast(string text, bool? ok)
    {
        Log(ok == null ? "ACT" : ok.Value ? "OK" : "ERR", text, ok == false);
        var grid = new Grid();
        grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        grid.ColumnDefinitions.Add(new ColumnDefinition());
        var tag = new Border
        {
            Background = ok == null ? Pal.BlackB : Pal.WhiteB, BorderBrush = Pal.WhiteB, BorderThickness = new Thickness(1),
            Padding = new Thickness(5, 0, 5, 0), Margin = new Thickness(0, 0, 10, 0), VerticalAlignment = VerticalAlignment.Top,
            Child = new TextBlock { Text = ok == null ? "···" : ok.Value ? "OK" : "ERR", FontWeight = FontWeights.Bold, FontSize = 10.5, Foreground = ok == null ? Pal.WhiteB : Pal.BlackB },
        };
        var tb = new TextBlock { Text = text, TextWrapping = TextWrapping.Wrap, Foreground = Pal.TextB, FontSize = 11.5, VerticalAlignment = VerticalAlignment.Center };
        Grid.SetColumn(tb, 1);
        grid.Children.Add(tag);
        grid.Children.Add(tb);
        if (ok == false)
        {
            var dot = new System.Windows.Shapes.Ellipse { Width = 5, Height = 5, Fill = CritB, HorizontalAlignment = HorizontalAlignment.Right, VerticalAlignment = VerticalAlignment.Top, Margin = new Thickness(0, -5, -8, 0) };
            Grid.SetColumn(dot, 1);
            grid.Children.Add(dot);
        }
        var card = new Border
        {
            Background = Pal.BlackB, BorderBrush = Pal.CardBorderB, BorderThickness = new Thickness(1),
            Padding = new Thickness(10, 8, 14, 8), Margin = new Thickness(0, 8, 0, 0),
            Child = grid, Opacity = 0, RenderTransform = new TranslateTransform(0, 12),
        };
        while (Toasts.Children.Count >= 4) Toasts.Children.RemoveAt(0);
        Toasts.Children.Add(card);
        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };
        card.BeginAnimation(OpacityProperty, new DoubleAnimation(1, TimeSpan.FromMilliseconds(160)));
        card.RenderTransform.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(0, TimeSpan.FromMilliseconds(220)) { EasingFunction = ease });
        var timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(ok == false ? 7 : 4.5) };
        timer.Tick += (_, _) =>
        {
            timer.Stop();
            var fade = new DoubleAnimation(0, TimeSpan.FromMilliseconds(200));
            fade.Completed += (_, _) => Toasts.Children.Remove(card);
            card.BeginAnimation(OpacityProperty, fade);
        };
        timer.Start();
    }
}
