using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using NeuralTelemetry.Controls;
using NeuralTelemetry.Core;

namespace NeuralTelemetry;

public partial class WidgetWindow : Window
{
    private readonly ITelemetryHub _hub = App.Hub;
    private readonly List<ILive> _live = new();
    private readonly NumText _tps, _vram, _ram, _gpu, _temp, _power, _read, _last;
    private TimeSpan _lastRender;
    private double _vramTotal = -1, _ramTotal = -1, _modelVram, _lastLiveAt = -10;
    private GenPhase? _phase;
    private bool? _online;
    private bool _blinkOn, _compact;
    private long _genKey = -1;
    private static readonly Brush IdleB = Pal.B(Pal.C("#9A9A9A"));

    public WidgetWindow()
    {
        InitializeComponent();
        _tps = new NumText(s => TpsText.Text = s, 1, "") { Omega = 14, MaxHz = 30 };
        _vram = new NumText(VramRun, 1); _ram = new NumText(RamRun, 1);
        _gpu = new NumText(GpuUtilRun, 0); _temp = new NumText(TempRun, 0); _power = new NumText(PowerRun, 0);
        _read = new NumText(ReadRun, 0); _last = new NumText(LastRun, 1);
        VramBar.SetBrushes(Pal.WhiteB, Pal.HatchB);
        RamBar.SetBrushes(Pal.WhiteB, Pal.HatchB);
        GpuBar.SetBrushes(Pal.WhiteB);
        GpuBar.Total = 100;
        Opacity = Math.Clamp(App.Settings.WidgetOpacity, 0.3, 1);

        var st = App.Settings;
        var wa = SystemParameters.WorkArea;
        const double estH = 230; // SizeToContent: real height is only known after layout
        double l = st.WidgetLeft ?? wa.Right - Width - 24, t = st.WidgetTop ?? wa.Bottom - estH - 24;
        // keep it reachable if the monitor layout changed
        if (l < SystemParameters.VirtualScreenLeft || l > SystemParameters.VirtualScreenLeft + SystemParameters.VirtualScreenWidth - 60) l = wa.Right - Width - 24;
        if (t < SystemParameters.VirtualScreenTop || t > SystemParameters.VirtualScreenTop + SystemParameters.VirtualScreenHeight - 40) t = wa.Bottom - estH - 24;
        Left = l; Top = t;

        _hub.BackendStateChanged += OnBackend;
        Loaded += (_, _) =>
        {
            _live.AddRange(Live.Descendants<ILive>(this));
            Apply(_hub.Backend);
            CompositionTarget.Rendering += OnRendering;
        };
        Closed += (_, _) =>
        {
            CompositionTarget.Rendering -= OnRendering;
            _hub.BackendStateChanged -= OnBackend;
            SavePos();
        };
    }

    private void OnBackend(BackendState s) => Dispatcher.BeginInvoke(() => Apply(s));

    private void Apply(BackendState s)
    {
        var m = s.LoadedModels.FirstOrDefault();
        _modelVram = s.LoadedModels.Sum(x => x.VramGb);
        ModelText.Text = !_hub.BackendConnected ? "BACKEND OFFLINE" : !s.LlmOnline ? "NO LLM SERVER" : m?.Name ?? "NO MODEL";
        ModelText.ToolTip = m?.Name;
        _online = null; // re-evaluate the state pill
    }

    private void OnRendering(object? sender, EventArgs e)
    {
        var rt = ((RenderingEventArgs)e).RenderingTime;
        if (!Live.Commit(rt, ref _lastRender, out double dt)) return;
        if (WindowState == WindowState.Minimized || !IsVisible) return;
        double now = _hub.Now;

        var hw = _hub.LatestHw;
        if (hw != null)
        {
            _vram.Target = hw.VramUsedGb; _ram.Target = hw.RamUsedGb; _gpu.Target = hw.GpuUtil; _temp.Target = hw.TempC; _power.Target = hw.PowerW;
            if (Math.Abs(hw.VramTotalGb - _vramTotal) > 0.01) { _vramTotal = hw.VramTotalGb; VramTotalRun.Text = "/" + Fmt.Num(_vramTotal, 1) + " G"; }
            if (Math.Abs(hw.RamTotalGb - _ramTotal) > 0.01) { _ramTotal = hw.RamTotalGb; RamTotalRun.Text = "/" + Fmt.Num(_ramTotal, 1) + " G"; }
            double mv = Math.Min(_modelVram, hw.VramUsedGb);
            VramBar.Total = hw.VramTotalGb; VramBar.Set(0, mv); VramBar.Set(1, hw.VramUsedGb - mv);
            double oll = Math.Min(hw.LlmRamGb, hw.RamUsedGb);
            RamBar.Total = hw.RamTotalGb; RamBar.Set(0, oll); RamBar.Set(1, hw.RamUsedGb - oll);
            GpuBar.Set(0, hw.GpuUtil);
        }
        var b = _hub.Backend;
        var last = b.Last is { TokPerS: < 5000 } l ? l : null; // legacy rows with absurd speeds are hidden everywhere
        bool gen = _hub.LiveGen != null;
        _tps.Target = gen ? _hub.CurrentTps : last?.TokPerS ?? 0;
        _read.Target = last?.PrefillTokPerS ?? 0; _read.Blank = last == null || last.PrefillTokPerS <= 0;
        _last.Target = last?.TokPerS ?? 0; _last.Blank = last == null;
        _tps.Tick(dt); _vram.Tick(dt); _ram.Tick(dt); _gpu.Tick(dt); _temp.Tick(dt); _power.Tick(dt); _read.Tick(dt); _last.Tick(dt);
        foreach (var x in _live) if (((UIElement)x).IsVisible) x.Tick(now, dt);

        var ph = SignalField.PhaseOf(_hub, now, ref _lastLiveAt);
        bool online = _hub.BackendConnected && b.LlmOnline;
        if (ph != _phase || online != _online)
        {
            if (ph != _phase) _tps.Snap();
            _phase = ph; _online = online;
            bool active = ph != GenPhase.Idle;
            StateText.Text = ph switch { GenPhase.Prefill => "PREFILL", GenPhase.Write => "GENERATING", _ => online ? "IDLE" : "OFFLINE" };
            StateText.Foreground = active ? Pal.WhiteB : online ? Pal.MutedB : Pal.DimB;
            Dot.Fill = active ? Pal.WhiteB : online ? IdleB : Pal.CritB;
            TpsLabel.Text = gen ? "WRITE // LIVE" : "WRITE // LAST";
            TpsText.Foreground = active ? Pal.WhiteB : IdleB;
            TpsText.Glow = active ? 1 : 0.2;
            ReadLabelRun.Text = ph == GenPhase.Prefill ? "READ ··· " : "READ ";
            Frame.Active = active;
        }
        // blink: 2 Hz while generating, 4 Hz while reading the prompt
        bool blink = ph != GenPhase.Idle && ((int)(now * (ph == GenPhase.Prefill ? 8 : 4)) & 1) == 0;
        if (blink != _blinkOn) { _blinkOn = blink; if (ph != GenPhase.Idle) Dot.Fill = blink ? Pal.WhiteB : Pal.DimB; }

        var g = _hub.LiveGen;
        long key = g != null ? g.Tokens * 4 + (ph == GenPhase.Prefill ? 1 : 2) : last != null ? last.Id * 4 + 3 : 0;
        if (key != _genKey)
        {
            _genKey = key;
            GenText.Text = g != null ? (g.Tokens > 0 ? Fmt.Num(g.Tokens, 0) + " TOK" : g.PromptTokens > 0 ? "PROMPT " + Fmt.Num(g.PromptTokens, 0) + " TOK" : "")
                : last != null ? Fmt.Num(last.CompletionTokens, 0) + " TOK // " + Fmt.Num(last.DurationS, 1) + " S" : "";
        }
    }

    private void Compact_Click(object sender, RoutedEventArgs e)
    {
        _compact = !_compact;
        var v = _compact ? Visibility.Collapsed : Visibility.Visible;
        FieldBox.Visibility = v; VramSpark.Visibility = v; RamSpark.Visibility = v;
        CompactBtn.Content = _compact ? "" : "";
        CompactBtn.ToolTip = _compact ? "Expanded view" : "Compact view";
        CompactItem.Header = _compact ? "EXPANDED VIEW" : "COMPACT VIEW";
        Width = _compact ? 300 : 480;
    }

    private void Frame_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ClickCount == 2) { App.ShowMain(); return; }
        try { DragMove(); } catch (InvalidOperationException) { /* mouse released early */ }
        SavePos();
    }

    private void SavePos()
    {
        App.Settings.WidgetLeft = Left; App.Settings.WidgetTop = Top;
        App.Settings.Save();
    }

    private void Open_Click(object sender, RoutedEventArgs e) => App.ShowMain();
    private void Close_Click(object sender, RoutedEventArgs e) => Close();
}
