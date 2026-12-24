using System.Diagnostics;
using System.Numerics;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>
/// Shows one <see cref="Scene"/> at a time. Same threading as <see cref="SignalField"/>: the scene is simulated and drawn on a private
/// worker thread, the UI thread only copies the finished picture and draws the labels as crisp vectors above it.
/// Drag to turn, wheel to zoom, double-click to reset.
/// </summary>
public sealed class NeuralStage : FrameworkElement, ILive
{
    private sealed class Worker { public readonly AutoResetEvent Go = new(false); public volatile bool Quit; }

    public double Fps { get; set; } = 30;
    /// <summary>Smoothed render cost per frame on the worker thread (ms).</summary>
    public double CostMs { get; private set; }
    public int BufferWidth => _surface?.W ?? 0;
    public int BufferHeight => _surface?.H ?? 0;

    private Worker? _worker;
    private volatile bool _busy, _ready;
    private double _costRaw;

    // handed to the worker while it is idle, owned by it while it runs
    private Surface? _surface;
    private Scene? _scene, _failed;
    private bool _resized;
    private float _age;
    private Frame _in;

    private WriteableBitmap? _wb;
    private readonly DrawingVisual _img = new(), _hud = new();
    private readonly VisualCollection _kids;
    private double _since = 1, _dataSince = 9, _dpiX = 1, _dpiY = 1, _dip = 1, _lastLiveAt = -10, _t;
    private Size _drawn;
    private StageData _data = StageData.Empty;
    private Frame _smooth;
    private TokTick? _lastTick;
    private string _lastReq = "";
    private int _lastTok, _pendingTok;
    private readonly List<double> _ts = new(), _vs = new();

    private float _yaw, _pitch, _zoom = 1, _yawTo, _pitchTo, _zoomTo = 1;
    private Point _grab;

    private static readonly TextCache TagText = new(Pal.MonoBold, 10, Pal.BlackB), CardText = new(Pal.MonoBold, 10.5, Pal.WhiteB),
        SubText = new(Pal.Mono, 9.5, Pal.B(Pal.C("#B4B4B4"))), DimText = new(Pal.Mono, 9.5, Pal.B(Pal.C("#9A9A9A")));
    private static readonly Brush CardBg = Pal.B(Color.FromArgb(0xD8, 0, 0, 0));
    private readonly Dictionary<uint, (Brush Fill, Pen Edge)> _brushes = new();

    public NeuralStage()
    {
        _kids = new VisualCollection(this) { _img, _hud };
        ClipToBounds = true;
        Cursor = Cursors.SizeAll;
        RenderOptions.SetBitmapScalingMode(_img, BitmapScalingMode.Linear);
        Loaded += (_, _) => { var d = VisualTreeHelper.GetDpi(this); _dpiX = d.DpiScaleX; _dpiY = d.DpiScaleY; _dip = d.PixelsPerDip; };
        Unloaded += (_, _) => { if (_worker is { } w) { _worker = null; w.Quit = true; w.Go.Set(); } };
    }

    protected override int VisualChildrenCount => _kids.Count;
    protected override Visual GetVisualChild(int index) => _kids[index];
    protected override void OnDpiChanged(DpiScale o, DpiScale n) { _dpiX = n.DpiScaleX; _dpiY = n.DpiScaleY; _dip = n.PixelsPerDip; base.OnDpiChanged(o, n); }
    protected override void OnRender(DrawingContext dc) => dc.DrawRectangle(Pal.BlackB, null, new Rect(0, 0, ActualWidth, ActualHeight));

    /// <summary>Scene to show. It must be a new instance: scenes belong to one stage.</summary>
    public Scene? Scene { get => _next ?? _scene; set => _next = value; }
    private Scene? _next;

    // ---------- UI thread ----------
    public void Tick(double now, double dt)
    {
        var hub = Live.Hub;
        if (hub == null) return;
        CountTokens(hub.LiveGen);
        _since += dt; _dataSince += dt;
        if (_since < 1 / Fps - 0.004 || ActualWidth < 16 || ActualHeight < 16 || _busy) return;
        double fdt = Math.Min(_since, 0.2);
        _since = 0;
        if (_ready) { _ready = false; Present(); CostMs = CostMs * 0.9 + _costRaw * 0.1; }

        if (_next != null) { _scene = _next; _next = null; _resized = true; _age = 0; }
        if (_scene == null) return;
        double k = Math.Min(1, Math.Sqrt(1_300_000 / Math.Max(1, ActualWidth * _dpiX * ActualHeight * _dpiY))); // large windows: draw smaller, scale up
        int w = Math.Max(32, (int)(ActualWidth * _dpiX * k)), h = Math.Max(32, (int)(ActualHeight * _dpiY * k));
        if (_surface == null || _surface.W != w || _surface.H != h)
        {
            Glyphs.Load();
            _surface = new Surface(w, h);
            _wb = new WriteableBitmap(w, h, 96, 96, PixelFormats.Bgr32, null);
            _resized = true;
            _drawn = default;
        }
        if (_dataSince >= 1) { _dataSince = 0; _data = Snapshot(hub); }
        FillFrame(hub, now, (float)fdt);

        if (_worker == null)
        {
            var wk = _worker = new Worker();
            new Thread(() => Run(wk)) { IsBackground = true, Name = "NeuralStage", Priority = ThreadPriority.BelowNormal }.Start();
        }
        _busy = true;
        _worker.Go.Set();
    }

    private void CountTokens(TokTick? g)
    {
        if (g == null || ReferenceEquals(g, _lastTick)) return;
        _lastTick = g;
        if (g.Req != _lastReq) { _lastReq = g.Req; _lastTok = 0; }
        int d = g.Tokens - _lastTok;
        _lastTok = g.Tokens;
        if (d > 0) _pendingTok = Math.Min(_pendingTok + d, 160); // joining mid-request must not replay hundreds
    }

    private static double Ok(double? v) => v is double d && double.IsFinite(d) ? d : 0;

    private void FillFrame(ITelemetryHub hub, double now, float dt)
    {
        var hw = hub.LatestHw;
        var g = hub.LiveGen;
        ref var f = ref _smooth;
        float e = 1 - MathF.Exp(-dt * 4);
        void Ease(ref float x, double to) => x += ((float)Math.Clamp(to, 0, 1) - x) * e;
        f.VramGb = Ok(hw?.VramUsedGb); f.VramTotalGb = Ok(hw?.VramTotalGb); f.RamGb = Ok(hw?.RamUsedGb); f.RamTotalGb = Ok(hw?.RamTotalGb);
        f.TempC = Ok(hw?.TempC); f.PowerW = Ok(hw?.PowerW); f.RxMBs = Ok(hw?.PcieRxMBs); f.TxMBs = Ok(hw?.PcieTxMBs);
        f.HasGpu = hw != null && double.IsFinite(hw.GpuUtil); f.HasTemp = f.TempC > 0; f.HasPower = f.PowerW > 0; f.HasPcie = hw != null && double.IsFinite(hw.PcieRxMBs);
        Ease(ref f.Gpu, Ok(hw?.GpuUtil) / 100); Ease(ref f.MemCtrl, Ok(hw?.MemCtrlUtil) / 100); Ease(ref f.Cpu, Ok(hw?.CpuPct) / 100);
        Ease(ref f.Vram, f.VramTotalGb > 0 ? f.VramGb / f.VramTotalGb : 0); Ease(ref f.Ram, f.RamTotalGb > 0 ? f.RamGb / f.RamTotalGb : 0);
        Ease(ref f.Power, Ok(hw?.PowerLimitW) is > 0 and var lim ? f.PowerW / lim : 0); Ease(ref f.Pcie, Math.Log2(1 + (f.RxMBs + f.TxMBs) / 16) / 9);
        f.Tps = hub.CurrentTps; f.AvgTps = g?.AvgTps ?? 0;
        f.Phase = SignalField.PhaseOf(hub, now, ref _lastLiveAt);
        f.Tokens = Math.Min(_pendingTok, 24); _pendingTok -= f.Tokens;
        f.TotalTokens = g?.Tokens ?? 0; f.PromptTokens = g?.PromptTokens ?? 0;
        float ce = 1 - MathF.Exp(-dt * 9);
        _yaw += (_yawTo - _yaw) * ce; _pitch += (_pitchTo - _pitch) * ce; _zoom += (_zoomTo - _zoom) * ce;
        f.Yaw = _yaw; f.Pitch = _pitch; f.Zoom = _zoom;
        _t += dt; _age += dt;
        f.T = _t; f.Dt = dt; f.Age = _age; f.Data = _data;
        _in = f;
    }

    private StageData Snapshot(ITelemetryHub hub)
    {
        var b = hub.Backend;
        var m = b.LoadedModels.FirstOrDefault();
        double totalMb = Ok(hub.LatestHw?.VramTotalGb) * 1024;
        return new StageData(m?.Name ?? "", m?.Params ?? "", m?.Quant ?? "", m?.Provider ?? "", m?.VramGb ?? 0, m?.RamGb ?? 0, m?.SplitKnown ?? false,
            b.InstalledModels.Select(x => new ModelItem(x.Name, x.SizeGb, x.Active, x.Provider)).ToArray(),
            b.Providers.Select(p => p.Name).ToArray(),
            hub.GpuProcs.Where(p => totalMb <= 0 || p.VramMb <= totalMb).OrderByDescending(p => p.VramMb).Select(p => new ProcItem(p.Name, p.VramMb / 1024)).ToArray(),
            hub.Gpus.ToArray(), b.Recent.Where(r => r.TokPerS < 5000).ToArray(),
            History(hub, Series.Tps), History(hub, Series.GpuUtil), hub.CpuName, hub.GpuName) { Machines = b.Machines };
    }

    private float[] History(ITelemetryHub hub, string key)
    {
        const int N = 120;
        double t0 = hub.Now - 60;
        hub.Get(key).CopySince(t0, _ts, _vs);
        var o = new float[N];
        for (int i = 0; i < _ts.Count; i++) o[Math.Clamp((int)((_ts[i] - t0) * 2), 0, N - 1)] = (float)Ok(_vs[i]);
        return o;
    }

    private unsafe void Present()
    {
        if (_wb is not { } wb || _surface is not { } s || wb.PixelWidth != s.W || wb.PixelHeight != s.H) return;
        wb.Lock();
        fixed (uint* src = s.Px)
            for (int y = 0; y < s.H; y++) Buffer.MemoryCopy(src + y * s.W, (byte*)wb.BackBuffer + y * wb.BackBufferStride, s.W * 4, s.W * 4);
        wb.AddDirtyRect(new Int32Rect(0, 0, s.W, s.H));
        wb.Unlock();
        if (_drawn != RenderSize)
        {
            _drawn = RenderSize;
            using var d = _img.RenderOpen();
            d.DrawImage(wb, new Rect(RenderSize));
        }
        using var dc = _hud.RenderOpen();
        double sx = ActualWidth / s.W, sy = ActualHeight / s.H;
        foreach (var l in s.Labels) if (float.IsFinite(l.X + l.Y)) DrawLabel(dc, l, l.X * sx, l.Y * sy);
    }

    private void DrawLabel(DrawingContext dc, in SceneLabel l, double x, double y)
    {
        double W = ActualWidth, H = ActualHeight;
        if (x < -40 || y < -20 || x > W + 40 || y > H + 20) return;
        uint rgb = Key(l.Color);
        if (!_brushes.TryGetValue(rgb, out var b))
        {
            if (_brushes.Count > 256) _brushes.Clear();
            var c = Color.FromRgb((byte)(rgb >> 16), (byte)(rgb >> 8), (byte)rgb);
            _brushes[rgb] = b = (Pal.B(c), Pal.P(c, 1));
        }
        var ft = (l.Kind == LabelKind.Tag ? TagText : l.Kind == LabelKind.Card ? CardText : DimText).Get(l.Text, _dip);
        var sub = l.Sub.Length > 0 ? SubText.Get(l.Sub, _dip) : null;
        double w = Math.Max(ft.Width, sub?.Width ?? 0) + 10, h = ft.Height + (sub?.Height ?? 0) + (l.Kind == LabelKind.Card ? 6 : 2);
        x = Math.Round(Math.Clamp(x, 2, Math.Max(2, W - w - 2))); y = Math.Round(Math.Clamp(y, 2, Math.Max(2, H - h - 2)));
        if (l.Kind == LabelKind.Tag) dc.DrawRectangle(b.Fill, null, new Rect(x, y, w, h));
        else if (l.Kind == LabelKind.Card) { dc.DrawRectangle(CardBg, b.Edge, new Rect(x + 0.5, y + 0.5, w, h)); dc.DrawRectangle(b.Fill, null, new Rect(x, y, 2, h)); }
        double ty = y + (l.Kind == LabelKind.Card ? 3 : 1);
        dc.DrawText(ft, new Point(x + 5, ty));
        if (sub != null) dc.DrawText(sub, new Point(x + 5, ty + ft.Height));
    }

    /// <summary>Linear colour to a quantised sRGB key (labels reuse brushes).</summary>
    private static uint Key(Vector4 c)
    {
        float m = MathF.Max(MathF.Max(c.X, c.Y), MathF.Max(c.Z, 1));
        static uint S(float v) => (uint)(Math.Clamp(MathF.Pow(MathF.Max(v, 0), 1 / 2.2f), 0, 1) * 31) * 255 / 31;
        return S(c.X / m) << 16 | S(c.Y / m) << 8 | S(c.Z / m);
    }

    // ---------- pointer ----------
    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e)
    {
        if (e.ClickCount == 2) { _yawTo = _pitchTo = 0; _zoomTo = 1; return; }
        _grab = e.GetPosition(this);
        CaptureMouse();
    }
    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (!IsMouseCaptured) return;
        var p = e.GetPosition(this);
        _yawTo += (float)(p.X - _grab.X) * 0.008f;
        _pitchTo = Math.Clamp(_pitchTo + (float)(p.Y - _grab.Y) * 0.006f, -1.2f, 1.2f);
        _grab = p;
    }
    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e) => ReleaseMouseCapture();
    protected override void OnMouseWheel(MouseWheelEventArgs e) { _zoomTo = Math.Clamp(_zoomTo * MathF.Pow(1.0012f, e.Delta), 0.5f, 4); e.Handled = true; }

    // ---------- worker thread ----------
    private void Run(Worker w)
    {
        while (true)
        {
            w.Go.WaitOne();
            if (w.Quit) { _busy = false; return; }
            long t0 = Stopwatch.GetTimestamp();
            var (s, scene) = (_surface!, _scene!);
            if (scene != _failed)
                try
                {
                    if (_resized) { _resized = false; scene.Resize(s); }
                    s.Begin();
                    scene.Draw(s, _in);
                    s.Finish(Math.Min(1, _in.Age * 2));
                }
                catch (Exception ex) { _failed = scene; AppSettings.LogError(ex); } // log once: a broken scene stays still
            _costRaw = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            _ready = true;
            _busy = false;
        }
    }
}
