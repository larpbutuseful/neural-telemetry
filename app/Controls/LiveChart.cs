using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls;

public sealed class ChartSeries
{
    public ChartSeries(string key, string label, Color color, string unit, int decimals = 1)
    { Key = key; Label = label; Color = color; Unit = unit; Decimals = decimals; }

    public string Key { get; }
    public string Label { get; }
    public Color Color { get; }
    public string Unit { get; }
    public int Decimals { get; }
    public bool Fill { get; init; } = true;
    public double Thickness { get; init; } = 2;
    public bool Legend { get; init; } = true;
    /// <summary>Line style: series are told apart by luminance and dash, never by hue.</summary>
    public Pal.DashKind Line { get; init; } = Pal.DashKind.Solid;
    /// <summary>Scanline (hatched) area fill; false = faint gradient only.</summary>
    public bool Scan { get; init; } = true;
    /// <summary>Optional value mapping (e.g. watts → % of power limit). Evaluated per sample: keep it cheap and allocation-free.</summary>
    public Func<double, double>? Transform { get; init; }

    internal readonly List<double> RawT = new(512), RawV = new(512), T = new(1024), V = new(1024), Slopes = new(1024);
    internal readonly List<Point> Pts = new(1024), Bez = new(3072);
    internal Pen? Pen;
    internal Brush? FillBrush, ScanBrush, DotBrush, GlowBrush;
    internal double ValueNow;
    internal string? LegendText;
    internal DrawingVisual? DotVisual;
    internal readonly TranslateTransform DotXf = new();

    internal void Build()
    {
        if (Pen != null) return;
        Pen = Pal.P(Color, Thickness, Line);
        FillBrush = Pal.VGrad(Color, Scan ? (byte)0x22 : (byte)0x16, 0x00);
        ScanBrush = Scan ? Pal.Scan(Color, 0x48) : null;
        DotBrush = Pal.B(Color);
        GlowBrush = Pal.Halo;
    }
}

public sealed class RefLine
{
    public RefLine(string label, Color color, Func<double> value) { Label = label; Value = value; Pen = Pal.P(Pal.A(color, 0x58), 1, Pal.DashKind.Dot); Brush = Pal.B(Pal.A(color, 0xD0)); }
    public string Label { get; }
    public Func<double> Value { get; }
    internal Pen Pen { get; }
    internal Brush Brush { get; }
    internal double Cur = double.NaN, CachedFor = double.NaN;
    internal string Text = "";
}

/// <summary>Time-based live chart. All data work happens in Tick (once per frame, only when visible), drawing in OnRender.</summary>
public class LiveChart : FrameworkElement, ILive
{
    public List<ChartSeries> Series { get; } = new();
    public List<RefLine> RefLines { get; } = new();
    public double WindowSeconds { get; set; } = 60;
    public double FixedMax { get; set; } = double.NaN;
    public double MinMax { get; set; } = 1;
    public bool ShowAxes { get; set; } = true;
    public bool ShowLegend { get; set; } = true;
    public bool Interactive { get; set; } = true;
    public string YUnit { get; set; } = "";
    public string EmptyText { get; set; } = "AWAITING DATA…";
    /// <summary>Optional dashed average line (NaN/≤0 hides it).</summary>
    public Func<double>? Average { get; set; }
    public string AverageLabel { get; set; } = "AVG";
    public Color AverageColor { set { _avgPen = Pal.P(Pal.A(value, 0xB0), 1, Pal.DashKind.Dash); } }

    private Pen _avgPen = Pal.P(Pal.A(Pal.White, 0xB0), 1, Pal.DashKind.Dash);
    private double _avgCached = double.NaN, _avgCur = double.NaN;
    private string _avgText = "";

    // ---- layers ----
    // OnRender (this element): grid + axis labels, redrawn only when scale/size/window change.
    // _curves: series geometry, rebuilt at data rate (~20 Hz) and slid left per frame with _slide (no re-tessellation per frame).
    // _overlay: reference lines, leading dots, legend, hover — cheap, redrawn per frame.
    private readonly VisualCollection _children;
    private readonly ContainerVisual _curveHost = new();
    private readonly DrawingVisual _grid = new(), _curves = new(), _overlay = new();
    private readonly TranslateTransform _slide = new();

    private double _now, _win = double.NaN, _max = double.NaN, _maxTarget = 1;
    private double _buildNow = double.NegativeInfinity, _buildWin, _buildMax;
    private Rect _buildPlot, _clipPlot;
    private int _buildStyle = -1;
    private double _gridMax = double.NaN, _gridWin = double.NaN;
    private Rect _gridPlot;
    private double _hoverX = double.NaN;
    private bool _hasData, _hadData;
    private double _dip = 1;
    private const double BuildInterval = 0.05;

    private static readonly TextCache AxisText = new(Pal.Mono, 9.5, Pal.DimB);
    private static readonly TextCache LegendLabel = new(Pal.Mono, 10.5, Pal.MutedB);
    private static readonly TextCache LegendValue = new(Pal.MonoBold, 11, Pal.WhiteB);
    private static readonly TextCache Small = new(Pal.Mono, 10, Pal.MutedB);
    private static readonly TextCache RefText = new(Pal.Mono, 10, Pal.B(Pal.C("#BDBDBD")));
    private static readonly TextCache TipValue = new(Pal.MonoBold, 11, Pal.WhiteB);
    private static readonly TextCache EmptyCache = new(Pal.Mono, 11, Pal.DimB);
    private static readonly Dictionary<int, string> TimeLabels = new();
    private static readonly Pen CardPen = Pal.CardPen, DotTick = Pal.P(Color.FromArgb(0xB0, 255, 255, 255), 1);

    public LiveChart()
    {
        SnapsToDevicePixels = true;
        _curves.Transform = _slide;
        // Rasterise the curves once per rebuild (20 Hz) and let the compositor slide the cached bitmap each frame.
        _curves.CacheMode = new BitmapCache { SnapsToDevicePixels = false };
        _curveHost.Children.Add(_curves);
        // Grid and labels change rarely: cache them as bitmaps so per-frame composition of the chart area stays cheap.
        _grid.CacheMode = new BitmapCache { SnapsToDevicePixels = true, EnableClearType = false };
        _overlay.CacheMode = new BitmapCache { SnapsToDevicePixels = true };
        _children = new VisualCollection(this) { _grid, _curveHost, _overlay };
        Loaded += (_, _) => _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip;
    }

    protected override int VisualChildrenCount => _children.Count;
    protected override Visual GetVisualChild(int index) => _children[index];
    protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi) { _dip = newDpi.PixelsPerDip; base.OnDpiChanged(oldDpi, newDpi); }

    private double Left => ShowAxes ? 34 : 0;
    private double RightPad => ShowAxes ? 10 : 5;
    private double Top => ShowLegend ? 26 : 5;
    private double Bottom => ShowAxes ? 19 : 2;
    private Rect PlotRect => new(Left, Top, Math.Max(1, ActualWidth - Left - RightPad), Math.Max(1, ActualHeight - Top - Bottom));

    public void Tick(double now, double dt)
    {
        var hub = Live.Hub;
        if (hub == null || ActualWidth < 20 || ActualHeight < 12) return;
        _win = double.IsNaN(_win) ? WindowSeconds : Live.Ease(_win, WindowSeconds, dt, 9);
        if (Math.Abs(_win - WindowSeconds) < 0.01) _win = WindowSeconds;
        var plot = PlotRect;
        // Rebuild once per decimation bucket (20 Hz for short windows, ~1 Hz for 10 min) and render that far behind
        // real time, so the newest edge is always covered by data while the cached curve slides in between.
        double bucket = Bucket(plot.Width), interval = Math.Max(BuildInterval, bucket);
        _now = now - Math.Max(Live.RenderDelay, interval + 0.05);
        int style = (Live.Smooth ? 1 : 0) | (Live.ShowFill ? 2 : 0);

        bool rebuild = _now - _buildNow >= interval || _now < _buildNow || _win != _buildWin || _max != _buildMax || plot != _buildPlot || style != _buildStyle;
        if (rebuild)
        {
            double max = Collect(hub, bucket);
            foreach (var r in RefLines) { r.Cur = r.Value(); if (r.Cur > max && r.Cur < 1e6) max = r.Cur; }
            _maxTarget = !double.IsNaN(FixedMax) ? FixedMax : NiceCeil(Math.Max(max * 1.12, MinMax));
        }
        _max = double.IsNaN(_max) ? _maxTarget : Live.Ease(_max, _maxTarget, dt, 5);
        if (Math.Abs(_max - _maxTarget) < _maxTarget * 2e-4) _max = _maxTarget;

        if (rebuild)
        {
            BuildCurves(plot);
            _buildNow = _now; _buildWin = _win; _buildMax = _max; _buildPlot = plot; _buildStyle = style;
            _slide.X = 0;
        }
        else
        {
            // Only move when the shift is visible: long windows scroll a few px/s, so this drops most frames for free.
            double x = -(_now - _buildNow) * plot.Width / _win;
            if (Math.Abs(x - _slide.X) >= 0.5) _slide.X = x;
        }

        if (_max != _gridMax || _win != _gridWin || plot != _gridPlot || _hasData != _hadData) RenderGrid(plot);
        _avgCur = Average?.Invoke() ?? double.NaN;
        RenderOverlay(plot);
    }

    /// <summary>Copies + decimates all series (aligned to absolute time buckets so the curve never shimmers). Returns the visible max.</summary>
    private double Bucket(double plotW)
    {
        double spp = _win / Math.Max(10, plotW), bucket = 0;
        if (spp * 2 > 0.075) { bucket = 0.05; while (bucket < spp * 2) bucket *= 2; } // ≈ one point per 2 px
        return bucket;
    }

    private double Collect(ITelemetryHub hub, double bucket)
    {
        double t0 = _now - _win, max = 0;
        _hasData = false;
        foreach (var s in Series)
        {
            s.Build();
            hub.Get(s.Key).CopySince(t0 - Math.Max(bucket, 0.1) * 3, s.RawT, s.RawV);
            s.T.Clear(); s.V.Clear();
            var rt = s.RawT; var rv = s.RawV; var f = s.Transform;
            int n = rt.Count;
            if (bucket == 0)
                for (int i = 0; i < n; i++) { s.T.Add(rt[i]); s.V.Add(f == null ? rv[i] : f(rv[i])); }
            else
            {
                long cur = long.MinValue; double st = 0, sv = 0; int c = 0;
                for (int i = 0; i < n; i++)
                {
                    long b = (long)Math.Floor(rt[i] / bucket);
                    if (b != cur && c > 0) { s.T.Add(st / c); s.V.Add(sv / c); st = sv = 0; c = 0; }
                    cur = b; st += rt[i]; sv += f == null ? rv[i] : f(rv[i]); c++;
                }
                if (c > 0) { s.T.Add(st / c); s.V.Add(sv / c); }
            }
            for (int i = 0; i < s.V.Count; i++) if (s.T[i] >= t0 && s.V[i] > max) max = s.V[i];
            if (s.V.Count >= 2) _hasData = true;
        }
        return max;
    }

    private void BuildCurves(Rect plot)
    {
        if (_clipPlot != plot || _curveHost.Clip == null)
        {
            _clipPlot = plot;
            var clip = new RectangleGeometry(new Rect(plot.Left, plot.Top - 8, plot.Width, plot.Height + 8.5));
            clip.Freeze();
            _curveHost.Clip = clip;
        }
        double t0 = _now - _win, max = Math.Max(_max, 1e-9);
        using var dc = _curves.RenderOpen();
        foreach (var s in Series) DrawSeries(dc, s, plot, t0, max);
    }

    protected override void OnMouseMove(MouseEventArgs e) { if (Interactive) _hoverX = e.GetPosition(this).X; }
    protected override void OnMouseLeave(MouseEventArgs e) { _hoverX = double.NaN; }

    protected override void OnRender(DrawingContext dc)
    {
        if (Interactive) dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, ActualWidth, ActualHeight)); // hit-test surface
    }

    protected override void OnRenderSizeChanged(SizeChangedInfo sizeInfo) { base.OnRenderSizeChanged(sizeInfo); InvalidateVisual(); }

    private void RenderGrid(Rect plot)
    {
        _gridMax = _max; _gridWin = _win; _gridPlot = plot; _hadData = _hasData;
        using var dc = _grid.RenderOpen();
        if (ShowAxes) DrawGrid(dc, plot, Math.Max(_max, 1e-9));
        if (!_hasData && EmptyText.Length > 0)
        {
            var et = EmptyCache.Get(EmptyText, _dip);
            dc.DrawText(et, new Point(plot.Left + (plot.Width - et.Width) / 2, plot.Top + (plot.Height - et.Height) / 2));
        }
    }
    private double _lblMax = double.NaN, _lblAvg = double.NaN, _lblTime = double.NegativeInfinity;
    private Rect _lblPlot;
    private bool _lblHover;

    private void RenderOverlay(Rect plot)
    {
        double t0 = _now - _win, max = Math.Max(_max, 1e-9);

        // Leading points: one tiny visual per series, moved by transform (no redraw per frame).
        bool legendDirty = false;
        foreach (var s in Series)
        {
            if (s.DotVisual == null)
            {
                s.DotVisual = new DrawingVisual { Transform = s.DotXf };
                using (var d = s.DotVisual.RenderOpen())
                {
                    double gr = ShowAxes ? 11 : 7, cr = ShowAxes ? 2.6 : 1.8;
                    d.DrawEllipse(s.GlowBrush, null, default, gr, gr);
                    d.DrawEllipse(s.DotBrush, null, default, cr, cr);
                    if (ShowAxes)
                    {
                        d.DrawLine(DotTick, new Point(-9, 0), new Point(-5, 0));
                        d.DrawLine(DotTick, new Point(0, -9), new Point(0, -5));
                        d.DrawLine(DotTick, new Point(0, 5), new Point(0, 9));
                    }
                }
                _children.Insert(_children.Count - 1, s.DotVisual);
            }
            bool ok = ValueAt(s, _now, out double v);
            s.ValueNow = ok ? v : s.V.Count > 0 ? s.V[^1] : double.NaN; // no sensor: the legend shows a dash
            double y = plot.Bottom - s.ValueNow / max * plot.Height;
            bool show = ok && y >= plot.Top - 4 && y <= plot.Bottom + 1;
            s.DotVisual.Opacity = show ? 1 : 0;
            if (show && (Math.Abs(s.DotXf.Y - y) >= 0.25 || s.DotXf.X != plot.Right)) { s.DotXf.X = plot.Right; s.DotXf.Y = y; }
            if (ShowLegend && s.Legend && _now - _lblTime >= 0.1)
            {
                var txt = Fmt.Num(s.ValueNow, s.Decimals);
                if (!ReferenceEquals(txt, s.LegendText)) { s.LegendText = txt; legendDirty = true; }
            }
        }

        // Labels layer: redrawn only when a visible string/position changes, or while hovering.
        bool hover = Interactive && !double.IsNaN(_hoverX) && _hoverX >= plot.Left && _hoverX <= plot.Right && _hasData;
        bool refDirty = false;
        foreach (var r in RefLines) if (double.IsNaN(r.CachedFor) || Math.Abs(r.CachedFor - r.Cur) > 0.049) refDirty = true;
        double avgQ = _avgCur > 0 ? Math.Round(_avgCur, 1) : 0;
        if (!(legendDirty || refDirty || hover || _lblHover || avgQ != _lblAvg || max != _lblMax || plot != _lblPlot)) return;
        _lblHover = hover; _lblAvg = avgQ; _lblMax = max; _lblPlot = plot;
        if (legendDirty) _lblTime = _now;

        using var dc = _overlay.RenderOpen();
        foreach (var r in RefLines) DrawRef(dc, r, plot, max);
        if (_avgCur > 0) DrawAverage(dc, plot, max);
        if (ShowLegend) DrawLegend(dc);
        if (hover) DrawHover(dc, plot, t0, max);
    }
    private void DrawSeries(DrawingContext dc, ChartSeries s, Rect plot, double t0, double max)
    {
        var pts = s.Pts;
        pts.Clear();
        int n = s.T.Count;
        if (n < 2) return;
        double sx = plot.Width / _win, sy = plot.Height / max;
        for (int i = 0; i < n; i++) pts.Add(new Point(plot.Left + (s.T[i] - t0) * sx, plot.Bottom - s.V[i] * sy));

        bool fill = s.Fill && Live.ShowFill;
        var geo = new StreamGeometry();
        using (var ctx = geo.Open())
        {
            if (fill) { ctx.BeginFigure(new Point(pts[0].X, plot.Bottom), true, false); ctx.LineTo(pts[0], false, false); }
            else ctx.BeginFigure(pts[0], false, false);

            double spacing = (pts[^1].X - pts[0].X) / (n - 1);
            if (Live.Smooth && spacing > 2.5 && n > 2) { Monotone(pts, s.Slopes, s.Bez); ctx.PolyBezierTo(s.Bez, true, true); }
            else ctx.PolyLineTo(pts, true, true);

            if (fill) ctx.LineTo(new Point(pts[^1].X, plot.Bottom), false, false);
        }
        geo.Freeze();
        if (fill) dc.DrawGeometry(s.FillBrush, null, geo);
        dc.DrawGeometry(fill ? s.ScanBrush : null, s.Pen, geo);
    }

    /// <summary>Fritsch–Carlson monotone cubic → Bézier control points (no overshoot, keeps peaks honest).</summary>
    private static void Monotone(List<Point> p, List<double> m, List<Point> bez)
    {
        int n = p.Count;
        m.Clear(); bez.Clear();
        for (int i = 0; i < n; i++)
        {
            if (i == 0) { m.Add(Slope(p[0], p[1])); continue; }
            if (i == n - 1) { m.Add(Slope(p[n - 2], p[n - 1])); continue; }
            double d0 = Slope(p[i - 1], p[i]), d1 = Slope(p[i], p[i + 1]);
            if (d0 * d1 <= 0) { m.Add(0); continue; }
            double h0 = p[i].X - p[i - 1].X, h1 = p[i + 1].X - p[i].X, w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
            m.Add((w1 + w2) / (w1 / d0 + w2 / d1)); // weighted harmonic mean
        }
        for (int i = 0; i < n - 1; i++)
        {
            double dx = (p[i + 1].X - p[i].X) / 3;
            bez.Add(new Point(p[i].X + dx, p[i].Y + m[i] * dx));
            bez.Add(new Point(p[i + 1].X - dx, p[i + 1].Y - m[i + 1] * dx));
            bez.Add(p[i + 1]);
        }
    }
    private static double Slope(Point a, Point b) => b.X - a.X < 1e-9 ? 0 : (b.Y - a.Y) / (b.X - a.X);

    private void DrawGrid(DrawingContext dc, Rect plot, double max)
    {
        double step = NiceStep(_maxTarget / 4);
        int dec = step < 1 ? 1 : 0;
        for (double v = 0; v <= max * 1.0001; v += step)
        {
            double y = Math.Round(plot.Bottom - v / max * plot.Height) + 0.5;
            if (y < plot.Top - 1) break;
            dc.DrawLine(v == 0 ? Pal.AxisPen : Pal.GridPen, new Point(plot.Left, y), new Point(plot.Right, y));
            var ft = AxisText.Get(Fmt.Num(v, dec), _dip);
            dc.DrawText(ft, new Point(plot.Left - 8 - ft.Width, y - ft.Height / 2));
        }
        int ts = _win <= 35 ? 5 : _win <= 65 ? 10 : _win <= 320 ? 60 : 120;
        for (int k = 0; k <= _win + 0.01; k += ts)
        {
            double x = Math.Round(plot.Right - k / _win * plot.Width) + 0.5;
            if (x < plot.Left - 0.5) break;
            if (k > 0) dc.DrawLine(Pal.GridPen, new Point(x, plot.Top), new Point(x, plot.Bottom));
            dc.DrawLine(Pal.AxisPen, new Point(x, plot.Bottom), new Point(x, plot.Bottom + 4));
            for (int m = 1; m < 5 && k + ts * m / 5.0 <= _win; m++)
            {
                double mx = Math.Round(plot.Right - (k + ts * m / 5.0) / _win * plot.Width) + 0.5;
                if (mx > plot.Left) dc.DrawLine(Pal.TickPen, new Point(mx, plot.Bottom), new Point(mx, plot.Bottom + 2));
            }
            var ft = AxisText.Get(TimeLabel(k), _dip);
            double tx = Math.Clamp(x - ft.Width / 2, plot.Left, plot.Right - ft.Width + RightPad);
            dc.DrawText(ft, new Point(tx, plot.Bottom + 5));
        }
    }

    private static string TimeLabel(int k)
    {
        if (TimeLabels.TryGetValue(k, out var s)) return s;
        s = k == 0 ? "NOW" : k < 60 ? $"-{k}S" : k % 60 == 0 ? $"-{k / 60}M" : $"-{k / 60}M{k % 60}S";
        TimeLabels[k] = s;
        return s;
    }

    private void DrawRef(DrawingContext dc, RefLine r, Rect plot, double max)
    {
        if (double.IsNaN(r.Cur) || r.Cur <= 0) return;
        double y = Math.Round(plot.Bottom - r.Cur / max * plot.Height) + 0.5;
        if (y < plot.Top - 1) return;
        dc.DrawLine(r.Pen, new Point(plot.Left, y), new Point(plot.Right, y));
        if (double.IsNaN(r.CachedFor) || Math.Abs(r.CachedFor - r.Cur) > 0.049) { r.CachedFor = r.Cur; r.Text = r.Label + " " + Fmt.Num(r.Cur, 1) + (YUnit.Length > 0 ? " " + YUnit : ""); }
        var ft = RefText.Get(r.Text, _dip);
        var bg = new Rect(Math.Round(plot.Right - ft.Width - 12) + 0.5, Math.Round(y - ft.Height - 3) + 0.5, Math.Ceiling(ft.Width) + 8, Math.Ceiling(ft.Height) + 1);
        dc.DrawRectangle(LabelBg, LabelPen, bg);
        dc.DrawText(ft, new Point(bg.Left + 4, bg.Top + 0.5));
        dc.DrawRectangle(r.Brush, null, new Rect(bg.Left - 7, y - 2, 4, 4)); // key
    }
    private static readonly Brush LabelBg = Pal.B(Pal.A(Pal.C("#000000"), 0xE6));
    private static readonly Pen LabelPen = Pal.P(Pal.C("#3A3A3A"), 1);

    private void DrawAverage(DrawingContext dc, Rect plot, double max)
    {
        double y = Math.Round(plot.Bottom - _avgCur / max * plot.Height) + 0.5;
        if (y < plot.Top) return;
        dc.DrawLine(_avgPen, new Point(plot.Left, y), new Point(plot.Right, y));
        if (double.IsNaN(_avgCached) || Math.Abs(_avgCached - _avgCur) > 0.049) { _avgCached = _avgCur; _avgText = AverageLabel + " " + Fmt.Num(_avgCur, 1); }
        var ft = RefText.Get(_avgText, _dip);
        var bg = new Rect(Math.Round(plot.Left + 6) + 0.5, Math.Round(y - ft.Height - 3) + 0.5, Math.Ceiling(ft.Width) + 8, Math.Ceiling(ft.Height) + 1);
        dc.DrawRectangle(LabelBg, LabelPen, bg);
        dc.DrawText(ft, new Point(bg.Left + 4, bg.Top + 0.5));
    }

    private void DrawLegend(DrawingContext dc)
    {
        double x = Left;
        foreach (var s in Series)
        {
            if (!s.Legend) continue;
            var lab = LegendLabel.Get(s.Label, _dip);
            var unitW = s.Unit.Length > 0 ? Small.Get(s.Unit, _dip).Width : 0;
            if (x + 16 + lab.Width + 7 + LegendValue.Get(s.LegendText ?? "", _dip).Width + 3 + unitW > ActualWidth - RightPad) break; // no room: drop the rest
            dc.DrawLine(s.Pen!, new Point(x, 9.5), new Point(x + 14, 9.5));
            x += 19;
            dc.DrawText(lab, new Point(x, 9.5 - lab.Height / 2));
            x += lab.Width + 7;
            var val = LegendValue.Get(s.LegendText ?? "", _dip);
            dc.DrawText(val, new Point(x, 9.5 - val.Height / 2));
            x += val.Width + 3;
            if (s.Unit.Length > 0)
            {
                var u = Small.Get(s.Unit, _dip);
                dc.DrawText(u, new Point(x, 9.5 - u.Height / 2 + 0.5));
                x += u.Width;
            }
            x += 18;
        }
    }

    private void DrawHover(DrawingContext dc, Rect plot, double t0, double max)
    {
        double th = t0 + (_hoverX - plot.Left) / plot.Width * _win;
        double x = Math.Round(_hoverX) + 0.5;
        dc.DrawLine(Pal.CrossPen, new Point(x, plot.Top), new Point(x, plot.Bottom));

        var head = Small.Get(Math.Abs(_now - th) < 0.05 ? "T NOW" : "T-" + Fmt.Num(_now - th, 1) + "S", _dip);
        double cardW = head.Width, rows = 0;
        foreach (var s in Series)
        {
            if (!ValueAt(s, th, out double v)) continue;
            double y = plot.Bottom - v / max * plot.Height;
            dc.DrawRectangle(Pal.CardB, CardPen, new Rect(Math.Round(_hoverX) - 3, Math.Round(y) - 3, 6, 6));
            if (rows == 0) dc.DrawLine(Pal.CrossPen, new Point(plot.Left, Math.Round(y) + 0.5), new Point(plot.Right, Math.Round(y) + 0.5));
            double rw = 18 + LegendLabel.Get(s.Label, _dip).Width + 14 + TipValue.Get(Fmt.Num(v, s.Decimals), _dip).Width + 4 + Small.Get(s.Unit.Length == 0 ? " " : s.Unit, _dip).Width;
            cardW = Math.Max(cardW, rw);
            rows++;
        }
        if (rows == 0) return;
        cardW += 20;
        double cardH = 28 + rows * 19;
        double cx = _hoverX + 14;
        if (cx + cardW > ActualWidth - 2) cx = _hoverX - 14 - cardW;
        double cy = plot.Top + 4;
        cx = Math.Round(cx) + 0.5; cy = Math.Round(cy) + 0.5;
        dc.DrawRectangle(Pal.CardB, CardPen, new Rect(cx, cy, cardW, cardH));
        dc.DrawRectangle(Pal.WhiteB, null, new Rect(cx, cy, cardW, 4));
        dc.DrawText(head, new Point(cx + 10, cy + 8));
        double ry = cy + 26;
        foreach (var s in Series)
        {
            if (!ValueAt(s, th, out double v)) continue;
            dc.DrawLine(s.Pen!, new Point(cx + 8, ry + 8.5), new Point(cx + 19, ry + 8.5));
            var lab = LegendLabel.Get(s.Label, _dip);
            dc.DrawText(lab, new Point(cx + 24, ry + 8 - lab.Height / 2));
            var u = Small.Get(s.Unit.Length == 0 ? " " : s.Unit, _dip);
            var val = TipValue.Get(Fmt.Num(v, s.Decimals), _dip);
            double vx = cx + cardW - 10 - u.Width - 4 - val.Width;
            dc.DrawText(val, new Point(vx, ry + 8 - val.Height / 2));
            dc.DrawText(u, new Point(cx + cardW - 10 - u.Width, ry + 8 - u.Height / 2 + 0.5));
            ry += 19;
        }
    }

    private static bool ValueAt(ChartSeries s, double t, out double v)
    {
        v = 0;
        var T = s.T;
        int n = T.Count;
        if (n == 0 || t < T[0] || t > T[n - 1]) return false;
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid; }
        double k = T[hi] > T[lo] ? (t - T[lo]) / (T[hi] - T[lo]) : 0;
        v = s.V[lo] + (s.V[hi] - s.V[lo]) * k;
        return true;
    }

    public static double NiceStep(double x)
    {
        if (x <= 0 || double.IsNaN(x)) return 1;
        double e = Math.Pow(10, Math.Floor(Math.Log10(x))), f = x / e;
        return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * e;
    }
    public static double NiceCeil(double x) { double s = NiceStep(x / 4); return Math.Ceiling(x / s - 1e-9) * s; }
}

/// <summary>Compact LiveChart without axes, legend or hover (KPI cards, widget).</summary>
public sealed class Sparkline : LiveChart
{
    public Sparkline() { ShowAxes = false; ShowLegend = false; Interactive = false; EmptyText = ""; IsHitTestVisible = false; WindowSeconds = 60; }
    public string SeriesKey { get; set; } = "";
    public Color Color { get; set; } = Pal.White;
    public bool Dashed { get; set; }

    protected override void OnInitialized(EventArgs e)
    {
        base.OnInitialized(e);
        if (SeriesKey.Length > 0) Series.Add(new ChartSeries(SeriesKey, "", Color, "") { Thickness = 1.3, Line = Dashed ? Pal.DashKind.Dash : Pal.DashKind.Solid });
    }
}
