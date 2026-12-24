using System.Windows;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>Segmented dial: 60 ticks, primary segment lit white (with bloom), secondary lit grey, the rest dark.
/// Big monospace number in the centre. Redraws only when the lit tick count or the centre text changes.</summary>
public sealed class RingGauge : FrameworkElement, ILive
{
    private const int N = 60;
    public double Total { get; set; } = 1;
    public double Primary { get; set; }
    public double Secondary { get; set; }
    public double Thickness { get; set; } = 10;
    public int Decimals { get; set; } = 1;
    public bool ShowPercent { get; set; }
    public string Unit { get; set; } = "";
    /// <summary>Kept for XAML compatibility; the dial is monochrome (primary = white, secondary = grey).</summary>
    public Color Color { get; set; }
    public Color SecondaryColor { get; set; }

    private static readonly double[] Cos = new double[N], Sin = new double[N];
    private static readonly Pen Lit = Pal.P(Pal.C("#F4F4F4"), 2.2), LitGlow = Pal.P(Color.FromArgb(0x2C, 255, 255, 255), 6),
        Lead = Pal.P(Pal.C("#FFFFFF"), 3), Sec = Pal.P(Pal.C("#8A8A8A"), 2.2), Off = Pal.P(Pal.C("#222222"), 2.2),
        Guide = Pal.P(Pal.C("#1E1E1E"), 1), GuideDot = Pal.P(Pal.C("#2E2E2E"), 1, Pal.DashKind.Dot), Mark = Pal.P(Pal.C("#9A9A9A"), 1);

    static RingGauge()
    {
        for (int i = 0; i < N; i++) { double a = -Math.PI / 2 + (i + 0.5) / N * Math.PI * 2; Cos[i] = Math.Cos(a); Sin[i] = Math.Sin(a); }
    }

    private Spring _p, _s, _t;
    private double _dip = 1, _cacheSize, _since = 1;
    private TextCache? _big, _glow, _unit;
    private readonly Dictionary<string, Drawing> _glowDrawings = new();
    private string _lastUnit = "";
    private string? _drawnText;
    private long _drawnKey = long.MinValue;

    public RingGauge() { Loaded += (_, _) => _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip; }

    public void Tick(double now, double dt)
    {
        _p.Step(Primary, dt, 9); _s.Step(Secondary, dt, 9); _t.Step(Math.Max(Total, 1e-6), dt, 9);
        _since += dt;
        if (_since < 1 / 15.0) return; // a stepped dial reads fine at 15 Hz and each redraw re-rasterises its cached panel
        Counts(out int lit, out int prim);
        string txt = ShowPercent ? Fmt.Num(Frac() * 100, 0) : Fmt.Num(_p.X + _s.X, Decimals);
        long key = lit * 100L + prim;
        if (key != _drawnKey || !ReferenceEquals(txt, _drawnText) || _lastUnit != Unit) { _drawnKey = key; _drawnText = txt; _lastUnit = Unit; _since = 0; InvalidateVisual(); }
    }

    private double Frac() => Math.Clamp((_p.X + _s.X) / Math.Max(_t.X, 1e-6), 0, 1);
    private void Counts(out int lit, out int prim)
    {
        double total = Math.Max(_t.X, 1e-6);
        lit = (int)Math.Round(Frac() * N);
        prim = Math.Min(lit, (int)Math.Round(Math.Clamp(_p.X / total, 0, 1) * N));
    }

    protected override void OnRender(DrawingContext dc)
    {
        double size = Math.Min(ActualWidth, ActualHeight);
        if (size < 30) return;
        if (_big == null || Math.Abs(_cacheSize - size) > 0.5)
        {
            _cacheSize = size;
            _big = new TextCache(Pal.MonoBold, Math.Round(size * 0.2), Pal.WhiteB);
            _glow = new TextCache(Pal.MonoBold, Math.Round(size * 0.2), Pal.GlowBrush(0.45));
            _glowDrawings.Clear();
            _unit = new TextCache(Pal.Mono, Math.Max(9, Math.Round(size * 0.085)), Pal.MutedB);
        }
        var c = new Point(ActualWidth / 2, ActualHeight / 2);
        double r1 = size / 2 - 3, r0 = r1 - Thickness;
        Counts(out int lit, out int prim);

        dc.DrawEllipse(null, Guide, c, r0 - 5, r0 - 5);
        dc.DrawEllipse(null, GuideDot, c, r0 - 9, r0 - 9);
        for (int i = 0; i < N; i++)
        {
            bool major = i % 5 == 4;
            double a0 = major ? r0 - 2 : r0, a1 = r1;
            var p0 = new Point(c.X + Cos[i] * a0, c.Y + Sin[i] * a0);
            var p1 = new Point(c.X + Cos[i] * a1, c.Y + Sin[i] * a1);
            if (i < prim) { dc.DrawLine(LitGlow, p0, p1); dc.DrawLine(i == lit - 1 ? Lead : Lit, p0, p1); }
            else if (i < lit) dc.DrawLine(i == lit - 1 ? Lead : Sec, p0, p1);
            else dc.DrawLine(Off, p0, p1);
        }
        // crosshair marks at N/E/S/W, just outside the dial
        for (int q = 0; q < 4; q++)
        {
            double a = q * Math.PI / 2, cx = Math.Cos(a), sy = Math.Sin(a);
            dc.DrawLine(Mark, new Point(c.X + cx * (r1 + 1), c.Y + sy * (r1 + 1)), new Point(c.X + cx * (r1 + 3.5), c.Y + sy * (r1 + 3.5)));
        }

        string bigText = ShowPercent ? Fmt.Num(Frac() * 100, 0) : Fmt.Num(_p.X + _s.X, Decimals);
        var big = _big.Get(bigText, _dip);
        var unit = _unit!.Get(ShowPercent ? "%" : Unit, _dip);
        double hTot = big.Height + unit.Height - 4;
        if (!_glowDrawings.TryGetValue(bigText, out var glow))
        {
            if (_glowDrawings.Count > 256) _glowDrawings.Clear();
            _glowDrawings[bigText] = glow = Pal.GlowDrawing(_glow!.Get(bigText, _dip));
        }
        Pal.DrawGlowText(dc, big, glow, new Point(Math.Round(c.X - big.Width / 2), Math.Round(c.Y - hTot / 2)));
        dc.DrawText(unit, new Point(c.X - unit.Width / 2, c.Y - hTot / 2 + big.Height - 4));
    }
}
