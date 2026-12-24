using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls;

/// <summary>Anything the window's single CompositionTarget.Rendering loop drives.</summary>
public interface ILive { void Tick(double now, double dt); }

public static class Live
{
    public static ITelemetryHub Hub { get; set; } = null!;
    public static bool Smooth { get; set; } = true;
    public static bool ShowFill { get; set; } = true;
    /// <summary>Charts render this far behind the newest sample so the leading edge can be interpolated.</summary>
    public const double RenderDelay = 0.1;

    /// <summary>Animation cadence cap (0 = every monitor frame). All visuals of a window update on the same frames:
    /// WPF cost scales with the number of frames that change anything, not with how much changes.</summary>
    public static int MaxFps { get; set; } = 60;

    /// <summary>Frame gate for a window's Rendering handler. Returns false for frames to skip.</summary>
    public static bool Commit(TimeSpan renderingTime, ref TimeSpan last, out double dt)
    {
        dt = 0;
        if (renderingTime == last) return false; // Rendering can fire more than once per frame
        double since = (renderingTime - last).TotalSeconds;
        if (last != TimeSpan.Zero && MaxFps > 0 && since < 1.0 / MaxFps - 0.004) return false;
        dt = last == TimeSpan.Zero ? 1 / 60.0 : Math.Clamp(since, 0.001, 0.25);
        last = renderingTime;
        return true;
    }

    /// <summary>Exponential approach, frame-rate independent.</summary>
    public static double Ease(double x, double target, double dt, double rate) => x + (target - x) * (1 - Math.Exp(-dt * rate));

    public static IEnumerable<T> Descendants<T>(DependencyObject root) where T : class
    {
        foreach (var child in LogicalTreeHelper.GetChildren(root))
        {
            if (child is not DependencyObject d) continue;
            if (d is T t) yield return t;
            foreach (var x in Descendants<T>(d)) yield return x;
        }
    }
}

/// <summary>Critically damped spring (implicit integration: stable at any dt).</summary>
public struct Spring
{
    public double X, V;
    public bool Init;
    public void Step(double target, double dt, double omega = 11)
    {
        if (!Init || double.IsNaN(X)) { X = target; V = 0; Init = true; return; }
        dt = Math.Min(dt, 0.1);
        double f = 1 + 2 * dt * omega, oo = omega * omega, hoo = dt * oo, hhoo = dt * hoo, inv = 1 / (f + hhoo);
        double nx = (f * X + dt * V + hhoo * target) * inv;
        V = (V + hoo * (target - X)) * inv;
        X = nx;
    }
    public readonly bool Settled(double target, double eps) => Math.Abs(X - target) < eps && Math.Abs(V) < eps * 4;
}

/// <summary>Number formatting (invariant culture: dot decimals on any locale) with a quantised string cache.</summary>
public static class Fmt
{
    public static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    // per-thread: SignalField formats labels on its render worker while the UI thread formats readouts
    [ThreadStatic] private static Dictionary<long, string>? _cache;
    private static readonly double[] Pow = { 1, 10, 100, 1000 };

    public static string Num(double v, int decimals)
    {
        var Cache = _cache ??= new Dictionary<long, string>();
        if (double.IsNaN(v) || double.IsInfinity(v)) return "–";
        decimals = Math.Clamp(decimals, 0, 3);
        double q = Math.Round(v * Pow[decimals]);
        if (Math.Abs(q) > 1e14) return v.ToString("N0", Inv);
        long key = (long)q * 4 + decimals;
        if (Cache.TryGetValue(key, out var s)) return s;
        if (Cache.Count > 20000) Cache.Clear(); // shortcut: crude bound, fine for UI-sized value ranges
        s = (q / Pow[decimals]).ToString("N" + decimals, Inv);
        Cache[key] = s;
        return s;
    }

    public static string Gb(double gb) => Num(gb, 1);
    public static string Ms(double ms) => ms <= 0 ? "–" : ms >= 10000 ? Num(ms / 1000, 1) + " s" : Num(ms, 0) + " ms";
    public static string Time(DateTime t) => t.ToString("HH:mm:ss", Inv);
}

/// <summary>A text sink whose number eases toward a target each frame. Text only changes when the rounded value changes.</summary>
public sealed class NumText
{
    private readonly Action<string> _set;
    private readonly int _decimals;
    private readonly string _suffix;
    private readonly Dictionary<string, string> _suffixed = new();
    private Spring _s;
    private string? _last;
    public double Target { get; set; }
    public double Omega { get; set; } = 11;
    public bool Blank { get; set; }   // show "–" instead of a value
    /// <summary>Max text refresh rate. Readouts that flicker faster than ~12 Hz are unreadable and cost layout work.</summary>
    public double MaxHz { get; set; } = 12;
    private double _since = 1;

    public NumText(TextBlock tb, int decimals, string suffix = "") : this(s => tb.Text = s, decimals, suffix) { }
    public NumText(System.Windows.Documents.Run run, int decimals, string suffix = "") : this(s => run.Text = s, decimals, suffix) { }
    public NumText(Action<string> set, int decimals, string suffix) { _set = set; _decimals = decimals; _suffix = suffix; }

    /// <summary>Jump to the target on the next tick (use when the number changes meaning).</summary>
    public void Snap() { _s.Init = false; _since = 1; }

    public void Tick(double dt)
    {
        _s.Step(Target, dt, Omega);
        _since += dt;
        string s = Blank ? "–" : Fmt.Num(_s.X, _decimals);
        if (ReferenceEquals(s, _last) || (_since < 1 / MaxHz && _last != null)) return;
        _since = 0;
        _last = s;
        if (_suffix.Length == 0) { _set(s); return; }
        if (!_suffixed.TryGetValue(s, out var full)) { if (_suffixed.Count > 4096) _suffixed.Clear(); _suffixed[s] = full = s + _suffix; }
        _set(full);
    }
}

/// <summary>FormattedText cache for OnRender drawing.</summary>
public sealed class TextCache
{
    private readonly Dictionary<string, FormattedText> _map = new();
    private readonly Typeface _face;
    private readonly double _size;
    private readonly Brush _brush;
    public TextCache(Typeface face, double size, Brush brush) { _face = face; _size = size; _brush = brush; }

    public FormattedText Get(string s, double pixelsPerDip)
    {
        if (_map.TryGetValue(s, out var ft)) return ft;
        if (_map.Count > 512) _map.Clear();
        ft = new FormattedText(s, Fmt.Inv, FlowDirection.LeftToRight, _face, _size, _brush, pixelsPerDip);
        _map[s] = ft;
        return ft;
    }
}

/// <summary>Monochrome HUD palette: white on black, series told apart by luminance and line style.</summary>
public static class Pal
{
    public static readonly FontFamily MonoFamily = new("Cascadia Mono, Consolas");
    public static readonly Typeface Mono = new(MonoFamily, FontStyles.Normal, FontWeights.Normal, FontStretches.Normal);
    public static readonly Typeface MonoBold = new(MonoFamily, FontStyles.Normal, FontWeights.Bold, FontStretches.Normal);
    public static readonly Typeface Ui = Mono, UiSemi = MonoBold;

    public static readonly Color White = C("#F4F4F4"), Text = C("#E6E6E6"), Muted = C("#8E8E8E"), Dim = C("#5A5A5A"),
        Faint = C("#262626"), Border = C("#2A2A2A"), Panel = C("#050506"),
        // series: luminance only
        Vram = C("#F4F4F4"), Ram = C("#A8A8A8"), Tps = C("#FFFFFF"), Gpu = C("#F4F4F4"), Power = C("#7E7E7E"), Pcie = C("#9A9A9A"),
        Crit = C("#B0403C"); // the only color in the app: tiny status dots

    public static readonly Brush TextB = B(Text), WhiteB = B(White), MutedB = B(Muted), DimB = B(Dim), FaintB = B(Faint),
        CardB = B(C("#000000")), CardBorderB = B(C("#D8D8D8")), CritB = B(Crit), BlackB = B(C("#000000")), PanelB = B(Panel);
    public static readonly Pen GridPen = P(C("#2A2A2A"), 1, DashKind.Dot), AxisPen = P(C("#3C3C3C"), 1), CrossPen = P(C("#B8B8B8"), 1, DashKind.Dash),
        CardPen = P(C("#D8D8D8"), 1), BorderPen = P(Border, 1), BracketPen = P(C("#EDEDED"), 1), TickPen = P(C("#3A3A3A"), 1);

    /// <summary>Horizontal scanline fill (invariant to horizontal scrolling, so sliding charts never shimmer).</summary>
    public static readonly Brush ScanB = Scan(C("#FFFFFF"), 0x40), HatchB = Stripes(C("#A8A8A8"));
    public static readonly Brush FreeB = B(C("#1A1A1A"));

    public static Color C(string hex) => (Color)ColorConverter.ConvertFromString(hex);
    public static Color A(Color c, byte a) => Color.FromArgb(a, c.R, c.G, c.B);
    public static SolidColorBrush B(Color c) { var b = new SolidColorBrush(c); b.Freeze(); return b; }

    public enum DashKind { Solid, Dash, Dot }
    public static Pen P(Color c, double th, DashKind dash = DashKind.Solid)
    {
        var p = new Pen(B(c), th) { StartLineCap = PenLineCap.Flat, EndLineCap = PenLineCap.Flat, LineJoin = PenLineJoin.Round };
        if (dash == DashKind.Dash) { p.DashStyle = new DashStyle(new double[] { 4, 3 }, 0); p.DashCap = PenLineCap.Flat; }
        else if (dash == DashKind.Dot) { p.DashStyle = new DashStyle(new double[] { 1, 2 }, 0); p.DashCap = PenLineCap.Flat; }
        p.Freeze();
        return p;
    }
    public static Pen P(Color c, double th, bool dashed) => P(c, th, dashed ? DashKind.Dash : DashKind.Solid);

    public static Brush VGrad(Color c, byte top, byte bottom)
    {
        var g = new LinearGradientBrush(A(c, top), A(c, bottom), 90);
        g.Freeze();
        return g;
    }

    /// <summary>1 px line every 3 px, tiled in absolute units.</summary>
    public static Brush Scan(Color c, byte alpha) => Tile(new Rect(0, 0, 1, 1), new Size(1, 3), A(c, alpha));
    /// <summary>Vertical stripes (1 on / 1 off) for static bars.</summary>
    public static Brush Stripes(Color c) => Tile(new Rect(0, 0, 1, 1), new Size(2, 1), c);

    private static Brush Tile(Rect on, Size cell, Color c)
    {
        var g = new DrawingGroup();
        g.Children.Add(new GeometryDrawing(Brushes.Transparent, null, new RectangleGeometry(new Rect(cell))));
        g.Children.Add(new GeometryDrawing(B(c), null, new RectangleGeometry(on)));
        var b = new DrawingBrush(g)
        {
            TileMode = TileMode.Tile, Stretch = Stretch.None, Viewbox = new Rect(cell), ViewboxUnits = BrushMappingMode.Absolute,
            Viewport = new Rect(cell), ViewportUnits = BrushMappingMode.Absolute,
        };
        RenderOptions.SetCachingHint(b, CachingHint.Cache);
        b.Freeze();
        return b;
    }

    public static Brush LevelBrush(string level) => level switch
    {
        "crit" => CritB, "warn" => WhiteB, "ok" => B(C("#6A6A6A")), "info" => B(C("#A0A0A0")), _ => DimB,
    };

    // ---- glow: offset copies of the glyph run in a faint brush. Glyph runs come from the GPU glyph cache, so this is far
    // cheaper than stroking glyph outlines (no tessellation), and nothing here is a live Effect. ----
    private static readonly TranslateTransform[] GlowOffsets = MakeOffsets();
    private static TranslateTransform[] MakeOffsets()
    {
        var o = new TranslateTransform[16];
        for (int i = 0; i < 8; i++)
        {
            double a = i * Math.PI / 4, b = a + Math.PI / 8;
            o[i] = new TranslateTransform(Math.Cos(a) * 1.4, Math.Sin(a) * 1.4);
            o[i + 8] = new TranslateTransform(Math.Cos(b) * 3.2, Math.Sin(b) * 3.2);
            o[i].Freeze(); o[i + 8].Freeze();
        }
        return o;
    }
    private static readonly Dictionary<int, Brush> GlowBrushes = new();
    /// <summary>Brush for the glow copies (alpha scaled by strength 0..1).</summary>
    public static Brush GlowBrush(double strength)
    {
        int a = (int)Math.Round(Math.Clamp(strength, 0, 1) * 0x1C);
        if (!GlowBrushes.TryGetValue(a, out var b)) GlowBrushes[a] = b = B(Color.FromArgb((byte)a, 255, 255, 255));
        return b;
    }

    /// <summary>Formats the glow copy once (DrawText re-runs line layout on every call; a frozen Drawing does not).</summary>
    public static Drawing GlowDrawing(FormattedText glowFt)
    {
        var g = new DrawingGroup();
        using (var c = g.Open()) c.DrawText(glowFt, default);
        g.Freeze();
        return g;
    }

    /// <summary>Draws <paramref name="ft"/> with a soft white bloom made of offset replays of <paramref name="glow"/> (see <see cref="GlowDrawing"/>).</summary>
    public static void DrawGlowText(DrawingContext dc, FormattedText ft, Drawing? glow, Point at)
    {
        if (glow != null)
        {
            dc.PushTransform(new TranslateTransform(at.X, at.Y));
            foreach (var o in GlowOffsets) { dc.PushTransform(o); dc.DrawDrawing(glow); dc.Pop(); }
            dc.Pop();
        }
        dc.DrawText(ft, at);
    }

    private static readonly RadialGradientBrush HaloB = MakeHalo();
    private static RadialGradientBrush MakeHalo()
    {
        var g = new RadialGradientBrush();
        g.GradientStops.Add(new GradientStop(Color.FromArgb(0x70, 255, 255, 255), 0));
        g.GradientStops.Add(new GradientStop(Color.FromArgb(0x18, 255, 255, 255), 0.45));
        g.GradientStops.Add(new GradientStop(Color.FromArgb(0x00, 255, 255, 255), 1));
        g.Freeze();
        return g;
    }
    /// <summary>Soft white halo, for glowing points.</summary>
    public static Brush Halo => HaloB;
}
