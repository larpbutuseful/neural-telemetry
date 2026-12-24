using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls;

/// <summary>A live 3D hologram of this PC: CPU, memory modules, every GPU, NPU and disks, lit by their real load.
/// Drag to turn it. Plain projected quads: the scene is a few dozen boxes that never intersect.</summary>
public sealed class MachineView : FrameworkElement, ILive
{
    private readonly record struct V3(double X, double Y, double Z);
    private sealed record Part(V3 Min, V3 Max, double Fill, bool FillUp, double Glow, int Cells);
    private sealed record Callout(V3 At, string Title, string Detail, bool Right);

    private const double Pitch = 0.62, HalfW = 11, HalfD = 13;
    private static readonly Pen[] Edges = Enumerable.Range(0, 5).Select(i => Pal.P(Color.FromArgb((byte)(70 + i * 46), 255, 255, 255), i == 4 ? 1.4 : 1)).ToArray();
    private static readonly Pen Trace = Pal.P(Pal.C("#2C2C2C"), 1), Leader = Pal.P(Pal.C("#6A6A6A"), 1), Grid = Pal.P(Pal.C("#141414"), 1);
    private static readonly Brush TopB = Pal.B(Pal.C("#101010")), FrontB = Pal.B(Pal.C("#0A0A0A")), SideB = Pal.B(Pal.C("#060606")), BoardB = Pal.B(Pal.C("#050505")),
        OffB = Pal.B(Pal.C("#1C1C1C")), LitB = Pal.B(Pal.C("#F0F0F0")), LitTopB = Pal.B(Pal.C("#B4B4B4"));

    private readonly TextCache _title = new(Pal.MonoBold, 11.5, Pal.WhiteB), _detail = new(Pal.Mono, 10.5, Pal.MutedB);
    private readonly List<Part> _parts = new();
    private readonly List<Callout> _callouts = new();
    private readonly List<(V3 From, V3 To, double Speed)> _links = new();
    private double _t, _since = 1, _drag, _yaw, _scale, _cx, _cy, _cos, _sin, _dragX = double.NaN, _dip = 1;

    public MachineView()
    {
        ClipToBounds = true;
        Cursor = Cursors.SizeWE;
        Loaded += (_, _) => _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip;
    }

    protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e) { _dragX = e.GetPosition(this).X; CaptureMouse(); }
    protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e) { _dragX = double.NaN; ReleaseMouseCapture(); }
    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (double.IsNaN(_dragX) || !IsMouseCaptured) return;
        double x = e.GetPosition(this).X;
        _drag = Math.Clamp(_drag + (x - _dragX) * 0.006, -0.9, 0.9); // the far side is never drawn, so it cannot be turned to
        _dragX = x;
    }

    public void Tick(double now, double dt)
    {
        _t += dt; _since += dt;
        if (_since < 1 / 30.0) return;
        _since = 0;
        Build();
        InvalidateVisual();
    }

    private static double Frac(double used, double total) => total > 0 && used > 0 ? Math.Min(used / total, 1) : 0;
    private static bool Integrated(GpuInfo g) => g.VramTotalGb < 2;
    private static string ShortGpu(string n) => n.Replace("NVIDIA ", "").Replace("GeForce ", "").Replace("AMD ", "").Replace("(TM)", "").Replace("(R)", "").Trim();

    /// <summary>Lays out what this PC has. x: left to right, y: up, z: towards the viewer.</summary>
    private void Build()
    {
        _parts.Clear(); _callouts.Clear(); _links.Clear();
        var hub = Live.Hub;
        var hw = hub.LatestHw;
        var pc = hub.Backend.Hardware;
        var gpus = hub.Gpus;
        var models = hub.Backend.LoadedModels;
        bool busy = hub.CurrentTps > 0.5;
        double cpu = hw?.CpuPct is > 0 and var c ? c / 100 : 0, modelRam = models.Sum(m => m.RamGb);

        var cpuAt = new V3(-3, 1.4, -7);
        _parts.Add(new Part(new(-5.4, 0.3, -9.4), new(-0.6, 1.4, -4.6), cpu, false, cpu, Math.Clamp(pc.Cores, 4, 64)));
        _callouts.Add(new Callout(cpuAt, "CPU  " + Fmt.Num(cpu * 100, 0) + "%", hub.CpuName + (pc.Cores > 0 ? $"  {pc.Cores}C/{pc.Threads}T" : ""), false));

        int sticks = Math.Clamp(pc.RamModules, 1, 8);
        double ram = Frac(hw?.RamUsedGb ?? 0, hw?.RamTotalGb ?? 0), stickX = 2;
        for (int i = 0; i < sticks; i++, stickX += 1.05)
            _parts.Add(new Part(new(stickX, 0.3, -11), new(stickX + 0.42, 3.2, -3.4), ram, true, modelRam > 0 && busy ? 0.9 : 0.35, 12));
        var ramAt = new V3(2.2, 3.2, -9.5);
        _callouts.Add(new Callout(ramAt, $"RAM  {Fmt.Gb(hw?.RamUsedGb ?? double.NaN)} / {Fmt.Gb(hw?.RamTotalGb ?? double.NaN)} GB",
            (pc.RamModules > 0 ? $"{pc.RamModules} x {pc.RamType}  {pc.RamMts} MT/s" : "") + (modelRam > 0.05 ? $"  model {Fmt.Gb(modelRam)} GB" : ""), false));
        if (modelRam > 0.05 && busy) _links.Add((new(2.2, 0.35, -7), cpuAt with { Y = 0.35 }, 1.4));

        var cards = gpus.Where(g => !Integrated(g)).ToArray();
        double step = Math.Min(3.6, 12.5 / Math.Max(cards.Length, 1)), z = -1.6;
        foreach (var g in cards)
        {
            double load = double.IsNaN(g.Utilization) ? 0 : g.Utilization / 100;
            _parts.Add(new Part(new(-9.5, 0.3, z), new(6, 3.7, z + step * 0.55), Frac(g.VramUsedGb, g.VramTotalGb), false, 0.35 + load * 0.65, 34));
            _callouts.Add(new Callout(new(5.2, 3.7, z + step * 0.27), $"{ShortGpu(g.Name)}  {Fmt.Num(g.Utilization, 0)}%",
                $"{Fmt.Gb(g.VramUsedGb)} / {Fmt.Gb(g.VramTotalGb)} GB" + (g.TempC > 0 ? $"  {Fmt.Num(g.TempC, 0)} °C" : "") + (g.PowerW > 0 ? $"  {Fmt.Num(g.PowerW, 0)} W" : ""), true));
            _links.Add((cpuAt with { Y = 0.35 }, new(-3, 0.35, z), load > 0.1 ? 0.5 + load : 0));
            z += step;
        }
        double chipZ = -9.4;
        foreach (var (name, detail) in gpus.Where(Integrated).Select(g => (ShortGpu(g.Name), "integrated GPU  " + Fmt.Num(g.Utilization, 0) + "%"))
                     .Concat(pc.Npu.Length > 0 ? new[] { (pc.Npu, "NPU") } : Array.Empty<(string, string)>()).Take(3))
        {
            _parts.Add(new Part(new(-9.4, 0.3, chipZ), new(-7.4, 0.8, chipZ + 2), 0, false, 0.35, 4));
            _callouts.Add(new Callout(new(-8.4, 0.8, chipZ + 1), name, detail, false));
            chipZ += 2.8;
        }
        double diskZ = -1.4;
        foreach (string d in pc.Disks.Take(4))
        {
            _parts.Add(new Part(new(7.4, 0.3, diskZ), new(10, 0.7, diskZ + 2.4), 0, false, 0.35, 4));
            _callouts.Add(new Callout(new(9.4, 0.7, diskZ + 1.2), "DISK", d, true));
            diskZ += 3.2;
        }
    }

    private Point Project(V3 p)
    {
        double x = p.X * _cos - p.Z * _sin, z = p.X * _sin + p.Z * _cos;
        return new Point(_cx + _scale * x, _cy + _scale * (z * Math.Sin(Pitch) - p.Y * Math.Cos(Pitch)));
    }
    private double Depth(Part p) => (p.Min.X + p.Max.X) / 2 * _sin + (p.Min.Z + p.Max.Z) / 2 * _cos;

    private static void Quad(StreamGeometryContext g, Point a, Point b, Point c, Point d)
    {
        g.BeginFigure(a, true, true);
        g.LineTo(b, true, false); g.LineTo(c, true, false); g.LineTo(d, true, false);
    }

    private void Face(DrawingContext dc, Brush fill, Pen? pen, V3 a, V3 b, V3 c, V3 d)
    {
        var g = new StreamGeometry();
        using (var x = g.Open()) Quad(x, Project(a), Project(b), Project(c), Project(d));
        g.Freeze();
        dc.DrawGeometry(fill, pen, g);
    }

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = ActualHeight;
        if (w < 200 || h < 120 || _parts.Count == 0) return;
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, w, h)); // so the empty area can be dragged too
        _yaw = -0.5 + _drag + (SystemParameters.ClientAreaAnimation ? 0.1 * Math.Sin(_t * 0.35) : 0);
        _cos = Math.Cos(_yaw); _sin = Math.Sin(_yaw);
        _scale = Math.Min(w / 46, h / 23); _cx = w / 2; _cy = h / 2 + _scale * 1.2;

        for (int i = -4; i <= 4; i++)
        {
            dc.DrawLine(Grid, Project(new(i * 5, -0.6, -20)), Project(new(i * 5, -0.6, 20)));
            dc.DrawLine(Grid, Project(new(-20, -0.6, i * 5)), Project(new(20, -0.6, i * 5)));
        }
        Box(dc, new Part(new(-HalfW, -0.3, -HalfD), new(HalfW, 0, HalfD), 0, false, 0.2, 0), BoardB);
        for (int i = 0; i < 14; i++) // decorative traces
        {
            double x = -10 + i * 1.5;
            dc.DrawLine(Trace, Project(new(x, 0, -12.4 + i % 3)), Project(new(x, 0, 12.4 - i % 4 * 1.5)));
        }
        foreach (var (from, to, speed) in _links)
        {
            Point a = Project(from), b = Project(to);
            dc.DrawLine(speed > 0 ? Edges[2] : Trace, a, b);
            for (int i = 0; speed > 0 && i < 5; i++)
            {
                double f = (_t * speed * 0.5 + i / 5.0) % 1;
                var p = new Point(a.X + (b.X - a.X) * f, a.Y + (b.Y - a.Y) * f);
                dc.DrawEllipse(Pal.Halo, null, p, 9, 9);
                dc.DrawEllipse(LitB, null, p, 1.8, 1.8);
            }
        }
        foreach (var p in _parts.OrderBy(Depth)) Box(dc, p, TopB);
        Labels(dc, w, h);
    }

    private void Box(DrawingContext dc, Part p, Brush top)
    {
        var (a, b) = (p.Min, p.Max);
        var pen = Edges[(int)Math.Round(Math.Clamp(p.Glow, 0, 1) * (Edges.Length - 1))];
        double side = _sin < 0 ? b.X : a.X; // the side that faces the viewer
        Face(dc, SideB, pen, new(side, a.Y, a.Z), new(side, b.Y, a.Z), new(side, b.Y, b.Z), new(side, a.Y, b.Z));
        Face(dc, FrontB, pen, new(a.X, a.Y, b.Z), new(b.X, a.Y, b.Z), new(b.X, b.Y, b.Z), new(a.X, b.Y, b.Z));
        Face(dc, top, pen, new(a.X, b.Y, a.Z), new(b.X, b.Y, a.Z), new(b.X, b.Y, b.Z), new(a.X, b.Y, b.Z));
        if (p.Cells < 5) return;

        var on = new StreamGeometry(); var off = new StreamGeometry(); var onTop = new StreamGeometry();
        using (var gOn = on.Open()) using (var gOff = off.Open()) using (var gTop = onTop.Open())
        {
            int lit = (int)Math.Ceiling(p.Fill * p.Cells - 0.01);
            if (p.FillUp) // memory module: fills like a tank, on the wide side
                for (int i = 0; i < p.Cells; i++)
                {
                    double y0 = a.Y + 0.15 + (b.Y - a.Y - 0.3) * i / p.Cells, y1 = y0 + (b.Y - a.Y - 0.3) / p.Cells * 0.6;
                    Quad(i < lit ? gOn : gOff, Project(new(side, y0, a.Z + 0.3)), Project(new(side, y1, a.Z + 0.3)), Project(new(side, y1, b.Z - 0.3)), Project(new(side, y0, b.Z - 0.3)));
                }
            else if (b.X - a.X > 10) // graphics card: video memory along the front edge
                for (int i = 0; i < p.Cells; i++)
                {
                    double cw = (b.X - a.X - 0.6) / p.Cells, x0 = a.X + 0.3 + cw * i, x1 = x0 + cw * 0.62;
                    Quad(i < lit ? gOn : gOff, Project(new(x0, a.Y + 0.7, b.Z)), Project(new(x1, a.Y + 0.7, b.Z)), Project(new(x1, b.Y - 0.5, b.Z)), Project(new(x0, b.Y - 0.5, b.Z)));
                    if (i < lit) Quad(gTop, Project(new(x0, b.Y, a.Z + 0.2)), Project(new(x1, b.Y, a.Z + 0.2)), Project(new(x1, b.Y, b.Z - 0.2)), Project(new(x0, b.Y, b.Z - 0.2)));
                }
            else // processor: one cell per core, as many lit as the load
            {
                int cols = (int)Math.Ceiling(Math.Sqrt(p.Cells)), rows = (p.Cells + cols - 1) / cols;
                double cw = (b.X - a.X - 0.8) / cols, cd = (b.Z - a.Z - 0.8) / rows;
                for (int i = 0; i < p.Cells; i++)
                {
                    double x0 = a.X + 0.4 + i % cols * cw, z0 = a.Z + 0.4 + i / cols * cd;
                    Quad(i < lit ? gOn : gOff, Project(new(x0, b.Y, z0)), Project(new(x0 + cw * 0.75, b.Y, z0)), Project(new(x0 + cw * 0.75, b.Y, z0 + cd * 0.75)), Project(new(x0, b.Y, z0 + cd * 0.75)));
                }
            }
        }
        on.Freeze(); off.Freeze(); onTop.Freeze();
        dc.DrawGeometry(OffB, null, off);
        dc.DrawGeometry(LitTopB, null, onTop);
        dc.DrawGeometry(LitB, null, on);
    }

    private void Labels(DrawingContext dc, double w, double h)
    {
        foreach (bool right in new[] { false, true })
        {
            var rows = _callouts.Where(c => c.Right == right).OrderBy(c => Project(c.At).Y).ToArray();
            double gap = Math.Min(56, (h - 16) / Math.Max(rows.Length, 1)), y = Math.Max(8, (h - gap * rows.Length) / 2);
            foreach (var c in rows)
            {
                var t = _title.Get(c.Title, _dip); var d = _detail.Get(c.Detail, _dip);
                double tw = Math.Max(t.Width, d.Width), x = right ? w - 16 - tw : 16, ly = Math.Round(y + 16) + 0.5;
                var anchor = Project(c.At);
                double start = right ? x - 8 : x + tw + 8, elbow = right ? start - 18 : start + 18;
                dc.DrawLine(Leader, new Point(start, ly), new Point(elbow, ly));
                dc.DrawLine(Leader, new Point(elbow, ly), anchor);
                dc.DrawEllipse(LitB, null, anchor, 2.2, 2.2);
                dc.DrawText(t, new Point(x, y)); dc.DrawText(d, new Point(x, y + 16));
                y += gap;
            }
        }
    }
}
