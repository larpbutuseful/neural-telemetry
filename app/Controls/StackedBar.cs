using System.Windows;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>Horizontal segmented meter (e.g. model VRAM / other / free). Segment values ease toward targets;
/// thin black gaps cut the bar into LED-like cells.</summary>
public sealed class StackedBar : FrameworkElement, ILive
{
    private Brush[] _brushes = { Pal.WhiteB, Pal.HatchB };
    private double[] _target = new double[2];
    private Spring[] _s = new Spring[2];
    private Spring _total;

    public double Total { get; set; } = 1;
    public double BarHeight { get; set; } = 8;
    /// <summary>Cell pitch in DIPs (0 = continuous bar).</summary>
    public double Cell { get; set; } = 4;

    /// <summary>Segment colors, left to right (solid). Space after the last segment is the free track.</summary>
    public void SetColors(params Color[] colors) => SetBrushes(colors.Select(c => (Brush)Pal.B(c)).ToArray());

    /// <summary>Segment brushes, left to right (e.g. solid white, then hatched grey).</summary>
    public void SetBrushes(params Brush[] brushes)
    {
        _brushes = brushes;
        _target = new double[brushes.Length];
        _s = new Spring[brushes.Length];
        InvalidateVisual();
    }

    public void Set(int index, double value) { if (index < _target.Length) _target[index] = value > 0 ? value : 0; } // NaN (no sensor) draws nothing

    public void Tick(double now, double dt)
    {
        double eps = Math.Max(Total, 1e-6) * 1e-4;
        bool moving = !_total.Settled(Total, eps);
        _total.Step(Total > 0 ? Total : 1, dt, 9);
        for (int i = 0; i < _s.Length; i++)
        {
            if (!_s[i].Init || !_s[i].Settled(_target[i], eps)) moving = true;
            _s[i].Step(_target[i], dt, 9);
        }
        if (moving) InvalidateVisual();
    }

    protected override Size MeasureOverride(Size availableSize) => new(0, BarHeight);

    protected override void OnRender(DrawingContext dc)
    {
        double w = ActualWidth, h = Math.Min(ActualHeight, BarHeight);
        if (w < 4) return;
        double y = Math.Round((ActualHeight - h) / 2);
        dc.DrawRectangle(Pal.FreeB, null, new Rect(0, y, w, h));
        double total = Math.Max(_total.X, 1e-6), x = 0;
        for (int i = 0; i < _s.Length; i++)
        {
            double sw = Math.Clamp(_s[i].X / total, 0, 1) * w;
            if (x + sw > w) sw = w - x;
            if (sw > 0.3) dc.DrawRectangle(_brushes[i], null, new Rect(x, y, sw, h));
            x += sw;
        }
        if (Cell >= 2)
            for (double gx = Cell - 1; gx < w; gx += Cell) dc.DrawRectangle(Pal.BlackB, null, new Rect(Math.Round(gx), y, 1, h));
    }
}
