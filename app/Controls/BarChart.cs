using System.Windows;
using System.Windows.Input;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>Static bar chart (tok/s per request, oldest left). Redraws only when data or hover changes.</summary>
public sealed class BarChart : FrameworkElement
{
    private double[] _v = Array.Empty<double>();
    private string[] _tips = Array.Empty<string>();
    private double _avg;
    private int _hover = -1;
    private double _dip = 1;
    private static readonly Pen BarPen = Pal.P(Pal.C("#9A9A9A"), 1), BestPen = Pal.P(Pal.C("#FFFFFF"), 1);
    private static readonly Pen AvgPen = Pal.P(Pal.C("#D0D0D0"), 1, Pal.DashKind.Dash);
    private static readonly TextCache Axis = new(Pal.Mono, 10, Pal.DimB);
    private static readonly TextCache Tip = new(Pal.Mono, 11, Pal.TextB);
    private static readonly TextCache AvgText = new(Pal.MonoBold, 10, Pal.BlackB);

    public BarChart() { Loaded += (_, _) => _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip; }

    public void SetData(double[] values, string[] tips, double avg) { _v = values; _tips = tips; _avg = avg; InvalidateVisual(); }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        int idx = Index(e.GetPosition(this).X);
        if (idx != _hover) { _hover = idx; InvalidateVisual(); }
    }
    protected override void OnMouseLeave(MouseEventArgs e) { _hover = -1; InvalidateVisual(); }

    private Rect Plot => new(34, 8, Math.Max(1, ActualWidth - 42), Math.Max(1, ActualHeight - 16));
    private int Index(double x)
    {
        var p = Plot;
        if (_v.Length == 0 || x < p.Left || x > p.Right) return -1;
        return Math.Clamp((int)((x - p.Left) / p.Width * _v.Length), 0, _v.Length - 1);
    }

    protected override void OnRender(DrawingContext dc)
    {
        dc.DrawRectangle(Brushes.Transparent, null, new Rect(0, 0, ActualWidth, ActualHeight));
        var p = Plot;
        double max = LiveChart.NiceCeil(Math.Max(1, _v.DefaultIfEmpty(0).Max() * 1.1));
        double step = LiveChart.NiceStep(max / 4);
        for (double v = 0; v <= max + 1e-9; v += step)
        {
            double y = Math.Round(p.Bottom - v / max * p.Height) + 0.5;
            dc.DrawLine(v == 0 ? Pal.AxisPen : Pal.GridPen, new Point(p.Left, y), new Point(p.Right, y));
            var ft = Axis.Get(Fmt.Num(v, 0), _dip);
            dc.DrawText(ft, new Point(p.Left - 8 - ft.Width, y - ft.Height / 2));
        }
        if (_v.Length == 0) return;
        double slot = p.Width / _v.Length, bw = Math.Max(2, Math.Min(28, slot * 0.62));
        int best = Array.IndexOf(_v, _v.Max());
        for (int i = 0; i < _v.Length; i++)
        {
            double bh = Math.Max(1, _v[i] / max * p.Height);
            var r = new Rect(Math.Round(p.Left + slot * i + (slot - bw) / 2) + 0.5, Math.Round(p.Bottom - bh) + 0.5, Math.Round(bw) - 1, Math.Max(1, Math.Round(bh) - 1));
            if (i == _hover) dc.DrawRectangle(Pal.WhiteB, null, r);
            else if (i == best) { dc.DrawRectangle(Pal.ScanB, BestPen, r); dc.DrawRectangle(Pal.WhiteB, null, new Rect(r.Left, r.Top, r.Width, 2)); }
            else { dc.DrawRectangle(Pal.ScanB, BarPen, r); }
        }
        if (_avg > 0)
        {
            double y = Math.Round(p.Bottom - _avg / max * p.Height) + 0.5;
            dc.DrawLine(AvgPen, new Point(p.Left, y), new Point(p.Right, y));
            var ft = AvgText.Get("AVG " + Fmt.Num(_avg, 1), _dip);
            var bg = new Rect(p.Right - ft.Width - 8, y - ft.Height - 2, ft.Width + 6, ft.Height);
            dc.DrawRectangle(Pal.WhiteB, null, bg);
            dc.DrawText(ft, new Point(bg.Left + 3, bg.Top));
        }
        if (_hover >= 0 && _hover < _tips.Length)
        {
            var ft = Tip.Get(_tips[_hover], _dip);
            double x = p.Left + slot * (_hover + 0.5) - ft.Width / 2 - 8;
            x = Math.Clamp(x, 0, ActualWidth - ft.Width - 16);
            var card = new Rect(Math.Round(x) + 0.5, p.Top + 0.5, Math.Ceiling(ft.Width) + 16, Math.Ceiling(ft.Height) + 10);
            dc.DrawRectangle(Pal.CardB, Pal.CardPen, card);
            dc.DrawText(ft, new Point(card.Left + 8, card.Top + 5));
        }
    }
}
