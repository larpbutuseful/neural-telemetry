using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls;

/// <summary>What the assistant has to say right now: a small core that turns faster while a model writes, and a line that types itself.</summary>
public sealed class AssistantBar : DockPanel, ILive
{
    private const double CharsPerSecond = 90;

    private readonly TextBlock _head = new() { FontSize = 13, FontWeight = FontWeights.Bold, Foreground = Pal.WhiteB, TextTrimming = TextTrimming.CharacterEllipsis };
    private readonly TextBlock _detail = new() { FontSize = 11, Foreground = Pal.MutedB, TextTrimming = TextTrimming.CharacterEllipsis, Margin = new Thickness(0, 1, 0, 0) };
    private readonly Orb _core = new() { Width = 34, Height = 34, Margin = new Thickness(2, 0, 12, 0) };
    private string _headline = "", _more = "";
    private double _typed;

    public AssistantBar()
    {
        Visibility = Visibility.Collapsed;
        var lines = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
        lines.Children.Add(_head); lines.Children.Add(_detail);
        SetDock(_core, Dock.Left);
        Children.Add(_core); Children.Add(lines);
        AutomationProperties.SetLiveSetting(_head, AutomationLiveSetting.Polite);
    }

    public void Say(AssistantLine line)
    {
        Visibility = line.Headline.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        _core.Brush = Pal.LevelBrush(line.Level);
        if (line.Headline != _headline) _typed = 0;
        else if (_typed >= _headline.Length + _more.Length) _typed = line.Headline.Length + line.Detail.Length; // only a figure moved: do not type it again
        if (line.Headline == _headline && line.Detail == _more) return;
        _headline = line.Headline; _more = line.Detail;
        ToolTip = _more;
        AutomationProperties.SetName(_head, _headline + ". " + _more);
        Show();
    }

    private void Show()
    {
        int n = Math.Min((int)_typed, _headline.Length + _more.Length);
        _head.Text = _headline[..Math.Min(n, _headline.Length)];
        _detail.Text = _more[..Math.Max(0, n - _headline.Length)];
    }

    public void Tick(double now, double dt)
    {
        _core.Tick(now, dt);
        if (_typed >= _headline.Length + _more.Length) return;
        _typed = Live.Smooth ? _typed + dt * CharsPerSecond : double.MaxValue;
        Show();
    }

    private sealed class Orb : FrameworkElement
    {
        private static readonly double[] Radii = [15, 11, 7], Speeds = [40, -75, 130], Sweeps = [250, 190, 120];
        public Brush Brush { get; set; } = Pal.WhiteB;
        private double _angle, _speed = 1, _next;

        public void Tick(double now, double dt)
        {
            double busy = Live.Hub.LiveGen != null ? 4 : 1;
            _speed = Live.Ease(_speed, busy, dt, 3);
            _angle += dt * _speed;
            if (!Live.Smooth || now < _next) return;
            _next = now + 1 / 30.0;
            InvalidateVisual();
        }

        protected override void OnRender(DrawingContext dc)
        {
            var c = new Point(ActualWidth / 2, ActualHeight / 2);
            for (int i = 0; i < Radii.Length; i++)
            {
                double from = _angle * Speeds[i] * Math.PI / 180, to = from + Sweeps[i] * Math.PI / 180, r = Radii[i];
                var g = new StreamGeometry();
                using (var ctx = g.Open())
                {
                    ctx.BeginFigure(new Point(c.X + r * Math.Cos(from), c.Y + r * Math.Sin(from)), false, false);
                    ctx.ArcTo(new Point(c.X + r * Math.Cos(to), c.Y + r * Math.Sin(to)), new Size(r, r), 0, Sweeps[i] > 180, SweepDirection.Clockwise, true, false);
                }
                g.Freeze();
                dc.DrawGeometry(null, new Pen(i == 0 ? Pal.DimB : Pal.WhiteB, i == 2 ? 2 : 1), g);
            }
            double p = 2.4 + 0.8 * Math.Sin(_angle * 4);
            dc.DrawEllipse(Brush, null, c, p, p);
        }
    }
}
