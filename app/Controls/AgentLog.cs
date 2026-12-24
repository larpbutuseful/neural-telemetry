using System.Windows;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>Terminal-style event tail ("agent.log"): newest line at the bottom, smooth scroll-in, blinking cursor.
/// Text is laid out once per entry; per frame only a transform and the cursor opacity can change.</summary>
public sealed class AgentLog : FrameworkElement, ILive
{
    private const double LineH = 15, TimeW = 62, TagW = 44;
    private const int Max = 160;

    private sealed class Entry
    {
        public required FormattedText Time, Tag, Text;
        public FormattedText? TagInv;
        public bool Hi;
    }

    private readonly List<Entry> _items = new();
    private readonly DrawingVisual _lines = new(), _cursor = new(), _prompt = new();
    private readonly ContainerVisual _linesHost = new();
    private FormattedText? _promptText;
    private readonly TranslateTransform _scroll = new();
    private readonly VisualCollection _kids;
    private double _dip = 1, _blink, _w;
    private bool _dirty;

    private static readonly Brush TimeB = Pal.DimB, TagB = Pal.WhiteB, TextB = Pal.B(Pal.C("#9C9C9C")), HiB = Pal.WhiteB;
    private static readonly Pen SepPen = Pal.P(Pal.C("#141414"), 1);

    public int Count { get; private set; }

    public AgentLog()
    {
        _lines.Transform = _scroll;
        _linesHost.Children.Add(_lines);
        _kids = new VisualCollection(this) { _linesHost, _prompt, _cursor };
        ClipToBounds = true;
        Loaded += (_, _) => { _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip; };
    }

    protected override int VisualChildrenCount => _kids.Count;
    protected override Visual GetVisualChild(int index) => _kids[index];

    public void Add(string tag, string text, bool hi = false, DateTime? at = null)
    {
        var e = new Entry
        {
            Time = Ft(Fmt.Time(at ?? DateTime.Now), TimeB, false),
            Tag = Ft(tag, TagB, true),
            Text = Ft(text, hi ? HiB : TextB, false),
            Hi = hi,
        };
        if (hi) e.TagInv = Ft(tag, Pal.BlackB, true);
        e.Text.MaxTextWidth = Math.Max(10, _w - TimeW - TagW);
        e.Text.Trimming = TextTrimming.CharacterEllipsis;
        e.Text.MaxLineCount = 1;
        _items.Add(e);
        if (_items.Count > Max) _items.RemoveAt(0);
        Count++;
        _dirty = true;
        if (IsLoaded) _scroll.Y = Math.Min(_scroll.Y + LineH, LineH * 4);
    }

    private FormattedText Ft(string s, Brush b, bool bold) =>
        new(s, Fmt.Inv, FlowDirection.LeftToRight, bold ? Pal.MonoBold : Pal.Mono, 11, b, _dip);

    protected override void OnRenderSizeChanged(SizeChangedInfo info)
    {
        base.OnRenderSizeChanged(info);
        _w = ActualWidth;
        foreach (var e in _items) e.Text.MaxTextWidth = Math.Max(10, _w - TimeW - TagW);
        _dirty = true;
        Redraw();
    }

    protected override void OnRender(DrawingContext dc) => dc.DrawRectangle(Brushes.Transparent, null, new Rect(RenderSize));

    public void Tick(double now, double dt)
    {
        if (_dirty) Redraw();
        if (Math.Abs(_scroll.Y) > 0.05) _scroll.Y = Live.Ease(_scroll.Y, 0, dt, 12) is var y && Math.Abs(y) < 0.05 ? 0 : y;
        _blink += dt;
        double op = (_blink % 1.0) < 0.55 ? 1 : 0;
        if (_cursor.Opacity != op) _cursor.Opacity = op;
    }

    private void Redraw()
    {
        _dirty = false;
        double h = ActualHeight;
        if (h < LineH) return;
        double y = h - LineH * 2; // bottom row is the prompt
        using (var dc = _lines.RenderOpen())
        {
            for (int i = _items.Count - 1; i >= 0 && y > -LineH * 5; i--, y -= LineH)
            {
                var e = _items[i];
                dc.DrawText(e.Time, new Point(0, y + 1));
                if (e.Hi)
                {
                    dc.DrawRectangle(Pal.WhiteB, null, new Rect(TimeW - 4, y + 1, TagW - 6, LineH - 2));
                    dc.DrawText(e.TagInv!, new Point(TimeW, y + 1));
                }
                else dc.DrawText(e.Tag, new Point(TimeW, y + 1));
                dc.DrawText(e.Text, new Point(TimeW + TagW, y + 1));
                dc.DrawLine(SepPen, new Point(0, y + LineH - 0.5), new Point(ActualWidth, y + LineH - 0.5));
            }
        }
        double py = h - LineH;
        var clip = new RectangleGeometry(new Rect(0, 0, ActualWidth, py));
        clip.Freeze();
        _linesHost.Clip = clip;
        _promptText ??= Ft("agent@neural:~$ tail -f events", Pal.DimB, false);
        using (var dc = _prompt.RenderOpen()) dc.DrawText(_promptText, new Point(0, py + 1));
        using (var dc = _cursor.RenderOpen())
            dc.DrawRectangle(Pal.WhiteB, null, new Rect(Math.Ceiling(_promptText.WidthIncludingTrailingWhitespace) + 5, py + 2, 7, LineH - 4));
    }
}
