using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>HUD frame: black panel, 1 px grey border, bright corner brackets, inverted chip title (white box, black text),
/// optional dim meta text top-right and a tick ruler along the right edge. Drawn once per layout/title change.</summary>
public sealed class HudPanel : Decorator
{
    public const double HeaderH = 22;

    public static readonly DependencyProperty TitleProperty = DependencyProperty.Register(nameof(Title), typeof(string), typeof(HudPanel),
        new FrameworkPropertyMetadata("", FrameworkPropertyMetadataOptions.AffectsRender | FrameworkPropertyMetadataOptions.AffectsMeasure));
    public static readonly DependencyProperty MetaProperty = DependencyProperty.Register(nameof(Meta), typeof(string), typeof(HudPanel),
        new FrameworkPropertyMetadata("", FrameworkPropertyMetadataOptions.AffectsRender));
    public static readonly DependencyProperty PaddingProperty = DependencyProperty.Register(nameof(Padding), typeof(Thickness), typeof(HudPanel),
        new FrameworkPropertyMetadata(new Thickness(12, 8, 12, 10), FrameworkPropertyMetadataOptions.AffectsMeasure));
    public static readonly DependencyProperty BackgroundProperty = DependencyProperty.Register(nameof(Background), typeof(Brush), typeof(HudPanel),
        new FrameworkPropertyMetadata(Pal.PanelB, FrameworkPropertyMetadataOptions.AffectsRender));
    public static readonly DependencyProperty RulerProperty = DependencyProperty.Register(nameof(Ruler), typeof(bool), typeof(HudPanel),
        new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender));
    public static readonly DependencyProperty ActiveProperty = DependencyProperty.Register(nameof(Active), typeof(bool), typeof(HudPanel),
        new FrameworkPropertyMetadata(false, FrameworkPropertyMetadataOptions.AffectsRender));

    public string Title { get => (string)GetValue(TitleProperty); set => SetValue(TitleProperty, value); }
    public string Meta { get => (string)GetValue(MetaProperty); set => SetValue(MetaProperty, value); }
    public Thickness Padding { get => (Thickness)GetValue(PaddingProperty); set => SetValue(PaddingProperty, value); }
    public Brush Background { get => (Brush)GetValue(BackgroundProperty); set => SetValue(BackgroundProperty, value); }
    public bool Ruler { get => (bool)GetValue(RulerProperty); set => SetValue(RulerProperty, value); }
    /// <summary>Brighter border (e.g. while generating).</summary>
    public bool Active { get => (bool)GetValue(ActiveProperty); set => SetValue(ActiveProperty, value); }

    private static readonly TextCache TitleText = new(Pal.MonoBold, 10.5, Pal.BlackB);
    private static readonly TextCache MetaText = new(Pal.Mono, 10, Pal.DimB);
    private static readonly Pen ActivePen = Pal.P(Pal.C("#6A6A6A"), 1);
    private static readonly Pen RulerMajor = Pal.P(Pal.C("#5A5A5A"), 1);

    private double Head => string.IsNullOrEmpty(Title) ? 0 : HeaderH;

    // Chrome lives in its own visual so it can be bitmap-cached: panels whose content animates every frame (charts, the
    // signal field) would otherwise make the render thread redraw their border, brackets and title text every frame.
    private readonly DrawingVisual _chrome = new();
    private bool _chromeAdded;

    protected override int VisualChildrenCount => (Child != null ? 1 : 0) + (_chromeAdded ? 1 : 0);
    protected override Visual GetVisualChild(int index)
    {
        if (_chromeAdded) { if (index == 0) return _chrome; index--; }
        return index == 0 && Child != null ? Child : throw new ArgumentOutOfRangeException(nameof(index));
    }

    protected override Size MeasureOverride(Size constraint)
    {
        var p = Padding;
        double extraW = p.Left + p.Right, extraH = p.Top + p.Bottom + Head;
        if (Child == null) return new Size(extraW, extraH);
        Child.Measure(new Size(Math.Max(0, constraint.Width - extraW), Math.Max(0, constraint.Height - extraH)));
        return new Size(Child.DesiredSize.Width + extraW, Child.DesiredSize.Height + extraH);
    }

    protected override Size ArrangeOverride(Size arrangeSize)
    {
        var p = Padding;
        Child?.Arrange(new Rect(p.Left, p.Top + Head, Math.Max(0, arrangeSize.Width - p.Left - p.Right), Math.Max(0, arrangeSize.Height - p.Top - p.Bottom - Head)));
        return arrangeSize;
    }

    protected override void OnRender(DrawingContext _)
    {
        if (!_chromeAdded)
        {
            _chromeAdded = true;
            AddVisualChild(_chrome);
            if (CacheMode == null) _chrome.CacheMode = new BitmapCache { SnapsToDevicePixels = true };
        }
        using var dc = _chrome.RenderOpen();
        double w = ActualWidth, h = ActualHeight;
        if (w < 8 || h < 8) return;
        double dip = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        dc.DrawRectangle(Background, null, new Rect(0, 0, w, h));
        dc.DrawRectangle(null, Active ? ActivePen : Pal.BorderPen, new Rect(0.5, 0.5, w - 1, h - 1));

        // corner brackets
        const double L = 9;
        var bp = Pal.BracketPen;
        double r = w - 0.5, b = h - 0.5;
        dc.DrawLine(bp, new Point(0, 0.5), new Point(L, 0.5)); dc.DrawLine(bp, new Point(0.5, 0), new Point(0.5, L));
        dc.DrawLine(bp, new Point(w - L, 0.5), new Point(w, 0.5)); dc.DrawLine(bp, new Point(r, 0), new Point(r, L));
        dc.DrawLine(bp, new Point(0, b), new Point(L, b)); dc.DrawLine(bp, new Point(0.5, h - L), new Point(0.5, h));
        dc.DrawLine(bp, new Point(w - L, b), new Point(w, b)); dc.DrawLine(bp, new Point(r, h - L), new Point(r, h));

        if (!string.IsNullOrEmpty(Title))
        {
            var ft = TitleText.Get(Title, dip);
            dc.DrawRectangle(Pal.WhiteB, null, new Rect(0, 0, Math.Ceiling(ft.Width) + 12, 17));
            dc.DrawText(ft, new Point(6, 8.5 - ft.Height / 2));
        }
        if (!string.IsNullOrEmpty(Meta))
        {
            var ft = MetaText.Get(Meta, dip);
            dc.DrawText(ft, new Point(w - 12 - ft.Width, 8.5 - ft.Height / 2));
        }
        if (Ruler)
        {
            int i = 0;
            for (double y = Head + 8; y < h - 8; y += 6, i++)
            {
                double yy = Math.Round(y) + 0.5;
                bool major = i % 5 == 0;
                dc.DrawLine(major ? RulerMajor : Pal.TickPen, new Point(w - 1 - (major ? 6 : 3), yy), new Point(w - 1, yy));
            }
        }
    }
}
