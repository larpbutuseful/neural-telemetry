using System.Windows;
using System.Windows.Media;

namespace NeuralTelemetry.Controls;

/// <summary>Monospace readout with a drawn white bloom (no Effects). Re-renders only when the text changes.</summary>
public sealed class GlowText : FrameworkElement
{
    private string _text = "";
    private FormattedText? _ft;
    private Drawing? _glowFt;
    private double _fontSize = 48, _dip = 1;

    public GlowText() { Loaded += (_, _) => { _dip = VisualTreeHelper.GetDpi(this).PixelsPerDip; _ft = null; InvalidateVisual(); }; }

    public string Text
    {
        get => _text;
        set
        {
            if (value == _text) return;
            bool resize = value.Length != _text.Length; // monospace: width only depends on length
            _text = value; _ft = null; _glowFt = null;
            if (resize) InvalidateMeasure();
            InvalidateVisual();
        }
    }
    public double FontSize { get => _fontSize; set { _fontSize = value; _ft = null; _glowFt = null; InvalidateMeasure(); InvalidateVisual(); } }
    private Brush _fg = Pal.WhiteB;
    private double _glow = 1;
    public Brush Foreground { get => _fg; set { if (ReferenceEquals(value, _fg)) return; _fg = value; _ft = null; InvalidateVisual(); } }
    public double Glow { get => _glow; set { if (value == _glow) return; _glow = value; _glowFt = null; InvalidateVisual(); } }

    private FormattedText Ft => _ft ??= new FormattedText(_text.Length == 0 ? " " : _text, Fmt.Inv, FlowDirection.LeftToRight, Pal.MonoBold, _fontSize, Foreground, _dip);

    protected override Size MeasureOverride(Size availableSize) => new(Math.Ceiling(Ft.WidthIncludingTrailingWhitespace) + 8, Math.Ceiling(Ft.Height));

    protected override void OnRender(DrawingContext dc)
    {
        if (_text.Length == 0) return;
        if (_glow > 0) _glowFt ??= Pal.GlowDrawing(new FormattedText(_text, Fmt.Inv, FlowDirection.LeftToRight, Pal.MonoBold, _fontSize, Pal.GlowBrush(_glow), _dip));
        Pal.DrawGlowText(dc, Ft, _glow > 0 ? _glowFt : null, new Point(4, 0));
    }
}
