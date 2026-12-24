using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace NeuralTelemetry.Controls.Neural;

public enum LabelKind { Tag, Card, Dim }

/// <summary>A crisp vector label placed by a scene, in surface pixels. Tag = filled chip, Card = bordered box with a second line, Dim = plain text.</summary>
public readonly record struct SceneLabel(float X, float Y, string Text, string Sub, LabelKind Kind, Vector4 Color);

/// <summary>
/// Additive colour canvas in linear light, drawn by one worker thread: anti-aliased lines, soft dots, point splats and glyphs,
/// then bloom, exposure and sRGB encoding. Colours are linear RGB multiplied by brightness (see <see cref="Rgb"/>); values above 1 glow.
/// </summary>
public sealed class Surface
{
    private const int LutN = 4096;
    private const float LutScale = 1024f; // the LUT is indexed by sqrt(v): fine steps in the dark tail, no banding
    private static readonly byte[] Lut = BuildLut();
    private static readonly ParallelOptions Par = new() { MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount / 3, 1, 4) };

    private readonly int _aw, _ah;
    private readonly Vector4[] _acc, _h, _q, _tmp;

    /// <summary>Size in pixels.</summary>
    public int W { get; }
    public int H { get; }
    /// <summary>Scale factor: 1 at 360 px tall. Multiply line widths, dot radii and margins by it.</summary>
    public float K { get; }
    public uint[] Px { get; }
    public List<SceneLabel> Labels { get; private set; } = new();

    public Surface(int w, int h)
    {
        W = w; H = h;
        _aw = (w + 3) & ~3; _ah = (h + 3) & ~3; // padded so the bloom pyramid halves exactly
        K = Math.Clamp(MathF.Min(h / 360f, w / 560f), 0.4f, 2.4f);
        _acc = new Vector4[_aw * _ah];
        _h = new Vector4[_aw * _ah / 4];
        _q = new Vector4[_aw * _ah / 16];
        _tmp = new Vector4[_aw * _ah / 4];
        Px = new uint[w * h];
    }

    /// <summary>sRGB hex (0xRRGGBB) to linear colour, scaled by <paramref name="lum"/>.</summary>
    public static Vector4 Rgb(uint hex, float lum = 1)
    {
        static float L(uint b) { float c = b / 255f; return c <= 0.04045f ? c / 12.92f : MathF.Pow((c + 0.055f) / 1.055f, 2.4f); }
        return new Vector4(L(hex >> 16 & 255), L(hex >> 8 & 255), L(hex & 255), 0) * lum;
    }

    public void Begin() { Array.Clear(_acc); Labels = new List<SceneLabel>(); }

    public void Label(float x, float y, string text, Vector4 color, LabelKind kind = LabelKind.Tag, string sub = "") => Labels.Add(new SceneLabel(x, y, text, sub, kind, color));

    // ---------- primitives ----------
    public void Line(float x0, float y0, float x1, float y1, Vector4 c, float hw = 0.5f) => Line(x0, y0, x1, y1, c, c, hw);

    /// <summary>Anti-aliased segment with a colour gradient. <paramref name="hw"/> = half width in pixels. Joints of a polyline are not counted twice.</summary>
    public void Line(float x0, float y0, float x1, float y1, Vector4 c0, Vector4 c1, float hw = 0.5f)
    {
        float dx = x1 - x0, dy = y1 - y0;
        if (!float.IsFinite(x0 + y0 + dx + dy)) return;
        bool steep = MathF.Abs(dy) > MathF.Abs(dx);
        if (steep) { (x0, y0) = (y0, x0); (x1, y1) = (y1, x1); (dx, dy) = (dy, dx); }
        if (dx < 0) { (x0, x1) = (x1, x0); (y0, y1) = (y1, y0); (c0, c1) = (c1, c0); dx = -dx; dy = -dy; }
        if (dx < 1e-4f) return;
        float m = dy / dx, h = hw * MathF.Sqrt(1 + m * m), inv = 1 / dx;
        int majLen = steep ? H : W, minLen = steep ? W : H;
        int a0 = (int)MathF.Ceiling(Math.Clamp(x0 - 0.5f, 0, majLen)), a1 = (int)MathF.Ceiling(Math.Clamp(x1 - 0.5f, 0, majLen));
        var acc = _acc;
        int aw = _aw;
        for (int a = a0; a < a1; a++)
        {
            float t = a + 0.5f - x0, c = y0 + t * m, lo = c - h, hi = c + h;
            if (hi <= 0 || lo >= minLen) continue;
            var col = Vector4.Lerp(c0, c1, t * inv);
            int p0 = Math.Max(0, (int)lo), p1 = Math.Min(minLen - 1, (int)hi);
            for (int p = p0; p <= p1; p++)
            {
                float cov = MathF.Min(p + 1, hi) - MathF.Max(p, lo);
                if (cov > 0) acc[steep ? a * aw + p : p * aw + a] += col * cov;
            }
        }
    }

    /// <summary>Cubic bezier as <paramref name="n"/> segments with a colour gradient.</summary>
    public void Curve(Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3, Vector4 c0, Vector4 c1, float hw = 0.5f, int n = 20)
    {
        var a = p0;
        var ca = c0;
        for (int i = 1; i <= n; i++)
        {
            float u = i / (float)n;
            var b = Bezier(p0, p1, p2, p3, u);
            var cb = Vector4.Lerp(c0, c1, u);
            Line(a.X, a.Y, b.X, b.Y, ca, cb, hw);
            a = b; ca = cb;
        }
    }

    public static Vector2 Bezier(Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3, float u)
    {
        float v = 1 - u;
        return p0 * (v * v * v) + p1 * (3 * v * v * u) + p2 * (3 * v * u * u) + p3 * (u * u * u);
    }

    /// <summary>One point, spread over 4 pixels. The cheapest primitive: tens of thousands per frame are fine.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Splat(float x, float y, Vector4 c)
    {
        x -= 0.5f; y -= 0.5f;
        if (!(x >= 0 && y >= 0 && x < W - 1 && y < H - 1)) return; // also rejects NaN
        int ix = (int)x, iy = (int)y, i = iy * _aw + ix;
        float fx = x - ix, fy = y - iy;
        var acc = _acc;
        acc[i] += c * ((1 - fx) * (1 - fy));
        acc[i + 1] += c * (fx * (1 - fy));
        acc[i + _aw] += c * ((1 - fx) * fy);
        acc[i + _aw + 1] += c * (fx * fy);
    }

    /// <summary>Soft disc, (1-d²/r²)² falloff.</summary>
    public void Dot(float cx, float cy, Vector4 c, float r)
    {
        if (!(r > 0.3f) || !float.IsFinite(cx + cy) || cx + r < 0 || cy + r < 0 || cx - r > W || cy - r > H) return;
        int x0 = Math.Max(0, (int)(cx - r)), x1 = Math.Min(W - 1, (int)(cx + r) + 1), y0 = Math.Max(0, (int)(cy - r)), y1 = Math.Min(H - 1, (int)(cy + r) + 1);
        float inv2 = 1 / (r * r);
        for (int y = y0; y <= y1; y++)
        {
            float dy = y + 0.5f - cy, dy2 = dy * dy;
            int row = y * _aw;
            for (int x = x0; x <= x1; x++)
            {
                float dx = x + 0.5f - cx, f = 1 - (dx * dx + dy2) * inv2;
                if (f > 0) _acc[row + x] += c * (f * f);
            }
        }
    }

    public void Ring(float cx, float cy, float r, Vector4 c, float hw = 0.5f, float squash = 1)
    {
        int n = Math.Clamp((int)(r * 0.7f), 16, 160);
        float px = cx + r, py = cy;
        for (int i = 1; i <= n; i++)
        {
            var (s, co) = MathF.SinCos(i * MathF.Tau / n);
            float x = cx + co * r, y = cy + s * r * squash;
            Line(px, py, x, y, c, hw);
            px = x; py = y;
        }
    }

    /// <summary>Filled axis-aligned rectangle (additive).</summary>
    public void Rect(float x, float y, float w, float h, Vector4 c)
    {
        int x0 = Edge(x, W), x1 = Edge(x + w, W), y0 = Edge(y, H), y1 = Edge(y + h, H);
        for (int j = y0; j < y1; j++)
            for (int i = x0; i < x1; i++) _acc[j * _aw + i] += c;
    }

    public void Box(float x, float y, float w, float h, Vector4 c, float hw = 0.5f)
    {
        Line(x, y, x + w, y, c, hw); Line(x + w, y, x + w, y + h, c, hw);
        Line(x + w, y + h, x, y + h, c, hw); Line(x, y + h, x, y, c, hw);
    }

    /// <summary>Multiplies what is already drawn in a rectangle: 0 = black, 1 = unchanged. Use it to put a panel in front of something.</summary>
    public void Shade(float x, float y, float w, float h, float keep)
    {
        int x0 = Edge(x, W), x1 = Edge(x + w, W), y0 = Edge(y, H), y1 = Edge(y + h, H);
        for (int j = y0; j < y1; j++)
            for (int i = x0; i < x1; i++) _acc[j * _aw + i] *= keep;
    }

    private static int Edge(float v, int max) => float.IsFinite(v) ? (int)MathF.Round(Math.Clamp(v, 0, max)) : 0;

    // ---------- glyphs ----------
    public const int GlyphW = 8, GlyphH = 16;

    /// <summary>Text drawn into the picture (it glows and can lie on a surface). One glyph is 8×16 units.
    /// <paramref name="right"/> and <paramref name="down"/> are the screen vectors of one unit. For labels that must stay crisp use <see cref="Label"/>.</summary>
    public void Text(string text, Vector2 origin, Vector2 right, Vector2 down, Vector4 c)
    {
        float area = MathF.Abs(right.X * down.Y - right.Y * down.X);
        if (!(area > 0.004f) || !float.IsFinite(origin.X + origin.Y)) return;
        int sub = area > 1.5f ? 2 : 1;
        c *= area / (sub * sub);
        foreach (char ch in text)
        {
            if (origin.X > -60 && origin.Y > -60 && origin.X < W + 60 && origin.Y < H + 60)
                foreach (var g in Glyphs.Of(ch))
                    for (int j = 0; j < sub; j++)
                        for (int i = 0; i < sub; i++)
                        {
                            var p = origin + right * (g.X + (i + 0.5f) / sub) + down * (g.Y + (j + 0.5f) / sub);
                            Splat(p.X, p.Y, c * g.Z);
                        }
            origin += right * GlyphW;
        }
    }

    /// <summary>Horizontal text, <paramref name="px"/> pixels tall.</summary>
    public void Text(string text, float x, float y, float px, Vector4 c) { float u = px / GlyphH; Text(text, new Vector2(x, y), new Vector2(u, 0), new Vector2(0, u), c); }

    // ---------- bloom and tone map ----------
    /// <summary>Turns the accumulated light into <see cref="Px"/>. <paramref name="gain"/> fades the whole picture.</summary>
    public void Finish(float gain, float glow = 1)
    {
        int aw = _aw, hw = aw / 2, hh = _ah / 2, qw = hw / 2, qh = hh / 2;
        Down(_acc, aw, _h, hw, hh);
        Down(_h, hw, _q, qw, qh);
        Blur(_h, _tmp, hw, hh, 1); Blur(_h, _tmp, hw, hh, 1);
        int wr = Math.Clamp((int)MathF.Round(4 * K), 2, 8);
        Blur(_q, _tmp, qw, qh, wr); Blur(_q, _tmp, qw, qh, wr);

        Parallel.For(0, H, Par, y =>
        {
            Vector4 a = new(0.5f * glow), b = new(0.42f * glow), g = new(gain);
            int o = y * W, src = y * aw;
            float hy = (y - 0.5f) * 0.5f, qy = (y - 1.5f) * 0.25f;
            int h0 = Math.Clamp((int)MathF.Floor(hy), 0, hh - 1), h1 = Math.Min(h0 + 1, hh - 1), q0 = Math.Clamp((int)MathF.Floor(qy), 0, qh - 1), q1 = Math.Min(q0 + 1, qh - 1);
            float hf = Math.Clamp(hy - h0, 0, 1), qf = Math.Clamp(qy - q0, 0, 1);
            h0 *= hw; h1 *= hw; q0 *= qw; q1 *= qw;
            var scale = new Vector4(LutScale);
            var top = new Vector4(LutN - 1);
            for (int x = 0; x < W; x++)
            {
                float hx = MathF.Max(0, (x - 0.5f) * 0.5f), qx = MathF.Max(0, (x - 1.5f) * 0.25f);
                int hi = (int)hx, hj = Math.Min(hi + 1, hw - 1), qi = (int)qx, qj = Math.Min(qi + 1, qw - 1);
                float hu = hx - hi, qu = qx - qi;
                var near = Vector4.Lerp(Vector4.Lerp(_h[h0 + hi], _h[h0 + hj], hu), Vector4.Lerp(_h[h1 + hi], _h[h1 + hj], hu), hf);
                var wide = Vector4.Lerp(Vector4.Lerp(_q[q0 + qi], _q[q0 + qj], qu), Vector4.Lerp(_q[q1 + qi], _q[q1 + qj], qu), qf);
                var v = (_acc[src + x] + near * a + wide * b) * g;
                v += new Vector4((v.X + v.Y + v.Z) * 0.035f);               // very bright colours burn towards white
                v = Vector4.Min(Vector4.SquareRoot(v) * scale, top);
                Px[o + x] = 0xFF000000u | (uint)Lut[(int)v.X] << 16 | (uint)Lut[(int)v.Y] << 8 | Lut[(int)v.Z];
            }
        });
    }

    private static void Down(Vector4[] src, int sw, Vector4[] dst, int dw, int dh) => Parallel.For(0, dh, Par, y =>
    {
        int a = 2 * y * sw, b = a + sw, o = y * dw;
        for (int x = 0; x < dw; x++, a += 2, b += 2) dst[o + x] = (src[a] + src[a + 1] + src[b] + src[b + 1]) * 0.25f;
    });

    private static void Blur(Vector4[] buf, Vector4[] tmp, int w, int h, int r)
    {
        float inv = 1f / (2 * r + 1);
        Parallel.For(0, h, Par, y =>
        {
            int row = y * w;
            var s = Vector4.Zero;
            for (int k = -r; k <= r; k++) s += buf[row + Math.Clamp(k, 0, w - 1)];
            for (int x = 0; x < w; x++)
            {
                tmp[row + x] = Vector4.Max(s, Vector4.Zero) * inv;          // rounding of the running sum must not go below 0
                s += buf[row + Math.Min(x + r + 1, w - 1)] - buf[row + Math.Max(x - r, 0)];
            }
        });
        const int Band = 64;                                                 // columns per task: rows stay in cache
        Parallel.For(0, (w + Band - 1) / Band, Par, band =>
        {
            int x0 = band * Band, n = Math.Min(Band, w - x0);
            Span<Vector4> s = stackalloc Vector4[Band];
            s.Clear();
            for (int k = -r; k <= r; k++) { int row = Math.Clamp(k, 0, h - 1) * w + x0; for (int i = 0; i < n; i++) s[i] += tmp[row + i]; }
            for (int y = 0; y < h; y++)
            {
                int o = y * w + x0, add = Math.Min(y + r + 1, h - 1) * w + x0, sub = Math.Max(y - r, 0) * w + x0;
                for (int i = 0; i < n; i++)
                {
                    buf[o + i] = Vector4.Max(s[i], Vector4.Zero) * inv;
                    s[i] += tmp[add + i] - tmp[sub + i];
                }
            }
        });
    }

    /// <summary>Exposure shoulder (1-e^-v), then sRGB encoding.</summary>
    private static byte[] BuildLut()
    {
        var lut = new byte[LutN];
        for (int i = 0; i < LutN; i++)
        {
            double v = i / (double)LutScale, l = 1 - Math.Exp(-v * v * 1.35);
            lut[i] = (byte)Math.Round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * Math.Pow(l, 1 / 2.4) - 0.055));
        }
        return lut;
    }
}

/// <summary>Printable ASCII as sparse coverage lists (x, y, coverage), rasterised once. Call <see cref="Load"/> on the UI thread first.</summary>
internal static class Glyphs
{
    private static Vector3[][] _map = Array.Empty<Vector3[]>();

    public static Vector3[] Of(char c) => c - 32 is var i && (uint)i < (uint)_map.Length ? _map[i] : Array.Empty<Vector3>();

    public static void Load()
    {
        if (_map.Length > 0) return;
        const int w = Surface.GlyphW, h = Surface.GlyphH;
        var map = new Vector3[95][];
        double em = 10;
        em *= w / new FormattedText("0", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Pal.MonoBold, em, Brushes.White, 1).WidthIncludingTrailingWhitespace;
        for (int i = 0; i < map.Length; i++)
        {
            var v = new DrawingVisual();
            using (var dc = v.RenderOpen())
            {
                var ft = new FormattedText(((char)(i + 32)).ToString(), CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Pal.MonoBold, em, Brushes.White, 1);
                dc.DrawText(ft, new Point(0, (h - ft.Height) / 2));
            }
            var bmp = new RenderTargetBitmap(w, h, 96, 96, PixelFormats.Pbgra32);
            bmp.Render(v);
            var px = new uint[w * h];
            bmp.CopyPixels(px, w * 4, 0);
            map[i] = px.Select((p, n) => new Vector3(n % w, n / w, (p >> 24) / 255f)).Where(p => p.Z > 0.1f).ToArray();
        }
        _map = map;
    }
}

/// <summary>Perspective camera orbiting a target. World: x right, y up, z towards the viewer at yaw 0.</summary>
public readonly struct Cam
{
    private readonly Vector3 _t;
    private readonly float _sy, _cy, _sp, _cp, _dist, _cx, _cyPx;
    /// <summary>Pixels per world unit at the target.</summary>
    public readonly float F;

    /// <param name="zoom">Pixels per world unit at the target, as a fraction of the smaller side of the surface.</param>
    public Cam(Surface s, float yaw, float pitch, float dist, float zoom, Vector3 target = default, float cx = 0.5f, float cy = 0.5f)
    {
        (_sy, _cy) = MathF.SinCos(yaw); (_sp, _cp) = MathF.SinCos(pitch);
        _t = target; _dist = dist; _cx = cx * s.W; _cyPx = cy * s.H; F = zoom * MathF.Min(s.W, s.H);
    }

    /// <summary>World to screen. <paramref name="p"/>: X, Y in pixels, Z = perspective scale (1 at the target, larger = nearer). False when behind the camera.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Project(in Vector3 w, out Vector3 p)
    {
        float x = w.X - _t.X, y = w.Y - _t.Y, z = w.Z - _t.Z;
        float x1 = x * _cy + z * _sy, z1 = z * _cy - x * _sy, y2 = y * _cp - z1 * _sp, z2 = z1 * _cp + y * _sp, d = _dist - z2;
        if (d < 0.05f * _dist) { p = default; return false; }
        float k = _dist / d;
        p = new Vector3(_cx + x1 * F * k, _cyPx - y2 * F * k, k);
        return true;
    }
}
