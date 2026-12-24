using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>
/// The memory field: a sheet of grains that leaves a thin line and rises along a memory scale, crossed by silk ribbons (one per load).
/// It is lit up to the memory in use and coloured by how well the model fits; every token bursts out of the cloud.
/// </summary>
public sealed class FieldScene : Scene
{
    public override string Legend => "LIT UP TO MEMORY IN USE  //  GREEN = MODEL FITS, RED = SPILLS INTO RAM  //  1 BURST = 1 TOKEN";

    private const int Rows = 72, Ribbons = 5, Strands = 16, GrainN = 30000, ChipN = 4600, MaxSparks = 1500, MaxPulses = 96;
    private const float Low = -0.84f, High = 0.80f;                                  // scale ends, in half heights
    private static readonly Vector4 Green = Surface.Rgb(0x2BE04A), Amber = Surface.Rgb(0xFFA726), Red = Surface.Rgb(0xFF4326), White = Surface.Rgb(0xFFF6EA), Gold = Surface.Rgb(0xFFD060);
    // the sheet lies between two curves; units are half widths and half heights, so it fits any shape of window
    private static readonly Vector2[] In = { new(-0.94f, -0.80f), new(0.02f, -0.80f), new(0.02f, -0.30f), new(0.08f, 1.12f) }, Out = { new(-0.94f, -0.83f), new(0.20f, -0.86f), new(0.42f, -0.50f), new(0.80f, 1.12f) };
    private static readonly (float A, float B)[] Span = { (0, 0.075f), (0.088f, 0.205f), (0.218f, 0.335f), (0.348f, 0.425f), (0.438f, 0.50f) };

    private struct Grain { public float U, V, L, Z, Spd; }
    private struct Chip { public float U, V, Size, L, Z, Ph; public bool Hollow; }
    private struct Spark { public Vector3 P, D; public float Life, Size; }

    private readonly Grain[] _g = new Grain[GrainN];
    private readonly Chip[] _c = new Chip[ChipN];
    private readonly Spark[] _sp = new Spark[MaxSparks];
    private readonly float[] _pulse = new float[MaxPulses], _glow = new float[Rows + 1], _phase = new float[Ribbons], _load = new float[Ribbons];
    private readonly float[] _fibre = new float[Ribbons * Strands * (Rows + 1)];
    private readonly Vector2[] _a = new Vector2[Rows + 1], _b = new Vector2[Rows + 1];
    private readonly Vector3[] _prev = new Vector3[Strands];
    private readonly Vector4[] _prevC = new Vector4[Strands];
    private int _spN, _pulseN;
    private float _ax = 1, _ay = 1, _flow, _fill, _sinceFocus = 9;
    private Vector3 _focus, _focusTo;
    private Vector4 _tint = Green;

    public FieldScene()
    {
        for (int i = 0; i < GrainN; i++)
        {
            float u = MathF.Sqrt(R01()), v, pick = R01();
            if (pick < 0.13f) v = -0.16f * MathF.Pow(R01(), 2.2f);                    // fuzz that dissolves off the inner edge
            else if (pick < 0.80f) v = 0.515f + 0.42f * R01();
            else v = 0.94f + 0.45f * MathF.Pow(R01(), 1.8f);
            _g[i] = new Grain { U = u, V = v, L = 0.15f + 0.85f * MathF.Pow(R01(), 2.5f), Z = R11() * 0.05f, Spd = 0.6f + 0.8f * R01() };
        }
        for (int i = 0; i < ChipN; i++)
        {
            float spread = MathF.Pow(R01(), 1.5f);
            _c[i] = new Chip
            {
                U = MathF.Pow(R01(), 0.62f), V = R01() < 0.08f ? 0.55f + 0.35f * R01() : 0.88f + 0.58f * spread, Size = 0.5f + 2.0f * MathF.Pow(R01(), 6),
                L = 0.12f + 1.0f * MathF.Pow(R01(), 2.4f), Z = R11() * 0.45f * (0.2f + spread), Ph = R01() * MathF.Tau, Hollow = R01() < 0.3f,
            };
        }
        for (int i = 0; i < Ribbons * Strands; i++)                                 // silk: every strand has its own slowly changing shine
        {
            float v = R01();
            for (int j = 0; j <= Rows; j++) { v += (R01() - v) * 0.42f; _fibre[i * (Rows + 1) + j] = 0.35f + 1.3f * v; }
        }
    }

    public override void Resize(Surface s) { float m = MathF.Min(s.W, s.H); _ax = s.W / m; _ay = s.H / m; }

    /// <summary>World position of a point of the sheet: u runs along it from the thin line to the top, v across it from the inner edge outwards.</summary>
    private Vector3 At(float u, float v, float z = 0)
    {
        float r = Math.Clamp(u, 0, 1) * Rows;
        int i = Math.Min((int)r, Rows - 1);
        var p = Vector2.Lerp(Vector2.Lerp(_a[i], _a[i + 1], r - i), Vector2.Lerp(_b[i], _b[i + 1], r - i), v);
        return new Vector3(p.X, p.Y, u * (0.30f * MathF.Sin(v * 3.1f) - 0.12f + z));
    }

    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, t = (float)(f.T % 3600), grow = Smooth(0, 1.5f, f.Age), prefill = f.Phase == GenPhase.Prefill ? 1 : 0;
        bool card = f.VramTotalGb >= 2;                                              // smaller = a slice of RAM lent to an integrated GPU
        double total = card ? f.VramTotalGb : f.RamTotalGb, used = card ? f.VramGb : f.RamGb, size = f.Data.ModelVramGb + f.Data.ModelRamGb;
        float spill = f.Data.SplitKnown && size > 0 ? (float)(f.Data.ModelRamGb / size) : 0;
        var cam = new Cam(s, 0.05f * MathF.Sin(t * 0.21f) + f.Yaw, 0.03f * MathF.Sin(t * 0.27f) + f.Pitch, 4.4f, 0.5f * f.Zoom);

        for (int i = 0; i <= Rows; i++)
        {
            float u = i / (float)Rows, sway = u * (0.030f * MathF.Sin(u * 17 - t * 0.9f) + 0.014f * MathF.Sin(u * 37 - t * 1.5f + 1) + 0.03f * MathF.Sin(t * 0.33f + u * 4));
            Vector2 a = Surface.Bezier(In[0], In[1], In[2], In[3], u * grow), b = Surface.Bezier(Out[0], Out[1], Out[2], Out[3], u * grow), sc = new(_ax, _ay);
            _a[i] = (a + new Vector2(sway, 0)) * sc; _b[i] = (b + new Vector2(sway * 0.6f, 0)) * sc;
        }
        Simulate(f, spill, card ? f.Vram : f.Ram, prefill);                          // after the curves: bursts need them
        float level = (Low + (High - Low) * _fill) * _ay;

        Grains(s, cam, level, t, k, prefill, grow);
        for (int j = 0; j < Ribbons; j++) Ribbon(s, cam, j, level, t, k, prefill);
        Chips(s, cam, level, t, k, grow);

        for (int i = 0; i < _spN; i++)
        {
            ref var q = ref _sp[i];
            if (!cam.Project(q.P, out var p)) continue;
            var c = Vector4.Lerp(_tint, Gold, MathF.Min(1, q.Life * 1.5f)) * (q.Life * q.Life * 3.2f);
            Square(s, p.X, p.Y, q.Size * k * p.Z, c, false);
        }
        Annotate(s, f, cam, k, grow, level, card, used, total, spill, size);
    }

    private void Simulate(in Frame f, float spill, float fill, float prefill)
    {
        float dt = f.Dt;
        _load[0] = f.Pcie; _load[1] = f.Gpu; _load[2] = f.VramTotalGb >= 2 ? f.Vram : f.Ram; _load[3] = f.Cpu; _load[4] = f.VramTotalGb >= 2 ? f.Ram : f.Power;
        _fill += (fill - _fill) * (1 - MathF.Exp(-dt * 3));
        // green while there is room, amber when the memory is nearly full, red when part of the model had to go to system RAM
        var want = Vector4.Lerp(Vector4.Lerp(Green, Amber, Smooth(0.80f, 0.95f, fill)), Red, Smooth(0.01f, 0.35f, spill));
        _tint = Vector4.Lerp(_tint, want, 1 - MathF.Exp(-dt * 1.6f));
        for (int j = 0; j < Ribbons; j++) _phase[j] = (_phase[j] + dt * (0.5f + 2.2f * _load[j] + 3 * prefill)) % (MathF.Tau * 16);
        _flow += (0.010f + 0.05f * f.Gpu + 0.20f * prefill - _flow) * (1 - MathF.Exp(-dt * 3));
        for (int i = 0; i < GrainN; i++) { ref var g = ref _g[i]; if ((g.U += _flow * g.Spd * dt) > 1) g.U -= 1; }

        for (int i = 0; i < _pulseN;) if ((_pulse[i] += dt * 0.95f) > 1.1f) _pulse[i] = _pulse[--_pulseN]; else i++;
        Array.Clear(_glow);
        for (int i = 0; i < _pulseN; i++)
            for (int r = Math.Max(0, (int)(_pulse[i] * Rows) - 4), n = 0; n < 9 && r <= Rows; n++, r++) { float d = r - _pulse[i] * Rows; _glow[r] += MathF.Exp(-d * d * 0.6f); }

        for (int i = 0; i < _spN;)
        {
            ref var q = ref _sp[i];
            q.P += q.D * dt; q.D *= MathF.Exp(-dt * 2.6f);
            if ((q.Life -= dt * 1.3f) <= 0) _sp[i] = _sp[--_spN]; else i++;
        }
        _sinceFocus += dt;
        for (int n = 0; n < f.Tokens; n++)
        {
            var at = At(0.42f + 0.5f * R01(), 0.60f + 0.55f * R01());
            if (_pulseN < MaxPulses) _pulse[_pulseN++] = -0.03f * n;                 // tokens of the same frame follow each other
            if (_sinceFocus > 1.1f) { _sinceFocus = 0; _focusTo = at; }
            int size = Math.Clamp((MaxSparks - _spN) / 14, 5, 26);                   // very fast models: smaller bursts, still one per token
            for (int i = 0; i < size && _spN < MaxSparks; i++) _sp[_spN++] = new Spark { P = at, D = RandDir() * (0.10f + 1.5f * R01() * R01()), Life = 0.5f + 0.5f * R01(), Size = 0.5f + 1.1f * R01() * R01() };
        }
        if (_focusTo == default) _focusTo = At(0.72f, 0.62f);
        _focus = Vector3.Lerp(_focus, _focusTo, 1 - MathF.Exp(-dt * 7));
    }

    private void Grains(Surface s, in Cam cam, float level, float t, float k, float prefill, float grow)
    {
        float kk = MathF.Max(0.55f, k * 0.62f) * (1 + 0.6f * prefill) * grow;                             // squeezed together at first: keep it dark
        for (int i = 0; i < GrainN; i++)
        {
            ref var g = ref _g[i];
            var w = At(g.U, g.V, g.Z);
            if (!cam.Project(w, out var p)) continue;
            // slow clouds drift through the sheet
            float n = 0.55f + 0.45f * MathF.Sin(g.V * 21 + 3 * MathF.Sin(g.U * 13 - t * 0.35f)) * MathF.Sin(g.U * 29 - t * 0.5f + g.V * 9);
            float lit = w.Y < level ? 1 : 0.24f, l = g.L * n * lit * kk * p.Z * MathF.Min(1, 0.12f + g.U * 1.5f);
            float side = Math.Clamp((g.V - 0.50f) * 1.7f, 0, 1);                      // coloured near the ribbons, white at the far edge
            s.Splat(p.X, p.Y, Vector4.Lerp(_tint * 2.1f, White * 1.1f, side) * l);
        }
    }

    private void Ribbon(Surface s, in Cam cam, int j, float level, float t, float k, float prefill)
    {
        var (v0, v1) = Span[j];
        float load = _load[j], amp = 0.10f + 0.75f * load;
        for (int r = 0; r <= Rows; r++)
        {
            float u = r / (float)Rows, breathe = 0.006f * MathF.Sin(u * 11 + j * 1.9f - t * 0.7f);
            // light bands: a wide slow one and a finer one on top
            float band = 0.5f + 0.5f * MathF.Sin(u * 15 - _phase[j] + j * 1.3f), fine = 0.5f + 0.5f * MathF.Sin(u * 41 - _phase[j] * 1.5f + j);
            float light = 0.10f + 1.15f * band * band * band + 0.22f * fine * band + 0.55f * MathF.Min(1.6f, _glow[r]);
            float gap = 0;
            for (int i = 0; i < Strands; i++)
            {
                float a = (i + 0.5f) / Strands;
                var w = At(u, v0 + (v1 - v0) * a + breathe);
                if (!cam.Project(w, out var p)) p = new Vector3(float.NaN);
                if (i == 0) { cam.Project(At(u, v1 + breathe), out var q); gap = Vector2.Distance(new(p.X, p.Y), new(q.X, q.Y)) / Strands; }
                float edge = MathF.Min(1, MathF.Min(a, 1 - a) * 5 + 0.25f), sheen = 0.65f + 0.35f * MathF.Sin(a * 3.14f + u * 6 + j);
                float dense = Math.Clamp(gap * 0.75f, 0.05f, 1);                      // strands that share a pixel must not add up to a white bar
                var c = Vector4.Lerp(White, _tint, 0.22f + 0.45f * (1 - band)) * (light * amp * edge * sheen * dense * _fibre[(j * Strands + i) * (Rows + 1) + r] * (w.Y < level ? 1 : 0.32f));
                if (r > 0) s.Line(_prev[i].X, _prev[i].Y, p.X, p.Y, _prevC[i], c, Math.Clamp(gap * 0.52f, 0.4f, 12));
                _prev[i] = p; _prevC[i] = c;
            }
        }
    }

    private void Chips(Surface s, in Cam cam, float level, float t, float k, float grow)
    {
        for (int i = 0; i < ChipN; i++)
        {
            ref var c = ref _c[i];
            float u = c.U + 0.006f * MathF.Sin(t * 0.6f + c.Ph);
            var w = At(u, c.V + 0.012f * MathF.Sin(t * 0.45f + c.Ph * 3), c.Z);
            if (!cam.Project(w, out var p)) continue;
            float tw = 0.55f + 0.45f * MathF.Sin(t * (0.9f + 0.3f * c.Size) + c.Ph), l = c.L * tw * grow * (w.Y < level ? 1.5f : 0.45f) * MathF.Min(1, u * 1.8f + 0.1f);
            Square(s, p.X, p.Y, c.Size * k * p.Z * (0.35f + 0.75f * u), Vector4.Lerp(White, _tint * 1.3f, (i & 7) < 3 ? 0.85f : 0.1f) * l, c.Hollow && c.Size > 0.8f);
        }
    }

    private static void Square(Surface s, float x, float y, float r, Vector4 c, bool hollow)
    {
        if (hollow) s.Box(x - r, y - r, 2 * r, 2 * r, c, 0.5f);
        else if (r < 0.7f) s.Splat(x, y, c);
        else s.Line(x - r, y, x + r, y, c, r);
    }

    private void Annotate(Surface s, in Frame f, in Cam cam, float k, float grow, float level, bool card, double used, double total, float spill, double size)
    {
        float X(float n) => s.W * (0.5f + 0.5f * n);
        if (grow < 0.9f) return;
        var ink = White * 0.35f;
        // the scale turns and zooms with the sheet, otherwise the level would lie
        float edge = 0.93f * _ax;
        var view = cam;                                                              // a local function cannot capture an in parameter
        Vector2 P(float x, float y) => view.Project(new Vector3(x, y, 0), out var q) ? new(q.X, q.Y) : new(float.NaN);
        if (total > 0)
        {
            Vector2 a = P(edge, Low * _ay), b = P(edge, High * _ay);
            s.Shade(MathF.Min(a.X, b.X) - 9 * k - 42, MathF.Min(a.Y, b.Y) - 10, 9 * k + 48 + MathF.Abs(a.X - b.X), MathF.Abs(a.Y - b.Y) + 20, 0.35f); // calm background for the numbers
            s.Line(a.X, a.Y, b.X, b.Y, ink, 0.5f);
            for (int i = 0; i <= 40; i++)
            {
                var q = Vector2.Lerp(a, b, i / 40f);
                bool big = i % 10 == 0;
                s.Line(q.X - (big ? 9 : i % 5 == 0 ? 6 : 3) * k, q.Y, q.X, q.Y, i / 40f <= _fill ? _tint * 0.9f : ink, big ? 0.8f : 0.5f);
                if (big && s.W >= 420 && MathF.Abs(i / 40f - _fill) > 0.05f) s.Label(q.X - 9 * k - 38, q.Y - 7, Fmt.Num(total * i / 40, total < 100 ? 1 : 0), White, LabelKind.Dim);
            }
            for (int i = 0; i < 64; i++)                                            // dashed level line across the whole field
            {
                Vector2 c = P(edge * (i / 32f - 1), level), d = P(edge * ((i + 0.5f) / 32f - 1), level);
                s.Line(c.X, c.Y, d.X, d.Y, _tint * (0.18f + 0.5f * i / 64f), 0.5f);
            }
            var m = P(edge, level);
            string text = (card ? "VRAM " : "RAM ") + Fmt.Num(used, 1) + " / " + Fmt.Num(total, 1) + " GB";
            s.Label(m.X - text.Length * 6.2f - 12, m.Y - 8, text, _tint);
        }
        if (s.W < 420) return;

        // callouts in the empty space on the left, one per ribbon
        float y0 = MathF.Max(114, s.H * 0.27f), x = X(-0.66f), rowY = f.Data.Model.Length > 0 ? y0 + 38 : y0, room = s.H * 0.86f - rowY, step = Math.Clamp(room / 5, 16, MathF.Max(16, s.H * 0.095f));
        int row = 0, fit = (int)(room / step);
        if (f.Data.Model.Length > 0)
        {
            string state = !f.Data.SplitKnown || size <= 0 ? "IN MEMORY" : spill < 0.01f ? "FITS IN VRAM" : Fmt.Num(spill * 100, 0) + "% OF THE MODEL IS IN RAM";
            string sub = f.Phase switch { GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", GenPhase.Prefill => "READING PROMPT", _ => state };
            if (cam.Project(_focus, out var p))
            {
                float r = 11 * k, w = MathF.Max(Short(f.Data.Model).Length * 6.4f, sub.Length * 5.7f) + 12;
                for (int i = 0; i < 4; i++)
                {
                    float sx = (i & 1) * 2 - 1, sy = (i & 2) - 1;
                    s.Line(p.X + sx * r, p.Y + sy * r, p.X + sx * r * 0.45f, p.Y + sy * r, White, 0.6f * k); s.Line(p.X + sx * r, p.Y + sy * r, p.X + sx * r, p.Y + sy * r * 0.45f, White, 0.6f * k);
                }
                s.Line(x + w, y0 + 14, p.X - r, p.Y, Gold * 0.35f, White * 0.7f, 0.5f);
                s.Label(x, y0 - 2, Short(f.Data.Model), f.Phase == GenPhase.Idle ? _tint : Gold, LabelKind.Card, sub);
            }
        }
        for (int j = fit >= Ribbons - 1 ? Ribbons - 1 : Ribbons - 2; j >= 0 && row < fit; j--)
        {
            string text = j switch
            {
                0 => f.HasPcie ? "PCIe " + Fmt.Num(Math.Round((f.RxMBs + f.TxMBs) / 10) * 10, 0) + " MB/s" : "",
                1 => f.HasGpu ? "GPU " + Fmt.Num(f.Gpu * 100, 0) + "%" : "",
                2 => card || f.RamTotalGb <= 0 ? "" : "RAM " + Fmt.Num(f.RamGb, 1) + " GB",                // the level chip already names the VRAM
                3 => "CPU " + Fmt.Num(f.Cpu * 100, 0) + "%",
                _ => card && f.RamTotalGb > 0 ? "RAM " + Fmt.Num(f.RamGb, 1) + " / " + Fmt.Num(f.RamTotalGb, 0) + " GB" : f.HasPower ? "POWER " + Fmt.Num(f.PowerW, 0) + " W" : "",
            };
            if (text.Length == 0) continue;
            float y = rowY + step * (row + 0.2f), x1 = x + text.Length * 6.2f + 11, u = 0.76f - 0.10f * row;
            row++;
            if (!cam.Project(At(u, (Span[j].A + Span[j].B) * 0.5f), out var p)) continue;
            var c = Vector4.Lerp(White, _tint, 0.3f);
            float bend = MathF.Max(x1 + 6, p.X - MathF.Abs(p.Y - y - 7));
            s.Line(x1, y + 7, bend, y + 7, c * 0.45f, 0.5f); s.Line(bend, y + 7, p.X, p.Y, c * 0.45f, c, 0.5f);
            s.Dot(p.X, p.Y, White * 1.6f, 3 * k);
            s.Label(x, y, text, c);
        }
    }
}
