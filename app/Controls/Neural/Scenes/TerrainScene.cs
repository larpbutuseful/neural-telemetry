using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>Six orbiting devices, one per subsystem, pour silky light ribbons onto a row of live cards. Every token falls from there as a comet
/// onto a table of contour lines and raises a glowing hill; the ridges below the cards are as high as their loads.</summary>
public sealed class TerrainScene : Scene
{
    public override string Legend => "1 COMET = 1 TOKEN  //  RIBBONS SHINE WITH LOAD  //  RIDGES: THE VALUE OF THE CARD ABOVE";

    private const int Tok = 0, Gpu = 1, Vram = 2, Ram = 3, Cpu = 4, Power = 5, Temp = 6, Pcie = 7, Cards = 8;
    private const int EModel = 0, EGpu = 1, EVram = 2, ERam = 3, ECpu = 4, EPcie = 5, Emitters = 6;
    private const int Strands = 15, Seg = 20, GX = 78, GZ = 32, DotN = 2400, Hist = 48;
    private static readonly string[] Name = { "TOK/S", "GPU", "VRAM", "RAM", "CPU", "POWER", "TEMP", "PCIe" };
    private static readonly Vector4[] Hue = new uint[] { 0xFFF0D2, 0xFFD05A, 0xFFA24A, 0xFF7458, 0xFF4F7E, 0xF052C8, 0xFF4444, 0x9A74FF }.Select(h => Surface.Rgb(h)).ToArray();
    private static readonly Vector4 White = Surface.Rgb(0xFFF6EA), Steel = Surface.Rgb(0xB9BCC6), Violet = Surface.Rgb(0x6A35FF), Green = Surface.Rgb(0x1FD070);
    private static readonly Vector4[] Spectrum = Enumerable.Range(0, 256).Select(i => Rainbow(i / 256f)).ToArray();
    // place (fractions of the picture), size and label offset (in sizes) of each device
    private static readonly (float X, float Y, float Size, float Lx, float Ly)[] Place = { (0.49f, 0.105f, 1.15f, 1.0f, -0.75f), (0.29f, 0.175f, 0.95f, 1.25f, -0.6f), (0.665f, 0.15f, 0.9f, 1.0f, -0.6f), (0.815f, 0.215f, 0.9f, 0.85f, -0.95f), (0.085f, 0.36f, 0.9f, -2.3f, 1.2f), (0.93f, 0.375f, 0.8f, -1.0f, -1.55f) };
    private static readonly (int E, int C)[] Link = { (EModel, Tok), (EModel, Gpu), (EModel, Ram), (EModel, Power), (EModel, Pcie), (EGpu, Gpu), (EGpu, Tok), (EGpu, Power), (EGpu, Temp), (EVram, Vram), (EVram, Gpu), (EVram, Power),
        (ERam, Ram), (ERam, Tok), (ERam, Cpu), (ERam, Pcie), (ECpu, Cpu), (ECpu, Tok), (ECpu, Ram), (ECpu, Temp), (EPcie, Pcie), (EPcie, Vram), (EPcie, Gpu) };

    private struct Packet { public int R; public float U, Spd, E; public bool Token; }
    private struct Comet { public int C; public float U, X, Z; }
    private struct Spark { public Vector2 P, V; public float Life; public Vector4 C; }

    private readonly List<(Vector3 A, Vector3 B, float L)>[] _dev = new List<(Vector3, Vector3, float)>[Emitters];
    private readonly float[] _ph = new float[Link.Length * Strands], _env = new float[Seg + 1], _load = new float[Cards], _src = new float[Emitters], _flash = new float[Cards], _fire = new float[Emitters], _x = new float[Cards];
    private readonly float[][] _hist = Enumerable.Range(0, Cards).Select(_ => new float[Hist]).ToArray();
    private readonly bool[] _has = new bool[Cards];
    private readonly Packet[] _pk = new Packet[500];
    private readonly Comet[] _co = new Comet[400];
    private readonly Spark[] _sp = new Spark[700];
    private int _pkN, _coN, _spN, _shown = 1, _histN;
    private float _histT, _zoom = 1;
    private Vector2 _half, _pan;
    private readonly float[] _high = new float[GX * GZ], _bump = new float[GX * GZ], _ridge = new float[GX];
    private readonly Vector4[] _glow = new Vector4[GX * GZ], _tint = new Vector4[GX];
    private readonly Vector2[] _scr = new Vector2[GX * GZ], _mid = new Vector2[Seg + 1], _nor = new Vector2[Seg + 1];
    private readonly Vector3[] _dot = new Vector3[DotN];

    public TerrainScene()
    {
        for (int i = 0; i < _ph.Length; i++) _ph[i] = R01() * MathF.Tau;
        for (int i = 0; i < DotN; i++) _dot[i] = new Vector3(0.5f + 0.47f * R11() * MathF.Sqrt(R01()), 0.45f + 0.40f * R11() * MathF.Sqrt(R01()), R01());
        for (int e = 0; e < Emitters; e++) Build(_dev[e] = new(), e);
    }

    private static Vector4 Rainbow(float h)
    {
        float C(float o) => 0.5f + 0.5f * MathF.Cos(MathF.Tau * (h + o));
        return new Vector4(MathF.Pow(C(0), 1.5f), MathF.Pow(C(0.36f), 1.7f) * 0.8f, MathF.Pow(C(0.67f), 1.5f), 0);
    }

    // ---------- the devices: wire models, about 2 units tall, light leaves at (0,-1,0) ----------
    private static void Build(List<(Vector3, Vector3, float)> d, int e)
    {
        void L(float x0, float y0, float z0, float x1, float y1, float z1, float l = 1) => d.Add((new(x0, y0, z0), new(x1, y1, z1), l));
        void Tube(float cx, float cz, float y0, float y1, float r0, float r1, int n, int rings, float l = 1)
        {
            for (int i = 0; i < n; i++)
            {
                var (s0, c0) = MathF.SinCos(i * MathF.Tau / n); var (s1, c1) = MathF.SinCos((i + 1) * MathF.Tau / n);
                L(cx + c0 * r0, y0, cz + s0 * r0, cx + c0 * r1, y1, cz + s0 * r1, l * 0.5f);
                for (int j = 0; j <= rings; j++) { float u = rings == 0 ? 0 : j / (float)rings, r = r0 + (r1 - r0) * u, y = y0 + (y1 - y0) * u; L(cx + c0 * r, y, cz + s0 * r, cx + c1 * r, y, cz + s1 * r, l); }
            }
        }
        void Plate(float x0, float x1, float y0, float y1, float z0, float z1, int nx, int nz, float l = 1) // slanted grid
        {
            for (int i = 0; i <= nx; i++) { float x = x0 + (x1 - x0) * i / nx; L(x, y0, z0, x, y1, z1, l); }
            for (int i = 0; i <= nz; i++) { float u = i / (float)nz; L(x0, y0 + (y1 - y0) * u, z0 + (z1 - z0) * u, x1, y0 + (y1 - y0) * u, z0 + (z1 - z0) * u, l); }
        }
        switch (e)
        {
            case EModel: // satellite with solar wings
                Tube(0, 0, -0.35f, 0.45f, 0.42f, 0.42f, 18, 7); Tube(0, 0, 0.45f, 0.85f, 0.42f, 0.14f, 18, 3); Tube(0, 0, -0.95f, -0.45f, 0.36f, 0.10f, 18, 4);
                foreach (int s in new[] { -1, 1 }) { Plate(s * 0.75f, s * 2.6f, 0.10f, -0.05f, -0.30f, 0.30f, 10, 4, 0.8f); L(s * 0.42f, 0.03f, 0, s * 0.75f, 0.03f, 0); }
                break;
            case EGpu: // three fans in a frame
                for (int i = -1; i <= 1; i++) { Tube(i * 0.78f, 0, -0.10f, 0.16f, 0.35f, 0.35f, 20, 2); Tube(i * 0.78f, 0, 0.03f, 0.03f, 0.05f, 0.32f, 9, 0, 1.4f); }
                Plate(-1.2f, 1.2f, 0.26f, 0.26f, -0.42f, 0.42f, 16, 3, 0.6f); Plate(-1.2f, 1.2f, -0.2f, -0.2f, -0.42f, 0.42f, 2, 1); Tube(0, 0, -0.95f, -0.2f, 0.10f, 0.32f, 12, 4, 0.8f);
                break;
            case EVram: // stack of memory dies
                for (int i = 0; i < 7; i++) Plate(-0.55f, 0.55f, -0.45f + i * 0.2f, -0.45f + i * 0.2f, -0.55f, 0.55f, i == 6 ? 6 : 1, i == 6 ? 6 : 1, 0.9f);
                for (int i = 0; i < 16; i++) L(-0.55f + i % 4 * 0.367f, -0.45f, -0.55f + i / 4 * 0.367f, -0.55f + i % 4 * 0.367f, 0.75f, -0.55f + i / 4 * 0.367f, 0.45f);
                Tube(0, 0, -0.95f, -0.45f, 0.08f, 0.40f, 12, 3, 0.8f);
                break;
            case ERam: // balloon probe
                for (int i = 0; i < 9; i++) { float a = i / 9f * MathF.PI, b = (i + 1) / 9f * MathF.PI; Tube(0, 0, 0.35f + 0.75f * MathF.Cos(a), 0.35f + 0.75f * MathF.Cos(b), 0.62f * MathF.Sin(a), 0.62f * MathF.Sin(b), 16, 1, 0.55f); }
                Tube(0, 0, -0.95f, -0.75f, 0.16f, 0.16f, 8, 2); for (int s = -1; s <= 1; s += 2) L(s * 0.16f, -0.75f, 0, s * 0.3f, -0.3f, 0);
                break;
            case ECpu: // chip with pins under a ring antenna
                Plate(-0.6f, 0.6f, 0, 0, -0.6f, 0.6f, 6, 6, 0.8f); Plate(-0.6f, 0.6f, -0.2f, -0.2f, -0.6f, 0.6f, 1, 1); Plate(-0.32f, 0.32f, 0.12f, 0.12f, -0.32f, 0.32f, 3, 3, 1.3f);
                for (int i = 0; i < 28; i++) { float q = -0.54f + i % 7 * 0.18f; int f = i / 7; (float x, float z) = f switch { 0 => (q, -0.6f), 1 => (q, 0.6f), 2 => (-0.6f, q), _ => (0.6f, q) }; L(x, -0.2f, z, x * 1.25f, -0.5f, z * 1.25f, 0.9f); }
                Tube(0, 0, 0.55f, 0.62f, 0.5f, 0.5f, 26, 1); Tube(0, 0, -0.95f, -0.2f, 0.06f, 0.28f, 10, 3, 0.7f); L(0, 0.12f, 0, 0, 0.6f, 0);
                break;
            default: // drone: four rotors around a bus
                Plate(-0.55f, 0.55f, 0.15f, 0.15f, -0.22f, 0.22f, 8, 2); Plate(-0.55f, 0.55f, -0.15f, -0.15f, -0.22f, 0.22f, 8, 2);
                for (int i = 0; i < 4; i++) { float x = i % 2 * 2 - 1, z = i / 2 * 2 - 1; L(x * 0.5f, 0, z * 0.2f, x * 1.05f, 0.25f, z * 0.75f); Tube(x * 1.05f, z * 0.75f, 0.27f, 0.27f, 0.08f, 0.5f, 20, 0, 0.8f); Tube(x * 1.05f, z * 0.75f, 0.27f, 0.27f, 0.5f, 0.5f, 20, 0, 0.8f); }
                Tube(0, 0, -0.95f, -0.15f, 0.06f, 0.2f, 10, 4, 0.8f);
                break;
        }
    }

    /// <summary>Picture fractions to pixels, with zoom and a depth-dependent shift while dragging.</summary>
    private Vector2 At(float x, float y, float depth = 1) => new Vector2(x * 2 - 1, y * 2 - 1) * _half * _zoom + _half + _pan * depth;

    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, t = (float)f.T, grow = Smooth(0, 1.6f, f.Age), zoom = f.Zoom, W = s.W, H = s.H;
        _zoom = zoom; _half = new Vector2(W, H) / 2; _pan = new Vector2(f.Yaw * 40, f.Pitch * 25) * k;
        Simulate(f);
        Terrain(s, f, k, t, grow);

        // cards share the width with those that have a sensor
        float pitch = 0.88f / _shown, cw = MathF.Min(pitch * 0.90f, 0.15f) * W * zoom, ch = 0.110f * H * zoom, ease = 1 - MathF.Exp(-f.Dt * 6);
        for (int c = 0, n = 0; c < Cards; c++) { float to = _has[c] ? 0.06f + pitch * (n + 0.5f) : 0.5f; _x[c] = _x[c] == 0 ? to : _x[c] + (to - _x[c]) * ease; if (_has[c]) n++; }

        float size = MathF.Min(27 * k, 0.075f * H + 0.02f * W) * zoom;
        for (int r = 0; r < Link.Length; r++)
        {
            var (e, c) = Link[r];
            if (!_has[c]) continue;
            var pl = Place[e];
            var a = At(pl.X, pl.Y + 0.006f * MathF.Sin(t * 0.8f + e * 2), 1.5f) + new Vector2(0, size * pl.Size);
            Ribbon(s, r, a, At(_x[c], 0.555f), cw, k, t, grow, _src[e] * 0.65f + _load[c] * 0.35f, Hue[c]);
        }
        for (int e = 0; e < Emitters; e++) Device(s, f, e, At(Place[e].X, Place[e].Y + 0.006f * MathF.Sin(t * 0.8f + e * 2), 1.5f), size * Place[e].Size, k, t, grow);
        for (int c = 0; c < Cards; c++) if (_has[c]) Card(s, f, c, At(_x[c], 0.555f), cw, ch, k, grow);
        Comets(s, f, k, ch);
    }

    /// <summary>A bundle of twisting strands: tight at the device, frayed over the top edge of the card. Packets swell and whiten it.</summary>
    private void Ribbon(Surface s, int r, Vector2 a, Vector2 d, float cw, float k, float t, float grow, float load, Vector4 hue)
    {
        Vector2 b = new(a.X + (d.X - a.X) * 0.12f, a.Y + (d.Y - a.Y) * 0.62f + 6 * k), c = new(a.X + (d.X - a.X) * 0.72f, d.Y - (d.Y - a.Y) * 0.30f + 4 * k);
        Array.Clear(_env);
        for (int i = 0; i < _pkN; i++)
        {
            ref var q = ref _pk[i];
            if (q.R != r) continue;
            float at = q.U * Seg;
            for (int n = Math.Max(0, (int)at - 4); n <= Math.Min(Seg, (int)at + 3); n++) { float x = (n - at) / (n < at ? 1.9f : 0.9f); _env[n] += q.E * MathF.Exp(-x * x); }
            if (q.Token) { var p = Surface.Bezier(a, b, c, d, q.U); s.Dot(p.X, p.Y, White * 0.9f, 4.5f * k); s.Dot(p.X, p.Y, Spectrum[(int)(q.U * 90 + r * 41 + t * 9) & 255] * 0.10f, 30 * k); }
        }
        for (int n = 0; n <= Seg; n++) _mid[n] = Surface.Bezier(a, b, c, d, n / (float)Seg);
        for (int n = 0; n <= Seg; n++) { var g = _mid[Math.Min(Seg, n + 1)] - _mid[Math.Max(0, n - 1)]; _nor[n] = g.LengthSquared() > 1e-6f ? Vector2.Normalize(new Vector2(-g.Y, g.X)) : new Vector2(1, 0); }

        int last = (int)(Seg * MathF.Min(1, grow * 1.15f));
        Vector4 Col(int n)
        {
            float u = n / (float)Seg;
            var h = Vector4.Lerp(Spectrum[(int)(u * 90 + r * 41 + t * 9) & 255], hue, Smooth(0.55f, 1, u) * 0.75f);
            float hot = MathF.Min(1.5f, _env[n]);
            return Vector4.Lerp(h, White, MathF.Min(0.45f, hot * 0.4f) + 0.35f * MathF.Exp(-u * 9)) * ((0.17f + 0.42f * load) * (1 + 2.0f * hot));
        }
        var c0 = Col(0);
        for (int n = 1; n <= last; n++) // soft body and bright core
        {
            var c1 = Col(n); Vector2 p = _mid[n - 1], q = _mid[n];
            float core = 1 - 0.75f * Smooth(0.55f, 1, n / (float)Seg);
            s.Line(p.X, p.Y, q.X, q.Y, c0 * (0.21f * core), c1 * (0.21f * core), (2.6f + 1.8f * MathF.Min(1, _env[n])) * k);
            s.Line(p.X, p.Y, q.X, q.Y, c0 * (0.6f * core), c1 * (0.6f * core), 0.8f * k);
            c0 = c1;
        }
        for (int i = 0; i < Strands; i++)
        {
            float ph = _ph[r * Strands + i], spread = (i + 0.5f) / Strands - 0.5f, lum = 0.30f + 0.35f * MathF.Abs(MathF.Sin(ph * 3));
            Vector2 p = _mid[0]; var ca = Col(0) * lum;
            for (int n = 1; n <= last; n++)
            {
                float u = n / (float)Seg, fray = Smooth(0.50f, 1, u);
                float w = (1.2f + 6.5f * MathF.Sin(MathF.PI * MathF.Min(1, u * 1.1f)) + 3 * MathF.Min(1.2f, _env[n])) * k * (1 - fray);
                var q = _mid[n] + _nor[n] * (w * MathF.Sin(ph + u * (5 + 2 * MathF.Sin(ph)) - t * 1.1f)) + new Vector2(cw * 0.92f * spread * fray, 0);
                var cb = Col(n) * lum;
                s.Line(p.X, p.Y, q.X, q.Y, ca, cb, 0.36f * MathF.Max(1, k * 0.8f));
                p = q; ca = cb;
            }
        }
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 4);
        double top = Math.Max(1, Math.Max(f.Tps, f.Data.TpsHistory.Length > 0 ? f.Data.TpsHistory.Max() : 0));
        for (int c = 0; c < Cards; c++)
        {
            float v = c switch { Tok => (float)(f.Tps / top), Gpu => f.Gpu, Vram => f.Vram, Ram => f.Ram, Cpu => f.Cpu, Power => f.Power, Temp => (float)Math.Clamp(f.TempC / 100, 0, 1), _ => f.Pcie };
            _has[c] = c switch { Gpu => f.HasGpu, Vram => f.VramTotalGb > 0, Ram => f.RamTotalGb > 0, Power => f.HasPower, Temp => f.HasTemp, Pcie => f.HasPcie, _ => true };
            _load[c] += (v - _load[c]) * ease; _flash[c] *= MathF.Exp(-dt * 5);
        }
        _shown = _has.Count(x => x);
        if ((_histT += dt) > 0.25f) { _histT = 0; _histN = (_histN + 1) % Hist; for (int c = 0; c < Cards; c++) _hist[c][_histN] = _load[c]; }
        _src[EModel] = f.Data.Model.Length == 0 ? 0.05f : f.Phase == GenPhase.Idle ? 0.25f : 0.9f;
        _src[EGpu] = _load[Gpu]; _src[EVram] = _load[Vram]; _src[ERam] = _load[Ram]; _src[ECpu] = _load[Cpu]; _src[EPcie] = _load[Pcie];
        for (int e = 0; e < Emitters; e++) _fire[e] *= MathF.Exp(-dt * 5);

        for (int i = 0; i < _pkN;)
        {
            ref var q = ref _pk[i];
            if ((q.U += q.Spd * dt) < 1) { i++; continue; }
            int c = Link[q.R].C; _flash[c] = MathF.Min(1, _flash[c] + q.E * 0.7f);
            if (q.Token && _coN < _co.Length) _co[_coN++] = new Comet { C = c, X = _x[c] + 0.030f * R11(), Z = 0.14f + 0.58f * R01() };
            _pk[i] = _pk[--_pkN];
        }
        for (int i = 0; i < f.Tokens; i++) Send(EModel, 0.5f, 1.15f, true);
        for (int e = 0; e < Emitters; e++) for (int n = Events(0.5f + 4 * _src[e], dt); n > 0; n--) Send(e, 0.25f + 0.35f * R01(), 0.35f + 0.25f * R01(), false);
        if (f.Phase == GenPhase.Prefill) for (int n = Events(26, dt); n > 0; n--) Send(R01() < 0.5f ? ERam : ECpu, 0.8f, 1.0f, false);
        float fade = MathF.Exp(-dt * 0.9f), cool = MathF.Exp(-dt * 1.7f);
        for (int i = 0; i < _bump.Length; i++) { _bump[i] *= fade; _glow[i] *= cool; }
    }

    private void Send(int emitter, float e, float spd, bool token)
    {
        int r = -1, seen = 0;
        for (int i = 0; i < Link.Length; i++) if (Link[i].E == emitter && _has[Link[i].C] && Rng.Next(++seen) == 0) r = i;
        if (r < 0 || _pkN >= _pk.Length) return;
        _pk[_pkN++] = new Packet { R = r, Spd = spd, E = e, Token = token };
        _fire[emitter] = MathF.Min(1, _fire[emitter] + e * 0.6f);
    }

    private void Device(Surface s, in Frame f, int e, Vector2 o, float size, float k, float t, float grow)
    {
        var (sn, cs) = MathF.SinCos(t * (0.16f + 0.05f * e) * (e % 2 == 0 ? 1 : -1) + e * 1.3f + f.Yaw); var (st, ct) = MathF.SinCos(0.34f + 0.3f * f.Pitch);
        var light = Spectrum[(int)(e * 47 + t * 9) & 255];
        Vector3 P(Vector3 v) { float x = v.X * cs + v.Z * sn, z = v.Z * cs - v.X * sn; return new(o.X + x * size, o.Y - (v.Y * ct - z * st) * size, z * ct + v.Y * st); }
        foreach (var (a, b, l) in _dev[e])
        {
            Vector3 p = P(a), q = P(b);
            float near = Math.Clamp(0.45f + 0.5f * (p.Z + q.Z) * 0.5f, 0.10f, 1), low = Math.Clamp(-(a.Y + b.Y) * 0.5f, 0, 1); // the ribbons light it from below
            s.Line(p.X, p.Y, q.X, q.Y, (Steel * (0.38f * near) + Vector4.Lerp(light, White, 0.4f) * (low * near * (0.25f + 0.9f * _fire[e]))) * (l * grow), 0.42f * MathF.Max(1, k * 0.8f));
        }
        var m = P(new Vector3(0, -1, 0));
        s.Dot(m.X, m.Y, White * ((0.8f + 1.6f * _fire[e]) * grow), (3 + 3 * _fire[e]) * k);
        s.Dot(m.X, m.Y, light * ((0.02f + 0.05f * _fire[e]) * grow), 44 * k);

        if (s.W < 420 || grow < 0.9f) return;
        var d = f.Data;
        (string text, string sub) = e switch
        {
            EModel => d.Model.Length > 0 ? (Short(d.Model, 22), string.Join("  ", new[] { d.Params, d.Quant, s.W < 900 ? "" : d.Provider }.Where(x => x.Length > 0))) : ("NO MODEL IN MEMORY", ""),
            EGpu => (f.HasGpu ? "GPU" : "", d.Gpu.Replace("NVIDIA ", "").Replace("AMD ", "").Replace("GeForce ", "").Replace("(R)", "").Replace("(TM)", "")), ECpu => ("CPU", d.Cpu.Replace("AMD ", "").Replace("Intel ", "")),
            EVram => (f.VramTotalGb > 0 ? "VRAM" : "", Gb(f.VramTotalGb) + " total"), ERam => (f.RamTotalGb > 0 ? "RAM" : "", Gb(f.RamTotalGb) + " total"),
            _ => (f.HasPcie ? "PCIe" : "", "in " + Fmt.Num(f.RxMBs, 0) + "  out " + Fmt.Num(f.TxMBs, 0) + " MB/s"),
        };
        if (text.Length > 0) s.Label(o.X + Place[e].Lx * size, o.Y + Place[e].Ly * size, text, Steel, LabelKind.Dim, s.W < 600 ? "" : sub);
    }

    private static string Gb(double v) => v < 1 ? Fmt.Num(v * 1024, 0) + " MB" : Fmt.Num(v, 1) + " GB";

    private void Card(Surface s, in Frame f, int c, Vector2 o, float w, float h, float k, float grow)
    {
        float x = o.X - w / 2, y = o.Y, hot = _flash[c], tp = MathF.Min(h * 0.27f, w / 5.2f);
        var hue = Hue[c] * grow;
        s.Shade(x, y, w, h, 0.05f);
        s.Rect(x, y, w, h, hue * (0.012f + 0.05f * hot));
        s.Box(x, y, w, h, hue * (0.30f + 0.9f * hot), 0.5f * k);
        s.Line(x, y, x + w, y, Vector4.Lerp(hue, White * grow, 0.5f) * (0.9f + 1.6f * hot), 0.9f * k);
        float py = y + h * 0.90f, amp = h * 0.24f, step = w * 0.88f / (Hist - 1);
        for (int i = 1; i < Hist; i++) // the last 12 s
            s.Line(x + w * 0.06f + (i - 1) * step, py - amp * _hist[c][(_histN + i) % Hist], x + w * 0.06f + i * step, py - amp * _hist[c][(_histN + 1 + i) % Hist], hue * (0.25f + 0.65f * i / Hist), 0.5f * k);
        s.Rect(x + w * 0.06f, y + h * 0.60f, w * 0.88f, MathF.Max(1, k * 0.7f), hue * 0.12f);
        s.Rect(x + w * 0.06f, y + h * 0.60f, w * 0.88f * Math.Clamp(_load[c], 0, 1), MathF.Max(1, k * 0.7f), hue * 0.9f);
        s.Dot(o.X, y + h + 7 * k, hue * (0.8f + 1.5f * hot), (2 + 2 * hot) * k);
        if (s.W < 420) return;
        string v = c switch
        {
            Tok => Fmt.Num(f.Tps, 1), Gpu => Fmt.Num(f.Gpu * 100, 0) + " %", Vram => Gb(f.VramGb), Ram => Gb(f.RamGb), Cpu => Fmt.Num(f.Cpu * 100, 0) + " %",
            Power => Fmt.Num(f.PowerW, 0) + " W", Temp => Fmt.Num(f.TempC, 0) + " C", _ => Fmt.Num(f.RxMBs + f.TxMBs, 0) + " MB/s",
        };
        s.Text(Name[c], MathF.Round(x + w * 0.06f), MathF.Round(y + h * 0.05f), tp * 0.86f, Vector4.Lerp(hue, White * grow, 0.25f) * 0.75f);
        s.Text(v, MathF.Round(x + w * 0.06f), MathF.Round(y + h * 0.29f), tp, White * grow);
    }

    // ---------- the table ----------
    private void Terrain(Surface s, in Frame f, float k, float t, float grow)
    {
        float tilt = Math.Clamp(0.66f + f.Pitch * 0.4f, 0.25f, 1.3f), min = MathF.Min(s.W, s.H), hx = 0.415f * s.W / (0.5f * min), hz = 0.128f * s.H / (0.5f * min * MathF.Sin(0.66f));
        var cam = new Cam(s, f.Yaw * 0.35f + 0.03f * MathF.Sin(t * 0.2f), tilt, 5 + hz, 0.5f * f.Zoom, default, 0.5f + f.Yaw * 40 * k / s.W, 0.5f + 0.325f * f.Zoom + f.Pitch * 25 * k / s.H);
        for (int x = 0; x < GX; x++) // ridges and tint follow the cards
        {
            float u = x / (GX - 1f), sum = 1e-3f; _ridge[x] = 0; var tint = White * 1e-3f;
            for (int c = 0; c < Cards; c++) if (_has[c]) { float q = (u - Side(_x[c])) / 0.052f, w = MathF.Exp(-q * q * 0.5f); _ridge[x] += _load[c] * w; tint += Hue[c] * w; sum += w; }
            _tint[x] = tint / sum;
        }
        for (int z = 0; z < GZ; z++)
        {
            float v = z / (GZ - 1f), ridge = MathF.Exp(-(v - 0.42f) * (v - 0.42f) * 14);
            for (int x = 0; x < GX; x++)
            {
                float u = x / (GX - 1f), a = u * hx * 7f, b = v * hz * 7.5f, rim = Smooth(0, 0.07f, MathF.Min(u, 1 - u)) * Smooth(0, 0.14f, MathF.Min(v, 1 - v));
                float n = MathF.Sin(a * 1.7f + 1.9f * MathF.Sin(b * 1.3f + t * 0.17f)) * MathF.Cos(b * 2.1f + 1.4f * MathF.Sin(a * 0.9f - t * 0.13f)) + 0.45f * MathF.Sin(a * 4.1f - b * 2.7f + t * 0.3f);
                int i = z * GX + x;
                _high[i] = (0.30f + 0.20f * n + 0.62f * _ridge[x] * ridge + _bump[i]) * rim * grow;
                _scr[i] = cam.Project(new Vector3((u * 2 - 1) * hx, _high[i] * 0.23f * hz, (v * 2 - 1) * hz), out var p) ? new Vector2(p.X, p.Y) : new Vector2(float.NaN);
            }
        }
        // lit surface
        for (int z = 0; z < GZ; z++)
        {
            float v = z / (GZ - 1f), near = v * v * v;
            int half = z == GZ - 1 ? z - 1 : z;
            for (int x = 1; x < GX; x++)
            {
                int i = z * GX + x; float u = x / (GX - 1f), h = _high[i];
                var c = Steel * 0.012f + Violet * (0.10f * near * Hill(u, 0.30f)) + Green * (0.07f * near * Hill(u, 0.74f)) + _tint[x] * (0.05f * h * h) + _glow[i] * 0.45f;
                s.Line(_scr[i - 1].X, _scr[i - 1].Y, _scr[i].X, _scr[i].Y, c * grow, MathF.Abs(_scr[(half + 1) * GX + x].Y - _scr[half * GX + x].Y) * 0.5f);
            }
        }
        // contour lines: marching squares on the height field
        const float Gap = 0.075f; float lw = 0.40f * MathF.Max(1, k * 0.8f);
        for (int z = 0; z < GZ - 1; z++)
            for (int x = 0; x < GX - 1; x++)
            {
                int i = z * GX + x; float a = _high[i], b = _high[i + 1], c = _high[i + GX + 1], d = _high[i + GX];
                float lo = MathF.Min(MathF.Min(a, b), MathF.Min(c, d)), hi = MathF.Max(MathF.Max(a, b), MathF.Max(c, d));
                for (int n = (int)MathF.Floor(lo / Gap) + 1; n * Gap <= hi; n++)
                {
                    float l = n * Gap; int m = 0; Vector2 first = default;
                    void Cut(float h0, float h1, int j0, int j1, ref Vector4 col)
                    {
                        if (h0 < l == h1 < l) return;
                        var p = Vector2.Lerp(_scr[j0], _scr[j1], (l - h0) / (h1 - h0));
                        if (++m % 2 == 1) first = p; else s.Line(first.X, first.Y, p.X, p.Y, col, lw);
                    }
                    var ink = (Vector4.Lerp(White, _tint[x], 0.55f) * (0.10f + 0.42f * l * l + 0.05f * (n % 4 == 0 ? 2 : 0)) + _glow[i] * 1.1f) * grow;
                    Cut(a, b, i, i + 1, ref ink); Cut(b, c, i + 1, i + GX + 1, ref ink); Cut(c, d, i + GX + 1, i + GX, ref ink); Cut(d, a, i + GX, i, ref ink);
                }
            }
        for (int i = 0; i < DotN; i++)
        {
            var q = _dot[i]; float gx = q.X * (GX - 1.01f), gz = q.Y * (GZ - 1.01f); int x = (int)gx, z = (int)gz, j = z * GX + x;
            var p = Vector2.Lerp(Vector2.Lerp(_scr[j], _scr[j + 1], gx - x), Vector2.Lerp(_scr[j + GX], _scr[j + GX + 1], gx - x), gz - z);
            float tw = 0.6f + 0.4f * MathF.Sin(t * (1 + q.Z * 2) + i);
            s.Splat(p.X, p.Y, (_tint[x] * (q.Z * tw * (0.10f + 1.1f * _high[j] * _high[j])) + _glow[j] * 1.6f * tw) * (k * grow));
        }
        var edge = Steel * (0.16f * grow);
        void Edge(int a, int b) => s.Line(_scr[a].X, _scr[a].Y, _scr[b].X, _scr[b].Y, edge, 0.5f * k);
        Edge(0, GX - 1); Edge(GX - 1, GX * GZ - 1); Edge(GX * GZ - 1, GX * (GZ - 1)); Edge(GX * (GZ - 1), 0);

        if (f.TotalTokens <= 0 || f.Phase == GenPhase.Idle || s.W < 420) return; // the running count lies on the near edge of the table
        Vector2 o0 = _scr[(GZ - 3) * GX + 4], right = (_scr[(GZ - 3) * GX + 24] - o0) / 20, down = _scr[(GZ - 1) * GX + 4] - o0;
        float unit = MathF.Abs(down.Y) / Surface.GlyphH * 0.9f; right = right.LengthSquared() > 0 ? Vector2.Normalize(right) * unit * 1.5f : default;
        s.Text(Fmt.Num(f.TotalTokens, 0) + " TOKENS IN THIS ANSWER", o0, right, down / Surface.GlyphH * 0.9f, White * 0.45f);
    }

    private static float Hill(float u, float at) { float q = (u - at) / 0.17f; return MathF.Exp(-q * q); }
    /// <summary>Card position (picture fraction) to table position, 0..1.</summary>
    private static float Side(float x) => Math.Clamp((x - 0.085f) / 0.83f, 0.05f, 0.95f);

    private void Comets(Surface s, in Frame f, float k, float ch)
    {
        for (int i = 0; i < _coN;)
        {
            ref var q = ref _co[i];
            int gx = Math.Clamp((int)(Side(q.X) * GX), 2, GX - 3), gz = Math.Clamp((int)(q.Z * GZ), 2, GZ - 3);
            Vector2 a = At(_x[q.C], 0.555f) + new Vector2(0, ch + 7 * k), b = _scr[gz * GX + gx];
            var hue = Vector4.Lerp(Hue[q.C], White, 0.25f);
            q.U += f.Dt * 1.35f;
            if (q.U >= 1) { Land(gx, gz, b, Hue[q.C], k); _co[i] = _co[--_coN]; continue; }
            Vector2 P(float u) { u = MathF.Max(0, u); return new(a.X + (b.X - a.X) * u, a.Y + (b.Y - a.Y) * (0.35f * u + 0.65f * u * u)); }
            var p = P(q.U);
            for (int n = 0; n < 6; n++) { Vector2 m = P(q.U - n * 0.05f), e = P(q.U - (n + 1) * 0.05f); s.Line(m.X, m.Y, e.X, e.Y, hue * (1.3f * (1 - n / 6f)), hue * (1.3f * (1 - (n + 1) / 6f)), (2.2f - n * 0.32f) * k); }
            s.Dot(p.X, p.Y, White * 1.8f, 3.4f * k); s.Dot(p.X, p.Y, hue * 0.22f, 13 * k);
            i++;
        }
        for (int i = 0; i < _spN;)
        {
            ref var q = ref _sp[i];
            if ((q.Life -= f.Dt * 1.6f) <= 0) { _sp[i] = _sp[--_spN]; continue; }
            q.V.Y += 130 * k * f.Dt; var o = q.P; q.P += q.V * f.Dt;
            s.Line(o.X, o.Y, q.P.X, q.P.Y, q.C * q.Life, 0.5f * k); s.Dot(q.P.X, q.P.Y, q.C * (1.4f * q.Life), 1.3f * k);
            i++;
        }
    }

    private void Land(int gx, int gz, Vector2 at, Vector4 hue, float k)
    {
        for (int z = Math.Max(0, gz - 5); z <= Math.Min(GZ - 1, gz + 5); z++)
            for (int x = Math.Max(0, gx - 6); x <= Math.Min(GX - 1, gx + 6); x++)
            {
                float r = ((x - gx) * (x - gx) * 0.75f + (z - gz) * (z - gz)) / 7f, w = MathF.Exp(-r); int i = z * GX + x;
                _bump[i] = MathF.Min(0.75f, _bump[i] + 0.20f * w);
                _glow[i] = Vector4.Min(_glow[i] + hue * (0.55f * w * w), new Vector4(1.1f));
            }
        for (int n = 0; n < 7 && _spN < _sp.Length; n++) _sp[_spN++] = new Spark { P = at, V = new Vector2(R11() * 60, -20 - 65 * R01()) * k, Life = 0.6f + 0.4f * R01(), C = Vector4.Lerp(hue, White, 0.3f) };
    }
}
