using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A mat of grey fibres feeding nerve bundles that squeeze down between data panels. Every fibre belongs to one panel: its colour sinks
/// deeper as that panel's load rises, and each token sends a white-hot volley down the bundles of the model.</summary>
public sealed class NerveScene : Scene
{
    public override string Legend => "1 WHITE VOLLEY = 1 TOKEN  //  COLOUR SINKS DEEPER WITH LOAD  //  BARS: TOK/S AND GPU, LAST 60 S";

    private const int Gpu = 0, Last = 1, Model = 2, Servers = 3, Vram = 4, Apps = 5, Cpu = 6, Ram = 7, Panels = 8; // column by column
    private const int N = 17, FanN = 7, PerBundle = 29, MatN = 920, NetN = 90, MatSeg = 3, MaxPulses = 1500, Slots = 120;
    private static readonly string[] Title = { "GPU", "LAST ANSWER", "MODEL", "SERVERS", "VRAM", "GPU APPS", "CPU", "RAM" };
    private static readonly Vector4[] Hue = new uint[] { 0x2FE07A, 0xFF7A2E, 0xFFD21F, 0xFF4A92, 0x2FC8FF, 0x5C7CFF, 0xFF5A3C, 0xA468FF }.Select(h => Surface.Rgb(h)).ToArray();
    private static readonly Vector4 White = Surface.Rgb(0xFFF6EC), Grey = Surface.Rgb(0xA9ABB8), Ink = Surface.Rgb(0xE8E8EC), Faint = Surface.Rgb(0x74767F), Back = Surface.Rgb(0x0B0C10), Bar = Surface.Rgb(0x24262D);

    private struct Fiber { public int P; public float Lum, Ph; }
    private struct Pulse { public int F; public float U, Spd, E; }
    private struct Chip { public int F; public float U, Spd, End; public string Text; }

    private Fiber[] _fib = [];
    private Vector2[] _base = [], _pos = [];                // N points per fibre: rest shape and this frame's screen position
    private readonly Vector2[] _mat = new Vector2[(MatN + NetN) * (MatSeg + 1)];
    private readonly float[] _matL = new float[MatN + NetN];
    private int[][] _of = [];                               // fibres of each panel
    private readonly Pulse[] _pl = new Pulse[MaxPulses], _ms = new Pulse[260];
    private readonly Chip[] _ch = new Chip[22];
    private int _plN, _msN, _chN;
    private readonly float[] _act = new float[Panels], _open = new float[Panels], _hold = new float[4], _cell = new float[100];
    private readonly bool[] _want = new bool[Panels];
    private readonly List<(string K, string V)>[] _rows = Enumerable.Range(0, Panels).Select(_ => new List<(string, string)>()).ToArray();
    private readonly Vector4[] _pal = { Hue[Ram], Hue[Vram], Hue[Model], White, Hue[Servers], Hue[Gpu], Hue[Last] };
    private int _cols = 4, _per = 2;
    private float _colW, _tw, _yStrip, _yFan, _yTop, _yEnd, _rowsAge = 9, _chipT, _valT, _flash, _z = 1, _px, _py, _w, _h, _k;
    private long _lastId = -1;

    public override void Resize(Surface s)
    {
        _w = s.W; _h = s.H; _k = s.K;
        (_cols, _per) = s.W < s.H * 0.95f ? (2, 4) : (4, 2);
        _tw = s.W * (_cols == 2 ? 0.075f : 0.052f); _colW = (s.W - (_cols + 1) * _tw) / _cols;
        _yStrip = 0.205f * s.H; _yFan = 0.232f * s.H; _yTop = 0.425f * s.H; _yEnd = 0.878f * s.H;
        _plN = _msN = _chN = 0;

        // nerve bundles: every trunk serves the panels on both of its sides
        var fib = new List<Fiber>(); var pts = new List<Vector2>();
        for (int j = 0; j <= _cols; j++)
        {
            float xt = _tw / 2 + j * (_colW + _tw), fan = (_colW + _tw) * 0.80f;
            var kin = Enumerable.Range(0, Panels).Where(p => p / _per == j || p / _per == j - 1).ToArray();
            int per = PerBundle * 4 / kin.Length * (kin.Length <= _per ? 3 : 4) / 4;
            for (int q = 0; q < kin.Length; q++)
                for (int i = 0; i < per; i++)
                {
                    int p = kin[q], row = p % _per;
                    float side = p / _per == j ? 1 : -1, slot = (q + R01() * 1.25f - 0.12f) / kin.Length * 2 - 1;
                    float xs = xt + fan * (slot + R11() * 0.06f), off = (slot * 0.62f + R11() * 0.36f) * _tw * 0.5f, ph = R01() * MathF.Tau;
                    float neck = _yTop + (R01() * 0.05f - 0.02f) * s.H, port = _yTop + (row + 0.12f + 0.80f * R01()) / _per * (_yEnd - _yTop);
                    if (port < neck + 8) port = neck + 8;
                    Vector2 a = new(xs, _yFan), d = new(xt + off, neck), b = new(xs + (d.X - xs) * 0.30f, _yFan + (neck - _yFan) * 0.45f), c = new(d.X + (xs - d.X) * 0.10f, neck - (neck - _yFan) * 0.22f);
                    for (int n = 0; n < N; n++)
                    {
                        if (n < FanN) { pts.Add(Surface.Bezier(a, b, c, d, n / (FanN - 1f))); continue; }
                        float v = (n - FanN + 1f) / (N - FanN), y = neck + (port - neck) * MathF.Min(1, v * 1.08f), rowPos = (y - _yTop) / (_yEnd - _yTop) * _per * 2;
                        float pinch = 0.62f + 0.38f * MathF.Abs(MathF.Sin(rowPos * MathF.PI)), weave = MathF.Sin(y / s.H * 26 + ph) * _tw * 0.13f;
                        float x = xt + off * pinch + weave, bend = Smooth(0.70f, 1, v);
                        pts.Add(new Vector2(x + (xt + side * _tw * 0.5f - x) * bend, y + MathF.Sin(bend * MathF.PI) * 5 * _k)); // sags, then plugs into the panel
                    }
                    fib.Add(new Fiber { P = p, Lum = 0.35f + 1.0f * MathF.Pow(R01(), 2), Ph = ph });
                }
        }
        _fib = fib.ToArray(); _base = pts.ToArray(); _pos = new Vector2[_base.Length];
        _of = Enumerable.Range(0, Panels).Select(p => Enumerable.Range(0, _fib.Length).Where(i => _fib[i].P == p).ToArray()).ToArray();

        // the mat, tied in tufts on the strip then a dim net hanging behind the fans
        for (int i = 0; i < MatN + NetN; i++)
        {
            bool net = i >= MatN;
            float tuft = ((net ? i - MatN : i) * 56 / (net ? NetN : MatN) + 0.5f) / 56 * s.W * 1.06f - 0.03f * s.W, x0 = tuft + R11() * MathF.Abs(R11()) * s.H * 0.62f;
            Vector2 a = new(x0, net ? _yFan : -0.10f * s.H * R01()), d = new(tuft + R11() * 2 * _k, net ? _yTop + 0.03f * s.H : _yStrip);
            Vector2 b = new(x0 + R11() * 0.10f * s.H, a.Y + (d.Y - a.Y) * 0.4f), c = new(tuft + (x0 - tuft) * 0.22f, a.Y + (d.Y - a.Y) * 0.78f);
            for (int n = 0; n <= MatSeg; n++) _mat[i * (MatSeg + 1) + n] = Surface.Bezier(a, b, c, d, n / (float)MatSeg);
            _matL[i] = net ? 0.03f + 0.05f * R01() : 0.025f + 0.46f * MathF.Pow(R01(), 5);
        }
    }

    private Vector2 At(float x, float y, float depth) => new((x - _w / 2) * _z + _w / 2 + _px * (0.4f + depth), (y - _h / 2) * _z + _h / 2 + _py * (0.4f + depth));

    private Vector2 On(int fibre, float u)
    {
        float q = Math.Clamp(u, 0, 0.9999f) * (N - 1); int i = (int)q;
        return Vector2.Lerp(_pos[fibre * N + i], _pos[fibre * N + i + 1], q - i);
    }

    public override void Draw(Surface s, in Frame f)
    {
        float k = _k, t = (float)f.T, grow = Smooth(0, 1.6f, f.Age);
        _z = f.Zoom; _px = Math.Clamp(f.Yaw, -2, 2) * 34 * k; _py = Math.Clamp(f.Pitch, -1.2f, 1.2f) * 30 * k;
        Simulate(f);

        float awake = f.Phase == GenPhase.Prefill ? 1.7f : f.Phase == GenPhase.Write ? 1.25f : 1, lw = 0.30f * MathF.Max(1, k * 0.8f);
        for (int i = 0; i < MatN + NetN; i++)
        {
            float sway = MathF.Sin(t * 0.7f + i) * 2.2f * k, l = _matL[i] * awake * grow;
            var a = _mat[i * (MatSeg + 1)]; a = At(a.X + sway, a.Y, 0);
            for (int n = 1; n <= MatSeg; n++)
            {
                var b = _mat[i * (MatSeg + 1) + n]; b = At(b.X + sway * (1 - n / (float)MatSeg), b.Y, 0);
                s.Line(a.X, a.Y, b.X, b.Y, Grey * (l * (0.5f + 0.2f * n)), lw);
                a = b;
            }
        }
        for (int i = 0; i < _msN; i++)
        {
            ref var q = ref _ms[i];
            float u = Math.Clamp(q.U, 0, 0.999f) * MatSeg; int n = q.F * (MatSeg + 1) + (int)u;
            Vector2 a = At(_mat[n].X, _mat[n].Y, 0), b = At(_mat[n + 1].X, _mat[n + 1].Y, 0), p = Vector2.Lerp(a, b, u - (int)u);
            s.Line(a.X, a.Y, p.X, p.Y, White * 0.05f, White * (0.8f * q.E), lw);
            s.Dot(p.X, p.Y, White * (1.8f * q.E), 1.5f * k);
        }
        Tags(s, f, t, k, grow);
        Strip(s, f, k, grow);
        Bundles(s, t, k, grow, lw);
        for (int p = 0; p < Panels; p++) Panel(s, f, p, t, k, grow);
        Status(s, f, k, grow);

        for (int i = 0; i < _chN && s.W >= 420; i++)
        {
            ref var c = ref _ch[i];
            var p = On(c.F, c.U);
            s.Label(p.X - c.Text.Length * 3.1f - 5, p.Y - 7, c.Text, Hue[_fib[c.F].P]);
        }
    }

    private void Bundles(Surface s, float t, float k, float grow, float lw)
    {
        for (int i = 0; i < _fib.Length; i++)
        {
            ref var b = ref _fib[i];
            float act = _act[b.P], fill = 0.16f + 0.86f * act, reach = grow * 1.2f, lit = b.Lum * (0.10f + 0.46f * act), dim = b.Lum * 0.11f;
            Vector2 a = default; Vector4 ca = default;
            for (int n = 0; n < N; n++)
            {
                float u = n / (N - 1f), slack = MathF.Sin(u * MathF.PI);
                var r = _base[i * N + n];
                var p = At(r.X + MathF.Sin(t * 1.3f + b.Ph + u * 5) * 1.5f * k * slack, r.Y, MathF.Min(1, u * 2.2f));
                _pos[i * N + n] = p;
                var c = Vector4.Lerp(Grey * dim, Hue[b.P] * lit, Smooth(fill + 0.07f, fill - 0.07f, u + 0.03f * MathF.Sin(t * 0.9f + b.Ph)));
                if (n > 0 && u < reach) s.Line(a.X, a.Y, p.X, p.Y, ca, c, lw * 1.15f);
                a = p; ca = c;
            }
        }
        for (int i = 0; i < _plN; i++)
        {
            ref var q = ref _pl[i];
            if (q.U <= 0) continue;
            var hue = Hue[_fib[q.F].P];
            var c = Vector4.Lerp(hue, White, 0.55f * q.E) * (q.E * (q.U > 0.34f ? 0.42f : 1.5f)); // the bundles are tight below the neck: less light each
            Vector2 p = On(q.F, q.U), m = On(q.F, q.U - 0.028f), e = On(q.F, q.U - 0.085f);
            s.Line(e.X, e.Y, m.X, m.Y, hue * 0.1f, c * 0.5f, 0.8f * k);
            s.Line(m.X, m.Y, p.X, p.Y, c * 0.6f, c, (0.6f + 0.6f * q.E) * k);
            s.Dot(p.X, p.Y, c, (1.3f + 1.1f * q.E) * k);
        }
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 3);
        var d = f.Data;
        bool busy = f.Phase != GenPhase.Idle;
        long id = d.Recent.Count > 0 ? d.Recent[0].Id : 0;
        if (id != _lastId) { if (_lastId >= 0) _flash = 1; _lastId = id; }
        _flash *= MathF.Exp(-dt * 0.35f);
        for (int p = 0; p < Panels; p++)
        {
            float to = p switch
            {
                Gpu => f.Gpu, Vram => f.Vram, Ram => f.Ram, Cpu => f.Cpu,
                Model => d.Model.Length == 0 ? 0 : f.Phase switch { GenPhase.Write => 0.95f, GenPhase.Prefill => 0.7f, _ => 0.3f },
                Servers => d.Servers.Count == 0 ? 0 : busy ? 0.75f : 0.25f,
                Apps => f.VramTotalGb > 0 ? (float)Math.Min(1, d.Procs.Sum(x => x.VramGb) / f.VramTotalGb) : 0,
                _ => id == 0 ? 0 : 0.15f + 0.8f * _flash,
            };
            _act[p] += (to - _act[p]) * ease;
            _open[p] += ((_want[p] ? 1 : 0) - _open[p]) * (1 - MathF.Exp(-dt * 5));
        }
        for (int c = 0; c < _cols; c++) // one open panel per column: the busiest, taking turns when idle
        {
            if ((_hold[c] -= dt) > 0) continue;
            int best = c * _per; float top = -9;
            for (int p = c * _per; p < (c + 1) * _per; p++)
            {
                float v = _act[p] * 0.6f + 0.5f * MathF.Sin((float)f.T * 0.33f + p * 2.4f) + (busy && p is Gpu or Model && f.Phase != GenPhase.Idle ? 1.5f : 0) + (p == Last && _flash > 0.4f ? 2.5f : 0);
                if (v > top) { top = v; best = p; }
            }
            if (!_want[best]) _hold[c] = 2.5f;
            for (int p = c * _per; p < (c + 1) * _per; p++) _want[p] = p == best;
        }
        for (int i = 0; i < _cell.Length; i++) _cell[i] *= MathF.Exp(-dt * 3.5f);
        Advance(_pl, ref _plN, dt); Advance(_ms, ref _msN, dt);
        for (int i = 0; i < _chN;) { ref var c = ref _ch[i]; if ((c.U += c.Spd * dt) < c.End) i++; else _ch[i] = _ch[--_chN]; }

        _chipT -= dt;
        int volley = f.Tps > 60 ? 4 : 8; // fast models: thinner volleys, so that none is dropped
        for (int i = 0; i < f.Tokens; i++)
        {
            float spd = 0.62f + 0.06f * R11();
            for (int n = 0; n < volley; n++) Fire(n * 4 < volley * 3 ? Model : Gpu, 0.95f, spd, 0.035f);
            _cell[Rng.Next(_cell.Length)] = 1.4f;
            if (_chipT <= 0) { _chipT = 0.22f; Ride(Model, "#" + Math.Max(1, f.TotalTokens - f.Tokens + i + 1)); }
        }
        for (int p = 0; p < Panels; p++) for (int n = Events(4 + 26 * _act[p], dt); n > 0; n--) Fire(p, 0.3f + 0.35f * R01(), 0.38f + 0.3f * R01(), 0);
        if (f.Phase == GenPhase.Prefill) for (int n = Events(130, dt); n > 0; n--) Fire(R01() < 0.6f ? Model : Ram, 0.7f, 0.8f, 0.04f);
        for (int n = Events(18 + 90 * f.Pcie + 70 * f.Cpu + (f.Phase == GenPhase.Prefill ? 260 : 0), dt); n > 0 && _msN < _ms.Length; n--)
            _ms[_msN++] = new Pulse { F = Rng.Next(MatN), Spd = 0.7f + 0.8f * R01(), E = 0.35f + 0.65f * R01() };
        if ((_valT -= dt) < 0) // other chips carry the live value of their panel
        {
            _valT = 0.42f;
            int p = Rng.Next(Panels);
            string v = p switch
            {
                Gpu when f.HasGpu => Fmt.Num(f.Gpu * 100, 0) + "%", Cpu => Fmt.Num(f.Cpu * 100, 0) + "%", Ram when f.RamGb > 0 => Gb(f.RamGb),
                Vram when f.VramGb > 0 => Gb(f.VramGb), Servers when d.Servers.Count > 0 => Short(d.Servers[Rng.Next(d.Servers.Count)], 12),
                Last when id != 0 => Fmt.Num(d.Recent[0].TokPerS, 0) + " T/S", _ => "",
            };
            if (v.Length > 0) Ride(p, v);
        }
        if ((_rowsAge += dt) > 0.2f) { _rowsAge = 0; Facts(f); }
    }

    private static void Advance(Pulse[] a, ref int n, float dt)
    {
        for (int i = 0; i < n;) if ((a[i].U += a[i].Spd * dt) < 1) i++; else a[i] = a[--n];
    }

    private void Fire(int panel, float e, float spd, float jitter)
    {
        var own = _of[panel];
        if (_plN < MaxPulses && own.Length > 0) _pl[_plN++] = new Pulse { F = own[Rng.Next(own.Length)], U = -jitter * R01(), Spd = spd * (1 + 0.05f * R11()), E = e };
    }

    private void Ride(int panel, string text)
    {
        var own = _of[panel];
        if (_chN < _ch.Length && own.Length > 0) _ch[_chN++] = new Chip { F = own[Rng.Next(own.Length)], U = 0.03f, Spd = 0.20f + 0.10f * R01(), End = 0.40f + 0.28f * R01(), Text = text };
    }

    /// <summary>The text lines of every panel. Only what was really read: a missing sensor gives no line.</summary>
    private void Facts(in Frame f)
    {
        var d = f.Data;
        foreach (var r in _rows) r.Clear();
        void Add(int p, bool ok, string key, string v) { if (ok && v.Length > 0) _rows[p].Add((key, v)); }
        Add(Gpu, f.HasGpu, "load", Fmt.Num(f.Gpu * 100, 0) + " %"); Add(Gpu, f.HasPower, "power", Fmt.Num(f.PowerW, 0) + " W"); Add(Gpu, f.HasTemp, "temp", Fmt.Num(f.TempC, 0) + " C");
        Add(Gpu, true, "card", d.Gpu.Replace("NVIDIA ", "").Replace("GeForce ", "").Replace("AMD ", "").Replace("(R)", "").Replace("(TM)", ""));
        if (d.Recent.Count > 0)
        {
            var r = d.Recent[0];
            Add(Last, true, "speed", Fmt.Num(r.TokPerS, 1) + " tok/s"); Add(Last, true, "tokens", Fmt.Num(r.CompletionTokens, 0));
            Add(Last, r.TtftMs > 0, "first token", Fmt.Num(r.TtftMs, 0) + " ms"); Add(Last, r.DurationS > 0, "took", Fmt.Num(r.DurationS, 1) + " s");
        }
        if (d.Model.Length == 0) Add(Model, true, "in memory", "none");
        Add(Model, true, "name", Short(d.Model, 40)); Add(Model, true, "size", d.Params); Add(Model, true, "quant", d.Quant); Add(Model, d.Model.Length > 0, "server", d.Provider);
        foreach (var n in d.Servers.Take(4)) { int m = d.Models.Count(x => x.Provider.Equals(n, StringComparison.OrdinalIgnoreCase)); Add(Servers, true, n, m > 0 ? m + (m == 1 ? " model" : " models") : "found"); }
        Add(Vram, f.VramTotalGb > 0, "used", Gb(f.VramGb)); Add(Vram, f.VramTotalGb > 0, "total", Gb(f.VramTotalGb)); Add(Vram, ModelFits(f), "model", Gb(d.ModelVramGb));
        foreach (var p in d.Procs.Take(4)) Add(Apps, p.VramGb > 0.01, p.Name, Gb(p.VramGb));
        Add(Cpu, true, "load", Fmt.Num(f.Cpu * 100, 0) + " %"); Add(Cpu, true, "chip", d.Cpu.Replace("AMD ", "").Replace("Intel ", "").Replace("Core ", ""));
        Add(Ram, f.RamTotalGb > 0, "used", Gb(f.RamGb)); Add(Ram, f.RamTotalGb > 0, "total", Gb(f.RamTotalGb)); Add(Ram, d.SplitKnown && d.ModelRamGb > 0, "model", Gb(d.ModelRamGb));
    }

    /// <summary>Speeds of recent answers, floating in the mat.</summary>
    private void Tags(Surface s, in Frame f, float t, float k, float grow)
    {
        if (s.W < 420) return;
        float px = MathF.Max(10, 6.4f * k) * _z;
        for (int i = 0; i < Math.Min(9, f.Data.Recent.Count); i++)
        {
            string v = Fmt.Num(f.Data.Recent[i].TokPerS, 1);
            var p = At(_w * (0.27f + 0.70f * ((i * 0.618f + 0.1f) % 1)) + MathF.Sin(t * 0.21f + i * 2) * 14 * k, _h * (0.025f + 0.10f * ((i * 0.377f + 0.2f) % 1)), 0.2f);
            float w = v.Length * px / 2 + 6;
            s.Shade(p.X - 3, p.Y - 1, w, px + 2, 0.12f);
            s.Rect(p.X - 3, p.Y - 1, w, px + 2, Bar * 1.3f);
            s.Text(v, p.X, p.Y, px, Ink * (0.75f * grow));
        }
    }

    /// <summary>Bar spectrum of the last 60 s: tokens per second in colour, GPU load behind it, on a ruler in seconds.</summary>
    private void Strip(Surface s, in Frame f, float k, float grow)
    {
        var (tps, gpu) = (f.Data.TpsHistory, f.Data.GpuHistory);
        float max = MathF.Max(1, tps.Max()), step = _w / Slots, hb = _yStrip * 0.36f * grow;
        Vector2 a = At(0, _yStrip, 0), b = At(_w, _yFan, 0);
        s.Shade(a.X, a.Y - hb * _z * 1.06f, b.X - a.X, hb * _z * 1.06f, 0.55f);
        s.Shade(a.X, a.Y, b.X - a.X, b.Y - a.Y, 0.05f);
        s.Rect(a.X, a.Y, b.X - a.X, b.Y - a.Y, Back * 1.6f);
        s.Line(a.X, a.Y, b.X, a.Y, Grey * 0.45f, 0.5f * k); s.Line(a.X, b.Y, b.X, b.Y, Grey * 0.25f, 0.5f * k);
        for (int i = 0; i < Math.Min(Slots, tps.Length); i++)
        {
            var c = _pal[(i * 5 + i / 7) % _pal.Length];
            float x = a.X + (i + 0.18f) * step * _z, w = step * 0.62f * _z, hg = hb * _z * Math.Clamp(gpu[i] / 100, 0, 1), ht = hb * _z * tps[i] / max;
            s.Rect(x, a.Y - hg, w, hg, c * 0.10f);
            s.Rect(x, a.Y - hg, w, MathF.Max(1, k), c * 0.45f);
            if (ht > 0.5f) s.Rect(x, a.Y - ht, w, ht, c * 0.75f);
            bool major = i % 10 == 0;
            s.Line(x, a.Y, x, a.Y + (b.Y - a.Y) * (major ? 0.9f : 0.3f), Grey * (major ? 0.5f : 0.22f), 0.5f);
            if (major && s.W >= 420) s.Text("-" + (Slots - i) / 2 + "s", x + 3, a.Y + (b.Y - a.Y) * 0.12f, MathF.Min((b.Y - a.Y) * 0.84f, 9 * k * _z), Faint * grow);
        }
    }

    private static string Gb(double v) => v < 1 ? Fmt.Num(v * 1024, 0) + " MB" : Fmt.Num(v, 1) + " GB";
    /// <summary>With several cards the model's total can exceed the memory of the card shown: then the split means nothing.</summary>
    private static bool ModelFits(in Frame f) => f.Data.SplitKnown && f.VramTotalGb > 0 && f.Data.ModelVramGb > 0 && f.Data.ModelVramGb <= f.VramGb + 0.5;
    private static string Fit(string v, int max) => v.Length <= max ? v : max < 3 ? "" : v[..(max - 2)] + "..";

    private void Panel(Surface s, in Frame f, int p, float t, float k, float grow)
    {
        int col = p / _per, row = p % _per;
        float sum = 0, before = 0, gap = 5 * k;
        float Share(int i) => 1 + (_per == 2 ? 1.7f : 2.6f) * _open[i];
        for (int i = col * _per; i < (col + 1) * _per; i++) { sum += Share(i); if (i < p) before += Share(i); }
        float H = _yEnd - _yTop, y0 = _yTop + H * before / sum + (row > 0 ? gap / 2 : 0) + (1 - grow) * H * 0.4f, y1 = _yTop + H * (before + Share(p)) / sum - (row < _per - 1 ? gap / 2 : 0) + (1 - grow) * H * 0.4f;
        Vector2 a = At(_tw + col * (_colW + _tw), y0, 1), b = At(_tw + col * (_colW + _tw) + _colW, y1, 1);
        float w = b.X - a.X, h = b.Y - a.Y, on = _open[p], tp = MathF.Min(_colW / 12.2f, MathF.Max(11, 9 * k)) * _z, pad = tp * 0.5f, head = tp * 1.35f, cw = tp / 2;
        var hue = Hue[p];
        if (row == 0) s.Shade(a.X, a.Y, w, MathF.Min(h, 0.08f * _h * _z), 0.03f); // only the net reaches behind the panels
        s.Rect(a.X, a.Y, w, head, Vector4.Lerp(Bar, hue * (0.30f + 0.12f * _act[p]), on) * grow);
        s.Box(a.X, a.Y, w, h, Vector4.Lerp(Grey * 0.10f, hue * 0.45f, on) * grow, 0.5f * k);
        s.Rect(a.X, b.Y - 1.5f * k, w * Math.Clamp(_act[p], 0, 1), 1.5f * k, hue * (0.8f * grow)); // load along the bottom edge
        if (s.W < 420) return;
        var ink = Ink * grow;
        s.Text(Title[p], MathF.Round(a.X + pad), MathF.Round(a.Y + tp * 0.18f), tp, ink * 1.1f);

        float y = a.Y + head + tp * 0.25f; int max = (int)((w - 2 * pad) / cw);
        foreach (var (key, val) in _rows[p])
        {
            if (y + tp > b.Y - 2) break;
            string v = Fit(val, Math.Max(6, max - Math.Min(key.Length, 6) - 1)), n = Fit(key, max - v.Length - 1);
            s.Text(n, MathF.Round(a.X + pad), MathF.Round(y), tp, Faint * grow);
            s.Text(v, MathF.Round(b.X - pad - v.Length * cw), MathF.Round(y), tp, ink * 0.85f);
            float py = y + tp / 2;
            s.Dot(a.X, py, hue * (0.5f + _act[p]), 1.8f * k); s.Dot(b.X, py, hue * (0.5f + _act[p]), 1.8f * k); // ports
            y += tp * 1.14f;
        }
        float left = b.Y - y - pad * 1.2f;
        if (left > 24 * k && on > 0.3f) Mini(s, f, p, a.X + pad * 1.4f, y + pad * 0.6f, w - pad * 2.8f, left - pad * 0.4f, t, k, Smooth(0.3f, 1, on) * grow);
    }

    /// <summary>The drawing inside an open panel.</summary>
    private void Mini(Surface s, in Frame f, int p, float x, float y, float w, float h, float t, float k, float a)
    {
        var d = f.Data; var c = Hue[p] * a; float cx = x + w / 2, cy = y + h / 2, r = MathF.Min(w, h) * 0.46f;
        switch (p)
        {
            case Model: // turning lattice, one node flashes per token
                var (sn, cs) = MathF.SinCos(t * 0.55f);
                Vector2 P(int i, out float z) { float gx = i % 5 - 2, gy = i / 25 - 1.5f, gz = i / 5 % 5 - 2; z = gz * cs - gx * sn; float q = 1 / (1 - z * 0.06f); return new(cx + (gx * cs + gz * sn) * r * 0.46f * q, cy + (gy * 0.48f + z * 0.09f) * r * q); }
                for (int i = 0; i < 100; i++)
                {
                    var n = P(i, out float z); float l = Math.Clamp(0.5f + z * 0.2f, 0.08f, 1);
                    if (i < 75) { var m = P(i + 25, out _); s.Line(n.X, n.Y, m.X, m.Y, c * (0.22f * l), 0.5f * k); }
                    if (i % 5 < 4) { var m = P(i + 1, out _); s.Line(n.X, n.Y, m.X, m.Y, c * (0.08f * l), 0.5f * k); }
                    s.Dot(n.X, n.Y, Vector4.Lerp(c, White * a, MathF.Min(1, _cell[i])) * (l * (0.7f + 2 * _cell[i])), (1.3f + 0.8f * l + 1.6f * _cell[i]) * k);
                }
                break;
            case Gpu: // load over the last 60 s
                for (int i = 0; i <= 4; i++) s.Line(x, y + h * i / 4, x + w, y + h * i / 4, Grey * (0.07f * a), 0.5f);
                float sx = w / (Slots - 1f);
                float G(int i) => y + h * (1 - Math.Clamp(d.GpuHistory[i] / 100, 0, 1));
                for (int i = 1; i < Math.Min(Slots, d.GpuHistory.Length); i++)
                {
                    s.Line(x + (i - 1) * sx, G(i - 1), x + i * sx, G(i), c * 1.1f, 0.65f * k);
                    s.Line(x + i * sx, G(i), x + i * sx, y + h, c * 0.22f, default, sx * 0.3f);
                }
                s.Dot(x + w, y + h * (1 - f.Gpu), White * (1.5f * a), 2.6f * k);
                break;
            case Vram: // one cell = the same slice of memory; the model's part is the bright one
                int nx = Math.Max(4, (int)(w / (11 * k))), ny = Math.Max(2, (int)(h / (11 * k))), used = (int)(f.Vram * nx * ny + 0.5f);
                int mod = ModelFits(f) ? (int)(Math.Min(1, d.ModelVramGb / f.VramTotalGb) * nx * ny) : 0;
                for (int i = 0; i < nx * ny; i++)
                    s.Rect(x + i % nx * w / nx, y + i / nx * h / ny, w / nx - 2 * k, h / ny - 2 * k, i < mod ? c * (0.42f + 0.16f * MathF.Sin(t * 2 + i * 1.7f) * (f.Phase == GenPhase.Idle ? 0.3f : 1)) : i < used ? c * 0.15f : Grey * (0.025f * a));
                break;
            case Ram: // tank filled to the real level
                for (float q = 0; q < w; q += 4 * k)
                {
                    float top = y + h * (1 - f.Ram) + MathF.Sin(q / k * 0.09f + t * 1.6f) * 1.8f * k + MathF.Sin(q / k * 0.041f - t) * 2 * k;
                    s.Line(x + q, top, x + q, y + h, c * 0.75f, c * 0.06f, 0.8f * k); s.Dot(x + q, top, c * 1.3f, 1.6f * k);
                }
                s.Box(x, y, w, h, Grey * (0.07f * a));
                break;
            case Cpu: // dial: lit ticks = load
                for (int i = 0; i < 60; i++)
                {
                    var (q, e) = MathF.SinCos(i * MathF.Tau / 60); bool lit = i < f.Cpu * 60;
                    s.Line(cx + q * r * 0.74f, cy - e * r * 0.74f, cx + q * r, cy - e * r, lit ? c * 1.3f : Grey * (0.12f * a), 0.8f * k);
                }
                for (int i = 0; i < 3; i++) for (int n = 0; n < 9; n++) { var (q, e) = MathF.SinCos(t * (1.4f - i * 0.8f) * (0.4f + f.Cpu) + n * 0.12f + i * 2); s.Dot(cx + q * r * (0.58f - i * 0.17f), cy + e * r * (0.58f - i * 0.17f), c * (0.12f * n), 1.6f * k); }
                break;
            case Servers: // one satellite per server found
                s.Ring(cx, cy, r * 0.8f, c * 0.2f, 0.5f * k, 0.62f); s.Dot(cx, cy, White * a, 4 * k);
                for (int i = 0; i < d.Servers.Count; i++)
                {
                    var (q, e) = MathF.SinCos(t * 0.4f + i * MathF.Tau / d.Servers.Count); float ex = cx + q * r * 0.8f, ey = cy + e * r * 0.5f, u = (t * 0.6f + i * 0.37f) % 1;
                    s.Line(cx, cy, ex, ey, c * 0.5f, 0.5f * k); s.Dot(cx + (ex - cx) * u, cy + (ey - cy) * u, White * a, 1.8f * k);
                    s.Dot(ex, ey, c * 1.3f, 4 * k); s.Ring(ex, ey, 7 * k, c * 0.6f, 0.5f * k);
                }
                break;
            case Apps: // circle area = VRAM of the program
                double big = d.Procs.Count > 0 ? d.Procs.Max(q => q.VramGb) : 0; float at = x;
                for (int i = 0; i < Math.Min(6, d.Procs.Count) && big > 0; i++)
                {
                    float rad = r * 0.9f * (float)Math.Sqrt(d.Procs[i].VramGb / big); if (rad < 1 || at + 2 * rad > x + w) break;
                    for (int n = 0; n < 4; n++) s.Ring(at + rad, cy, rad * (1 - n * 0.22f), c * (0.7f - n * 0.16f), 0.5f * k, 1);
                    s.Dot(at + rad, cy, c * 0.35f, rad); at += 2 * rad + 5 * k;
                }
                break;
            default: // recent answers, newest on top: white = wait for the first token, colour = writing
                int m2 = Math.Min(Math.Max(1, (int)(h / (8 * k))), d.Recent.Count); double longest = 0.1;
                for (int i = 0; i < m2; i++) longest = Math.Max(longest, d.Recent[i].DurationS);
                for (int i = 0; i < m2; i++)
                {
                    float yy = y + i * h / m2, full = w * (float)Math.Clamp(d.Recent[i].DurationS / longest, 0, 1), wait = Math.Min(full, w * (float)Math.Max(0, d.Recent[i].TtftMs / 1000 / longest)), fade = 1 - 0.6f * i / m2;
                    s.Rect(x, yy, wait, h / m2 * 0.55f, White * (0.7f * a * fade)); s.Rect(x + wait, yy, full - wait, h / m2 * 0.55f, c * (0.55f * fade));
                    s.Line(x + full, yy, x + w, yy, Grey * (0.05f * a), 0.5f);
                }
                break;
        }
    }

    private void Status(Surface s, in Frame f, float k, float grow)
    {
        Vector2 a = At(_tw, _h * 0.890f, 1), b = At(_w - _tw, _h * 0.938f, 1);
        float h = b.Y - a.Y, tp = MathF.Min(h * 0.86f, MathF.Max(11, 8.6f * k) * _z);
        var c = f.Phase switch { GenPhase.Write => Hue[Model], GenPhase.Prefill => Hue[Ram], _ => Grey * 0.5f };
        s.Shade(a.X, a.Y, b.X - a.X, h, 0.03f); s.Rect(a.X, a.Y, b.X - a.X, h, Back * grow); s.Box(a.X, a.Y, b.X - a.X, h, c * (0.45f * grow), 0.5f * k);
        if (s.W < 420) return;
        string l = f.Phase switch
        {
            GenPhase.Write => "WRITING  " + Fmt.Num(f.Tps, 1) + " tok/s", GenPhase.Prefill => "READING THE PROMPT" + (f.PromptTokens > 0 ? "  " + Fmt.Num(f.PromptTokens, 0) + " tokens" : ""),
            _ => f.Data.Model.Length > 0 ? "READY  " + Fit(Short(f.Data.Model, 60), 40) : "NO MODEL IN MEMORY",
        }, r = f.Phase == GenPhase.Write && f.TotalTokens > 0 ? Fmt.Num(f.TotalTokens, 0) + " tokens so far" : "";
        s.Text(l, a.X + tp * 0.6f, a.Y + (h - tp) / 2, tp, Vector4.Lerp(Ink, c, 0.4f) * grow);
        s.Text(r, b.X - tp * 0.6f - r.Length * tp / 2, a.Y + (h - tp) / 2, tp, Ink * (0.8f * grow));
    }
}
