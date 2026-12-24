using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>
/// The network as a spine: columns of nodes joined by thousands of silky links. The inputs on the left are the real signals of this PC and
/// light their own links; every token is one pass from left to right. Now and then one node takes the focus and the rest steps back.
/// </summary>
public sealed class LayersScene : Scene
{
    public override string Legend => "LEFT = LIVE INPUTS, THEIR LINKS GLOW WITH THE LOAD  //  1 PASS LEFT TO RIGHT = 1 TOKEN";

    private const int Cols = 5, Seg = 22, MaxPass = 320, Fan = 9, SparkN = 420, Spine = 1;
    // columns: x and half height in half widths / half heights, number of nodes
    private static readonly (float X, float H, int N)[] Col = { (-0.66f, 0.60f, 24), (-0.16f, 1.14f, 34), (0.24f, 0.36f, 20), (0.57f, 0.84f, 22), (0.86f, 0.34f, 14) };
    private static readonly Vector4 Copper = Surface.Rgb(0xD05E2A), Cream = Surface.Rgb(0xFFDDB8), White = Surface.Rgb(0xFFF4E4), Gold = Surface.Rgb(0xFFC23A);

    private struct Pass { public float T; public int A, B, C, D; public uint Seed; }
    private struct Spark { public int Link; public float U, Spd, L; }

    private readonly int[] _first = new int[Cols + 1];                               // index of the first node of each column
    private readonly (int A, int B, int G, Vector4 C)[] _links;
    private readonly int[] _gap = new int[Cols];                                     // index of the first link of each gap
    private readonly float[] _off, _hot, _bx = new float[Seg + 1], _by = new float[Seg + 1], _end = new float[Seg + 1], _heat = new float[Cols - 1];
    private readonly Vector3[] _p;
    private readonly Pass[] _pass = new Pass[MaxPass];
    private readonly Spark[] _sp = new Spark[SparkN];
    private readonly (string Text, float Load)[] _in = new (string, float)[24];
    private int _passN, _inN, _stride = 1, _focus = 18;
    private float _env, _cycle, _sinceHop, _top = 0.6f, _bottom = 0.6f, _inX;

    public LayersScene()
    {
        for (int c = 0; c < Cols; c++) _first[c + 1] = _first[c] + Col[c].N;
        _p = new Vector3[_first[Cols]]; _off = new float[_p.Length]; _hot = new float[_p.Length];
        for (int i = 0; i < _off.Length; i++) _off[i] = R11();
        var links = new List<(int, int, int, Vector4)>();
        for (int g = 0; g < Cols - 1; g++)
        {
            _gap[g] = links.Count;
            for (int a = _first[g]; a < _first[g + 1]; a++)
                for (int b = _first[g + 1]; b < _first[g + 2]; b++) if (R01() < 0.83f)
                    links.Add((a, b, g, Vector4.Lerp(Copper, Cream, MathF.Pow(R01(), 1.6f)) * (0.18f + 2.6f * MathF.Pow(R01(), 5))));
        }
        _links = links.ToArray();
        _gap[Cols - 1] = _links.Length;
        for (int i = 0; i <= Seg; i++)                                               // one S shape shared by all links
        {
            float u = i / (float)Seg, v = 1 - u;
            _bx[i] = 3 * v * v * u * 0.62f + 3 * v * u * u * 0.38f + u * u * u;
            _by[i] = u * u * (3 - 2 * u);
            _end[i] = 0.55f + 1.5f * MathF.Pow(MathF.Abs(2 * u - 1), 5);             // links shine where they meet a node
        }
        for (int i = 0; i < SparkN; i++) _sp[i] = new Spark { Link = Rng.Next(_links.Length), U = R01(), Spd = 0.03f + 0.09f * R01(), L = 0.25f + 1.2f * MathF.Pow(R01(), 3) };
    }

    public override void Resize(Surface s)
    {
        // the readout of the dashboard covers the first 110 px: the input labels start below it
        _top = MathF.Min(0.60f, 1 - 2 * 118f / s.H); _bottom = 0.60f;
        if (s.W < 420 || _top < 0.1f) _top = 0.60f; else if (_top < 0.6f) _bottom = 0.76f;
        // room for the labels on narrow windows
        _inX = Math.Clamp(2 * (122 + (s.W >= 480 ? 27 : 7) * s.K) / s.W - 1, Col[0].X, -0.40f);
        float pitch = s.H * 0.5f * (_top + _bottom) / (Col[0].N - 1);
        _stride = Math.Max(1, (int)MathF.Ceiling(11.5f / pitch));                    // small windows: one input drives several nodes
    }

    private Vector2 On(int a, int b, float u)
    {
        float r = Math.Clamp(u, 0, 1) * Seg;
        int i = Math.Min((int)r, Seg - 1);
        Vector3 p = _p[a], q = _p[b];
        float x = _bx[i] + (_bx[i + 1] - _bx[i]) * (r - i), y = _by[i] + (_by[i + 1] - _by[i]) * (r - i);
        return new Vector2(p.X + (q.X - p.X) * x, p.Y + (q.Y - p.Y) * y);
    }

    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, t = (float)(f.T % 3600), grow = Smooth(0, 1.6f, f.Age), m = MathF.Min(s.W, s.H), ax = s.W / m, ay = s.H / m;
        Inputs(f);
        Simulate(f);
        var cam = new Cam(s, 0.10f * MathF.Sin(t * 0.17f) + f.Yaw, 0.04f * MathF.Sin(t * 0.23f) + f.Pitch, 4.6f, 0.5f * f.Zoom);
        for (int c = 0; c < Cols; c++)
            for (int i = _first[c]; i < _first[c + 1]; i++)
            {
                float v = 1 - 2 * (i - _first[c]) / (Col[c].N - 1f), h = Col[c].H * (1 + 0.05f * MathF.Sin(t * 0.4f + c * 2));
                float y = (c == 0 ? (_top - _bottom + v * (_top + _bottom)) * 0.5f : v * h) * (0.25f + 0.75f * grow) + (c == 0 ? 0 : 0.22f * h / Col[c].N * MathF.Sin(t * 0.5f + _off[i] * 5));
                _p[i] = cam.Project(new Vector3((c == 0 ? _inX : Col[c].X) * ax * (0.4f + 0.6f * grow), y * ay, 0.10f * MathF.Sin(c * 2.1f + v * 2)), out var p) ? p : new Vector3(float.NaN);
            }

        Links(s, grow, t);
        Passes(s, k);
        FocusFan(s, k, grow, t);

        for (int i = 0; i < SparkN; i++)
        {
            ref var q = ref _sp[i];
            var (a, b, _, _) = _links[q.Link];
            var at = On(a, b, q.U);
            float l = q.L * MathF.Sin(q.U * MathF.PI) * grow;
            if (q.L > 0.6f) s.Dot(at.X, at.Y, White * l, 1.5f * k); else s.Splat(at.X, at.Y, Cream * (l * 3));
        }

        // nodes; the spine also has its two rails and the ribs that hold the links
        for (int c = 0; c < Cols; c++)
            for (int i = _first[c]; i < _first[c + 1]; i++)
            {
                var p = _p[i];
                float hot = MathF.Min(1.5f, _hot[i]), l = (c == 0 && i / _stride < _inN ? 0.8f + _in[i / _stride].Load : 0.9f) * (1 - 0.35f * _env) * grow;
                s.Dot(p.X, p.Y, Vector4.Lerp(White, Gold, MathF.Min(1, hot)) * (l + 1.6f * hot), (2.1f + 1.3f * hot) * k * p.Z);
            }
        float rail = 13 * k * f.Zoom;
        for (int d = -1; d <= 1; d += 2)
        {
            Vector3 a = _p[_first[Spine]], b = _p[_first[Spine + 1] - 1];
            s.Line(a.X + d * rail, a.Y, b.X + d * rail, b.Y, Copper * (0.5f * grow), 0.5f);
        }
        Annotate(s, f, k, grow, t);
    }

    /// <summary>The real signals behind the input nodes, strongest facts first. The load (0..1) lights the links of the input.</summary>
    private void Inputs(in Frame f)
    {
        _inN = 0;
        int max = _in.Length / _stride;
        void Add(string text, double load) { if (_inN < max) _in[_inN++] = (text, (float)Math.Clamp(load, 0, 1)); }
        var d = f.Data;
        if (f.PromptTokens > 0) Add("prompt " + f.PromptTokens + " tok", f.Phase == GenPhase.Prefill ? 1 : 0.25);
        if (f.HasGpu) Add("gpu " + Fmt.Num(f.Gpu * 100, 0) + "%", f.Gpu);
        if (f.VramTotalGb >= 2) Add("vram " + Fmt.Num(f.VramGb, 1) + " GB", f.Vram);
        if (f.RamTotalGb > 0) Add("ram " + Fmt.Num(f.RamGb, 1) + " GB", f.Ram);
        Add("cpu " + Fmt.Num(f.Cpu * 100, 0) + "%", f.Cpu);
        if (f.HasPower) { Add("mem bus " + Fmt.Num(f.MemCtrl * 100, 0) + "%", f.MemCtrl); Add("power " + Fmt.Num(f.PowerW, 0) + " W", f.Power); }
        if (f.HasTemp) Add("temp " + Fmt.Num(f.TempC, 0) + " C", f.TempC / 100);
        if (f.HasPcie) { Add("pcie in " + Fmt.Num(f.RxMBs, 0) + " MB/s", f.Pcie); Add("pcie out " + Fmt.Num(f.TxMBs, 0) + " MB/s", f.Pcie * 0.7); }
        if (d.Params.Length > 0) Add("params " + d.Params, 0.3);
        if (d.Quant.Length > 0) Add("quant " + d.Quant, 0.3);
        foreach (var x in d.Servers) Add(Short(x, 16), 0.3);
        foreach (var x in d.Procs) if (x.VramGb >= 0.05) Add(Short(x.Name, 11) + " " + Fmt.Num(x.VramGb, 1) + " GB", f.VramTotalGb > 0 ? x.VramGb / f.VramTotalGb : 0);
        foreach (var x in d.Models) if (!x.Active) Add(Short(x.Name, 16), 0.1);
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt;
        bool write = f.Phase == GenPhase.Write, read = f.Phase == GenPhase.Prefill;
        for (int g = 0; g < _heat.Length; g++) _heat[g] += ((read ? 1.3f - 0.45f * g : write ? 0.40f + 0.12f * g : 0) - _heat[g]) * (1 - MathF.Exp(-dt * 3));
        for (int i = 0; i < _hot.Length; i++) _hot[i] *= MathF.Exp(-dt * 5);

        for (int i = 0; i < _passN;)
        {
            ref var q = ref _pass[i];
            int was = (int)q.T;
            q.T += dt * 3.8f;                                                        // about one second from the first column to the last
            if ((int)q.T > was) _hot[Math.Min((int)q.T, 4) switch { 1 => q.A, 2 => q.B, 3 => q.C, _ => q.D }] += 0.9f;
            if (q.T >= Cols - 1) _pass[i] = _pass[--_passN]; else i++;
        }
        int Any(int c) => _first[c] + Rng.Next(Col[c].N);
        for (int n = 0; n < f.Tokens && _passN < MaxPass; n++) _pass[_passN++] = new Pass { T = -0.12f * n, A = Any(1), B = Any(2), C = Any(3), D = Any(4), Seed = (uint)Rng.Next() };

        for (int i = 0; i < SparkN; i++)
        {
            ref var q = ref _sp[i];
            if ((q.U += q.Spd * (1 + 3 * f.Gpu + (read ? 5 : 0)) * dt) >= 1) { q.U = 0; q.Link = read ? Rng.Next(_gap[1]) : Rng.Next(_links.Length); }
        }

        // the focus holds for a while, then the whole network comes back; while writing, tokens move it (at most every 0.8 s)
        _cycle = (_cycle + dt) % 7.5f; _sinceHop += dt;
        bool on = _cycle > 3.8f && !read;
        _env += ((on ? 1 : 0) - _env) * (1 - MathF.Exp(-dt * 5));
        if (_sinceHop > (write ? 0.8f : 3.5f) && (write ? f.Tokens > 0 : _env < 0.05f)) { _sinceHop = 0; _focus = _first[Spine] + 6 + Rng.Next(Col[Spine].N - 12); }
    }

    private void Links(Surface s, float grow, float t)
    {
        float dim = (1 - 0.80f * _env) * grow * 0.15f;
        Span<float> tide = stackalloc float[Seg + 1];
        for (int g = 0; g < Cols - 1; g++)
        {
            for (int i = 0; i <= Seg; i++) tide[i] = _end[i] * (0.75f + 0.25f * MathF.Sin((g + _bx[i]) * 2.6f - t * 1.1f)) * (1 + 1.1f * _heat[g]) * dim;
            float white = MathF.Min(0.7f, 0.4f * _heat[g]);
            for (int l = _gap[g]; l < _gap[g + 1]; l++)
            {
                var (a, b, _, col) = _links[l];
                if (g == 0 && a / _stride is var n) col *= n < _inN ? 0.45f + 1.5f * _in[n].Load : 0.35f;
                col = Vector4.Lerp(col, White * (col.X * 0.9f), white);
                Vector3 p = _p[a], q = _p[b];
                if (!(p.Z > 0 && q.Z > 0)) continue;                                 // behind the camera
                float dx = q.X - p.X, dy = q.Y - p.Y, ph = l * 0.618f % 1, x0 = p.X, y0 = p.Y;
                var c0 = col * tide[0];
                for (int i = 1; i <= Seg; i++)
                {
                    float x1 = p.X + dx * _bx[i], y1 = p.Y + dy * _by[i];
                    var c1 = col * tide[i];
                    // points 1.5 px apart instead of Line: the same hairline at a third of the cost, and there are thousands (ph: not all on one grid)
                    if (MathF.Max(y0, y1) > 0 && MathF.Min(y0, y1) < s.H && MathF.Max(x0, x1) > 0 && MathF.Min(x0, x1) < s.W)
                    {
                        int steps = (int)(MathF.Max(MathF.Abs(x1 - x0), MathF.Abs(y1 - y0)) / 1.5f) + 1;
                        float inv = 1f / steps, sx = (x1 - x0) * inv, sy = (y1 - y0) * inv;
                        var sc = (c1 - c0) * inv;
                        for (int j = 0; j < steps; j++) { s.Splat(x0 + sx * ph, y0 + sy * ph, c0); x0 += sx; y0 += sy; c0 += sc; }
                    }
                    x0 = x1; y0 = y1; c0 = c1;
                }
            }
        }
    }

    /// <summary>One token: a front of light that gathers into a node, fans out to the next column and ends in one output.</summary>
    private void Passes(Surface s, float k)
    {
        int fan = _passN > 60 ? 3 : Fan;                                             // very fast models: thinner passes, still one per token
        for (int i = 0; i < _passN; i++)
        {
            ref var q = ref _pass[i];
            if (q.T < 0) continue;
            int g = Math.Min((int)q.T, Cols - 2);
            float u = q.T - g, fade = 0.55f * (1 - 0.6f * _env);
            int to = g switch { 0 => q.A, 1 => q.B, 2 => q.C, _ => q.D }, from = g switch { 1 => q.A, 2 => q.B, _ => q.C };
            for (int n = 0; n < fan; n++)
            {
                int o = (int)((q.Seed >> n) % (uint)Col[g].N + n * 5) % Col[g].N + _first[g], a = n == 0 && g > 0 ? from : o;
                var prev = On(a, to, u - 0.42f);
                for (int j = 1; j <= 7; j++)
                {
                    var at = On(a, to, u - 0.42f + 0.06f * j);
                    s.Line(prev.X, prev.Y, at.X, at.Y, White * (fade * (j - 1) / 7f), White * (fade * j / 7f), (n == 0 ? 0.8f : 0.45f) * k * 0.8f);
                    prev = at;
                }
                s.Dot(prev.X, prev.Y, Gold * 1.3f, 1.8f * k);
            }
        }
    }

    private void FocusFan(Surface s, float k, float grow, float t)
    {
        if (_env < 0.02f) return;
        for (int side = 0; side < 2; side++)
            for (int i = _first[side * 2]; i < _first[side * 2 + 1]; i++)
            {
                var (a, b) = side == 0 ? (i, _focus) : (_focus, i);
                var prev = On(a, b, 0);
                for (int j = 1; j <= Seg; j++)
                {
                    var at = On(a, b, j / (float)Seg);
                    float run = 0.5f + 0.5f * MathF.Sin((side + j / (float)Seg) * 7 - t * 4 + _off[i]);
                    s.Line(prev.X, prev.Y, at.X, at.Y, White * (_env * (0.38f + 0.45f * run * run)), 0.42f * MathF.Max(1, k * 0.9f));
                    prev = at;
                }
            }
        var p = _p[_focus];
        s.Dot(p.X, p.Y, Gold * (3 * _env), 8.5f * k); s.Dot(p.X, p.Y, Gold * (0.16f * _env), 34 * k);
        s.Ring(p.X, p.Y, 13 * k, Gold * (0.5f * _env), 0.5f * k);
    }

    private void Annotate(Surface s, in Frame f, float k, float grow, float t)
    {
        if (grow < 0.9f || s.W < 420) return;
        for (int n = 0; n < _inN; n++)
        {
            var p = _p[n * _stride];
            float w = s.W >= 480 ? 20 * k : 0, x = p.X - 7 * k - w, amp = (0.6f + 2.6f * _in[n].Load) * k, y = p.Y;
            for (int j = 1; j <= 12 && w > 0; j++)                                            // small wave: its height is the load
            {
                float y1 = p.Y + amp * MathF.Sin(j * 1.05f - t * (2 + 5 * _in[n].Load) + n);
                if (j > 1) s.Line(x + (j - 1) * w / 12, y, x + j * w / 12, y1, Copper * (0.7f + _in[n].Load), 0.5f);
                y = y1;
            }
            s.Label(x - _in[n].Text.Length * 5.4f - 12, p.Y - 7, _in[n].Text, Cream, LabelKind.Dim);
        }
        var o = _p[_first[4]];
        if (f.TotalTokens > 0) s.Label(o.X - 50, o.Y - 46, "OUTPUT", Cream, LabelKind.Card, f.TotalTokens + " TOKENS");
        var g = _p[_first[2]];
        if (s.W >= 560 && f.HasGpu && f.Data.Gpu.Length > 0) s.Label(g.X - 60, g.Y - 46, Short(f.Data.Gpu, 24), Copper, LabelKind.Card, "LOAD " + Fmt.Num(f.Gpu * 100, 0) + "%");
        if (f.Data.Model.Length == 0) return;
        string name = Short(f.Data.Model), state = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", _ => "IN MEMORY" };
        s.Label(_p[_first[Spine]].X - name.Length * 3.3f - 8, s.H * 0.90f - 28, name, Gold, LabelKind.Card, state);
    }
}
