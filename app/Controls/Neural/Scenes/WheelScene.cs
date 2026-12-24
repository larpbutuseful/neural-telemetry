using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A giant instrument wheel, cropped by the picture. The spikes on its rim are the last 60 seconds of tok/s and GPU load,
/// every token lights one dot in the rings, and thick arcs jump across the disc when data moves.</summary>
public sealed class WheelScene : Scene
{
    public override string Legend => "SPIKES = TOK/S + GPU, 60 S  //  1 DOT = 1 TOKEN  //  ARCS: GREEN TOKENS, WHITE PCIe, RED CPU";

    private const int Chords = 640, Hist = 120, Heads = 4, Wide = 8, Folds = 3, MaxArcs = 14, MaxFly = 96, Corona = 420, TokensPerArc = 8;
    private const byte Unlit = 255;
    private const float Sector = MathF.Tau / Folds, Pitch = 0.0080f, Inner = 0.60f, NowAt = -0.42f, Span = 1.0f; // angles in radians, radii as a fraction of the rim
    private static readonly Vector4 Green = Surface.Rgb(0x2BFF45), Leaf = Surface.Rgb(0x3E9A48), White = Surface.Rgb(0xF2F6EC), Grey = Surface.Rgb(0x8E9A90), Red = Surface.Rgb(0xFF4330), Teal = Surface.Rgb(0x3FA894);
    private static readonly Vector4[] Speed = { Red, White, Green }; // slower than the average of the request, about average, faster

    private struct Chord { public float A, B, Lum, Phase; public int Layer; public Vector4 C; }
    private struct Block { public int Ring, First, N, Lit; public float A, Len, Lum; public double Used; }
    private struct Cell { public float A, R; public byte Kind; public double Born; }
    private struct Arc { public float A, R, B, RB, Bow, Age, Life, Wide; public Vector4 C; }
    private struct Fly { public int Cell; public float U; }

    private readonly Chord[] _ch = new Chord[Chords];
    private readonly Block[] _bl;
    private readonly Cell[] _cell;
    private readonly (float A, float L)[] _corona = new (float, float)[Corona];
    private readonly Arc[] _arc = new Arc[MaxArcs];
    private readonly Fly[] _fly = new Fly[MaxFly];
    private readonly int[] _head = { -1, -1, -1, -1 };
    private readonly float[] _tps = new float[Hist], _gpu = new float[Hist], _ring = new float[Heads], _layer = new float[3];
    private readonly double[] _at = new double[Hist];
    private int _next, _arcN, _flyN, _turn, _tokArc;
    private bool _seeded;
    private double _sampleAt;
    private float _top = 1, _scan;
    private float _cx, _cy, _ro, _k, _yaw;

    public WheelScene()
    {
        for (int i = 0; i < Chords; i++)
        {
            float a = R01() * MathF.Tau, pick = R01();
            _ch[i] = new Chord
            {
                A = a, B = a + 0.9f + 1.5f * R01(), Layer = i % 3, Phase = R01() * MathF.Tau, Lum = 0.14f + 1.5f * MathF.Pow(R01(), 4),
                C = pick < 0.50f ? Leaf : pick < 0.86f ? Grey : pick < 0.93f ? Teal : Red * 0.8f,
            };
        }
        // dot-matrix blocks: they cover one sector, which repeats around the wheel, so that the tokens stay in the picture
        var blocks = new List<Block>();
        var cells = new List<Cell>();
        for (int ring = 0; ring < Heads; ring++)
            for (float a = 0, r0 = Inner + 0.018f + ring * (Wide + 2) * Pitch, step = Pitch / (r0 + Wide * 0.5f * Pitch); ;)
            {
                int rows = 5 + Rng.Next(14);
                if (a + (rows + 1) * step > Sector) break;
                int first = cells.Count;
                for (int y = 0; y < rows; y++)
                    for (int x = 0; x < Wide; x++)
                        if (R01() < 0.72f) cells.Add(new Cell { A = y * step, R = r0 + x * Pitch, Kind = Unlit });
                blocks.Add(new Block { Ring = ring, First = first, N = cells.Count - first, A = a, Len = rows * step, Lum = 0.5f + R01() });
                a += (rows + 1.6f) * step;
            }
        _bl = blocks.ToArray();
        _cell = cells.ToArray();
        for (int i = 0; i < Corona; i++) _corona[i] = (R01() * MathF.Tau, 0.02f + 0.10f * MathF.Pow(R01(), 3));
    }

    public override void Draw(Surface s, in Frame f)
    {
        float grow = Smooth(0, 1.5f, f.Age), pivot = 0.55f * s.W;
        _k = s.K;
        _ro = MathF.Min(0.95f * s.H, 0.75f * s.W) * f.Zoom * (0.75f + 0.25f * grow);
        _cx = pivot - _ro; _cy = s.H * (0.5f + 0.25f * f.Pitch);
        _yaw = f.Yaw - (1 - grow) * 1.1f;
        if (!_seeded) Seed(f);
        Simulate(s, f);

        DrawChords(s, f, grow);
        DrawRecent(s, f, grow);
        DrawArcs(s, grow);
        DrawBlocks(s, f, grow);
        DrawSpikes(s, f, grow);
    }

    private Vector2 At(float angle, float r) { var (sn, cs) = MathF.SinCos(angle); return new Vector2(_cx + cs * r * _ro, _cy + sn * r * _ro); }

    // ---------- simulation ----------
    /// <summary>Starts with the real history: the spikes are the last 60 s, the lit dots are the tokens of the latest generations.</summary>
    private void Seed(in Frame f)
    {
        _seeded = true;
        _sampleAt = f.T;
        float[] tps = f.Data.TpsHistory, gpu = f.Data.GpuHistory;
        for (int i = 0; i < Hist; i++) (_tps[i], _gpu[i], _at[i]) = (i < tps.Length ? tps[i] : 0, i < gpu.Length ? gpu[i] / 100 : 0, f.T - (Hist - i) * 0.5);
        int room = _cell.Length * 6 / 10;
        double mean = f.Data.Recent.Count > 0 ? f.Data.Recent.Average(r => r.TokPerS) : 0;
        foreach (var r in f.Data.Recent)
            for (int i = 0; i < r.CompletionTokens && room > 0; i++) Light(f.T, f.T - 8 - 40f * (1 - room-- / (_cell.Length * 0.6f)), Kind(r.TokPerS, mean, 0.12), false);
    }

    private static byte Kind(double tps, double mean, double band) => (byte)(tps < mean * (1 - band) ? 0 : tps > mean * (1 + band) ? 2 : 1);

    private void Light(double now, double born, byte kind, bool fly)
    {
        int h = _turn = (_turn + 1) % Heads;
        if (_head[h] < 0 || _bl[_head[h]].Lit >= _bl[_head[h]].N)
        {
            // next block: the one written longest ago among those well inside the picture
            int best = -1;
            for (int i = 0; i < _bl.Length; i++)
                if (_bl[i].Ring == h && MathF.Abs(BlockAngle(_bl[i])) < 0.85f && (best < 0 || _bl[i].Used + _bl[i].Lum < _bl[best].Used + _bl[best].Lum)) best = i;
            if (best < 0) return;
            ref var n = ref _bl[_head[h] = best];
            for (int i = 0; i < n.N; i++) _cell[n.First + i].Kind = Unlit;
            n.Lit = 0;
        }
        ref var b = ref _bl[_head[h]];
        int c = b.First + b.Lit++;
        b.Used = now + 1000; // any written block comes after the untouched ones
        _cell[c].Born = born; _cell[c].Kind = kind;
        if (fly && _flyN < MaxFly) _fly[_flyN++] = new Fly { Cell = _head[h] << 16 | b.Lit - 1 };
    }

    /// <summary>Centre of a block, wrapped to the sector that faces the viewer.</summary>
    private float BlockAngle(in Block b) { float a = b.A + b.Len * 0.5f + _ring[b.Ring]; return a - Sector * MathF.Round(a / Sector); }

    private void Simulate(Surface s, in Frame f)
    {
        float dt = f.Dt, busy = f.Phase == GenPhase.Idle ? 0 : 1, turn = dt * (0.022f + 0.05f * f.Gpu);
        _ring[0] += turn; _ring[1] -= turn * 0.6f; _ring[2] += turn * 0.45f; _ring[3] -= turn * 0.3f;
        _layer[0] += turn * 1.6f; _layer[1] -= turn * 1.1f; _layer[2] += turn * 0.5f;
        _scan += dt * (f.Phase == GenPhase.Prefill ? 1.5f : 0.22f);
        while (f.T - _sampleAt >= 0.5)
        {
            _sampleAt += 0.5;
            (_tps[_next], _gpu[_next], _at[_next]) = ((float)f.Tps, f.Gpu, _sampleAt);
            _next = (_next + 1) % Hist;
        }
        float top = 1;
        foreach (float v in _tps) top = MathF.Max(top, v);
        _top += (MathF.Max(top, (float)f.Tps) - _top) * (1 - MathF.Exp(-dt * 3));

        for (int i = 0; i < _arcN;) if ((_arc[i].Age += dt) > _arc[i].Life) _arc[i] = _arc[--_arcN]; else i++;
        for (int i = 0; i < _flyN;) if ((_fly[i].U += dt * 3.2f) > 1) _fly[i] = _fly[--_flyN]; else i++;
        byte kind = Kind(f.Tps, f.AvgTps, 0.04);
        for (int i = 0; i < f.Tokens; i++)
        {
            Light(f.T, f.T, kind, true);
            if (++_tokArc >= TokensPerArc) { _tokArc = 0; Jump(Green, 1.5f, 1.15f); }
        }
        for (int n = Events(2.0f * MathF.Sqrt(f.Pcie) * (0.4f + 0.6f * busy), dt); n > 0; n--) Jump(White * 0.7f, 1.7f, 0.9f);
        for (int n = Events(2.0f * MathF.Sqrt(f.Cpu) * (0.4f + 0.6f * busy), dt); n > 0; n--) Jump(Red, 1.7f, 1);
    }

    /// <summary>A new thick arc from the rim of the disc to a place inside it.</summary>
    private void Jump(Vector4 c, float life, float wide)
    {
        if (_arcN >= MaxArcs) return;
        float a = R11() * 0.72f;
        _arc[_arcN++] = new Arc { A = a, R = Inner - 0.012f, B = a + R11() * 0.55f, RB = Inner * (0.15f + 0.45f * R01()), Bow = R11() * 0.55f, Life = life * (0.8f + 0.5f * R01()), Wide = wide * (0.7f + 0.6f * R01()), C = c };
    }

    // ---------- drawing ----------
    private void DrawChords(Surface s, in Frame f, float grow)
    {
        float t = (float)f.T, hw = 0.30f * MathF.Max(1, _k * 0.75f), power = (0.40f + 0.55f * f.Gpu) * grow;
        for (int i = 0; i < Chords; i++)
        {
            ref var c = ref _ch[i];
            float w = _layer[c.Layer] + _yaw, wave = MathF.Sin(c.Phase + t * (0.5f + 1.1f * f.Gpu));
            var a = At(c.A + w, Inner - 0.004f);
            var b = At(c.B + w, Inner - 0.004f);
            var m = (a + b) * 0.5f;
            var col = c.C * (c.Lum * power * (0.75f + 0.55f * wave));
            s.Line(a.X, a.Y, m.X, m.Y, col * 1.5f, col * 0.6f, hw);
            s.Line(m.X, m.Y, b.X, b.Y, col * 0.6f, col * 1.5f, hw);
        }
        s.Ring(_cx, _cy, Inner * _ro, Leaf * (0.55f * grow), 0.5f * _k);
        s.Ring(_cx, _cy, (Inner + 0.008f) * _ro, Grey * (0.16f * grow), 0.5f * _k);
    }

    /// <summary>One bead per recent generation, newest on top: size = tokens written, red = slower than the average of the list.</summary>
    private void DrawRecent(Surface s, in Frame f, float grow)
    {
        var list = f.Data.Recent;
        int n = Math.Min(14, list.Count);
        double mean = 0;
        for (int i = 0; i < n; i++) mean += list[i].TokPerS / n;
        for (int i = 0; i < n; i++)
        {
            float a = -0.50f + 0.062f * i + 0.04f * MathF.Sin((float)f.T * 0.25f), r = (1.8f + 0.09f * MathF.Sqrt(Math.Clamp(list[i].CompletionTokens, 0, 900))) * _k * grow;
            var p = At(a * 1.25f, 0.40f + 0.0035f * i);
            if (list[i].TokPerS < mean * 0.95) s.Dot(p.X, p.Y, Red * 1.4f, r);
            else s.Ring(p.X, p.Y, r * 0.75f, White * (i == 0 ? 1.4f : 0.7f), 0.45f * _k);
        }
    }

    private void DrawArcs(Surface s, float grow)
    {
        const int Strands = 9, N = 22;
        for (int i = 0; i < _arcN; i++)
        {
            ref var q = ref _arc[i];
            float u = q.Age / q.Life, head = Smooth(0, 0.28f, u), tail = Smooth(0.72f, 1, u), lum = Smooth(0, 0.12f, u) * (1 - tail) * grow;
            Vector2 a = At(q.A, q.R), b = At(q.B, q.RB), d = b - a, nrm = new(-d.Y, d.X);
            for (int k = 0; k < Strands; k++)
            {
                float o = (k / (Strands - 1f) - 0.5f) * 0.115f * q.Wide;
                Vector2 c1 = a + d * 0.3f + nrm * (q.Bow * 0.75f + o * 1.35f), c2 = a + d * 0.72f + nrm * (q.Bow * 0.75f + o * 1.35f);
                var prev = a;
                for (int j = 1; j <= N; j++)
                {
                    float v = head * j / N;
                    var p = Surface.Bezier(a, c1, c2, b, v);
                    s.Line(prev.X, prev.Y, p.X, p.Y, q.C * (lum * (0.28f + 0.42f * v)), 0.6f * _k);
                    prev = p;
                }
            }
            var tip = Surface.Bezier(a, a + d * 0.3f + nrm * (q.Bow * 0.75f), a + d * 0.72f + nrm * (q.Bow * 0.75f), b, head);
            s.Dot(tip.X, tip.Y, q.C * (1.0f * lum), 3.5f * _k);
            s.Dot(a.X, a.Y, q.C * (0.8f * lum), 4 * _k);
        }
    }

    private void DrawBlocks(Surface s, in Frame f, float grow)
    {
        float dot = MathF.Max(1, Pitch * _ro * 0.50f), half = Pitch * _ro * 0.3f;
        for (int i = 0; i < _bl.Length; i++)
        {
            ref var b = ref _bl[i];
            float mid = BlockAngle(b) + _yaw;
            for (int fold = 0; fold < Folds; fold++) // the copies are only visible when zoomed out
            {
                float a0 = mid + fold * Sector - b.Len * 0.5f, m = 8 * Pitch * _ro;
                var c = At(mid + fold * Sector, _cell[b.First].R);
                if (c.X < -m || c.Y < -m * 2 || c.X > s.W + m || c.Y > s.H + m * 2) continue;
                float sweep = mid + fold * Sector - (_scan % 2.4f - 1.2f), scan = MathF.Exp(-sweep * sweep * 90) * (f.Phase == GenPhase.Prefill ? 5 : 1.3f);
                float dim = (0.075f + 0.05f * f.Gpu) * b.Lum * grow * (1 + scan);
                for (int j = b.First; j < b.First + b.N; j++)
                {
                    ref var e = ref _cell[j];
                    var p = At(a0 + e.A, e.R);
                    if (e.Kind == Unlit) { s.Dot(p.X, p.Y, Grey * dim * 1.6f, dot * 0.8f); s.Splat(p.X + half, p.Y, Leaf * dim * 2); continue; }
                    float age = MathF.Max(0, (float)(f.T - e.Born)), fresh = MathF.Exp(-age * 1.6f);
                    s.Dot(p.X, p.Y, Vector4.Lerp(Speed[e.Kind], Green, fresh * 0.7f) * ((0.22f + 1.1f * MathF.Exp(-age * 0.035f) + 2.4f * fresh) * (0.5f + 0.5f * b.Lum) * grow), dot * (1 + 0.7f * fresh));
                }
            }
        }
        // a token leaves the disc and lands in its dot
        for (int i = 0; i < _flyN; i++)
        {
            ref var b = ref _bl[_fly[i].Cell >> 16];
            ref var e = ref _cell[b.First + (_fly[i].Cell & 0xFFFF)];
            float a = BlockAngle(b) + _yaw - b.Len * 0.5f + e.A, u = _fly[i].U, v = 1 - (1 - u) * (1 - u), r = 0.30f + (e.R - 0.30f) * v;
            Vector2 p = At(a, r), q = At(a, MathF.Max(0.30f, r - 0.10f * (1 - u * 0.6f)));
            s.Line(q.X, q.Y, p.X, p.Y, default, Green * 2.2f, 0.7f * _k);
            s.Dot(p.X, p.Y, White * 1.6f, 2 * _k);
        }
    }

    private void DrawSpikes(Surface s, in Frame f, float grow)
    {
        const float Base = 1.035f;
        float room = MathF.Max(0.15f, (0.965f * s.W - _cx) / _ro - Base) * (0.4f + 0.6f * grow), gpuRoom = room * 0.72f, hw = 0.36f * MathF.Max(1, _k * 0.75f), slot = Span / Hist * 0.5f;
        float wheel = -(float)(f.T * Span / 60 % MathF.Tau); // the rim turns with time: a spike stays on its tick
        s.Ring(_cx, _cy, 1.0f * _ro, Leaf * (0.75f * grow), 0.6f * _k);
        s.Ring(_cx, _cy, 1.012f * _ro, Green * (0.12f * grow), 0.5f * _k);
        s.Ring(_cx, _cy, 1.03f * _ro, Grey * (0.14f * grow), 0.4f * _k);
        foreach (var (a, l) in _corona)
        {
            Vector2 p = At(a - wheel + _yaw, Base), q = At(a - wheel + _yaw, Base + l * grow);
            if (p.X > 0) s.Line(p.X, p.Y, q.X, q.Y, Leaf * 0.5f, Leaf * 0.08f, hw);
        }
        // full scale of both values, dotted
        for (int i = 0; i < 260; i++)
        {
            float a = -0.8f + i * 1.8f / 260;
            var p = At(a, Base + room); s.Splat(p.X, p.Y, Green * (0.35f * grow));
            if (f.HasGpu) { p = At(a, Base + gpuRoom); s.Splat(p.X, p.Y, Grey * (0.45f * grow)); }
        }

        int peak = -1;
        for (int i = 0; i < Hist; i++)
        {
            float age = (float)(f.T - _at[i]);
            if (age > 60.5f) continue;
            if (_tps[i] > 1 && (peak < 0 || _tps[i] > _tps[peak])) peak = i;
            float a = NowAt + age * Span / 60 + _yaw, fresh = MathF.Exp(-age * 0.8f), fade = (1 - 0.5f * age / 60) * grow;
            if (f.HasGpu) Spike(s, a + slot, Base, _gpu[i] * gpuRoom, Grey * (0.6f * fade), _gpu[i] > 0.85f ? Red : White, fade * (0.7f + fresh), hw);
            Spike(s, a, Base, Math.Min(1, _tps[i] / _top) * room, Leaf * (1.1f * fade), Green, fade * (1.1f + 1.5f * fresh), hw);
        }
        // the present: a bright needle with the live values
        float now = NowAt + _yaw - 0.012f, live = (float)Math.Clamp(f.Tps / _top, 0, 1) * room;
        Spike(s, now, 0.985f, 0.05f + live, White * (1.3f * grow), Green, 3 * grow, 0.8f * _k);
        var root = At(now, Base);
        s.Dot(root.X, root.Y, Green * (1.6f * grow), 5 * _k);

        for (int sec = 5; sec <= 60; sec += 5)
        {
            float a = NowAt + sec * Span / 60 + _yaw;
            Vector2 p = At(a, 0.985f), q = At(a, Base);
            s.Line(p.X, p.Y, q.X, q.Y, White * (0.8f * grow), 0.6f * _k);
            if (_k < 0.7f || grow < 1) continue;
            float u = MathF.Max(0.5f, 0.42f * _k);
            var (sn, cs) = MathF.SinCos(a);
            Vector2 right = new Vector2(cs, sn) * u, down = new Vector2(-sn, cs) * u;
            s.Text(sec + "s", At(a, 0.980f) - right * (Surface.GlyphW * (sec < 10 ? 2 : 3)) - down * 8, right, down, White * 0.8f);
        }
        if (grow < 0.95f) return;
        Callouts(s, f, root, peak, room, Base);
    }

    private void Spike(Surface s, float a, float r0, float len, Vector4 c, Vector4 tip, float tipLum, float hw)
    {
        len += 0.012f;
        Vector2 p = At(a, r0), q = At(a, r0 + len), e = At(a, r0 + len + 0.038f), g = At(a, r0 + len + 0.006f);
        s.Line(p.X, p.Y, q.X, q.Y, c * 1.25f, c * 0.7f, hw);
        s.Line(g.X, g.Y, e.X, e.Y, tip * tipLum, hw * 1.8f);
    }

    private void Callouts(Surface s, in Frame f, Vector2 root, int peak, float room, float rim)
    {
        float x = s.W * 0.80f, y = s.H * 0.035f;
        string speed = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", _ => "IDLE" };
        if (f.HasGpu) speed += "  GPU " + Fmt.Num(f.Gpu * 100, 0) + "%";
        s.Line(root.X, root.Y, x - 20 * _k, y + 9, Green * 0.45f, 0.4f * _k);
        s.Line(x - 20 * _k, y + 9, x, y + 9, Green * 0.45f, 0.4f * _k);
        s.Label(x, y, f.Data.Model.Length > 0 ? Short(f.Data.Model, 24) : "NO MODEL IN MEMORY", Green, LabelKind.Card, speed);
        if (peak < 0 || s.W < 420) return;
        float age = (float)(f.T - _at[peak]);
        var p = At(NowAt + age * Span / 60 + _yaw, rim + Math.Min(1, _tps[peak] / _top) * room + 0.045f);
        if (p.Y > s.H * 0.14f && p.Y < s.H - 40) s.Label(MathF.Min(p.X + 4, s.W - 130), p.Y - 7, "PEAK " + Fmt.Num(_tps[peak], 1) + " TOK/S", Green, LabelKind.Tag);
    }
}
