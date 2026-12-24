using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A city as a laser scanner sees it, made only of points. Central towers are the installed models, the blocks around them past answers, the two outer rings VRAM and RAM.</summary>
public sealed class CityScene : Scene
{
    public override string Legend => "TOWER HEIGHT = MODEL SIZE  //  BLOCKS = TOK/S OF PAST ANSWERS  //  1 GOLD LIGHT = 1 TOKEN";

    private const int N = 17, Mid = N / 2, Lots = N * N, MaxPt = 130000, GroundN = 15000, CarN = 520, MaxTok = 260, MaxTowers = 9;
    private const float Pitch = 0.27f, Edge = (Mid + 0.5f) * Pitch;
    private enum Use : byte { Filler, Model, Answer, Vram, Ram }

    private static readonly Vector4 White = Surface.Rgb(0xE9EAF6), Violet = Surface.Rgb(0xB3A2FF), Teal = Surface.Rgb(0x6FE6DC), Gold = Surface.Rgb(0xFFC04A), Dim = Surface.Rgb(0x9AA0C0);
    private static readonly float[] FaceLum = { 1.0f, 0.62f, 0.80f, 0.42f, 1.7f }; // +x, -x, +z, -z, roof: a fixed sun gives the blocks a shape
    private static readonly Vector3[] Normal = { new(1, 0, 0), new(-1, 0, 0), new(0, 0, 1), new(0, 0, -1), new(0, 1, 0) };
    private static readonly (int A, int B)[] Edges = { (0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7) };

    private struct Lot { public Use Use; public int Item, Order; public float X, Z, W, D, H, To, Lum, LumTo, Low; public Vector4 Col; }
    private struct Block { public int Lot, P0, P1, P2, P3, P4, P5; public float W, D, Y0, Y1; } // Y0, Y1: fractions of the lot's height
    private struct Tok { public float Y, A, Spd; }
    private struct Car { public float Lane, U, Spd; public bool AlongX; }

    private readonly Lot[] _lot = new Lot[Lots];
    private readonly List<Block> _blk = new(Lots * 3);
    private readonly Vector3[] _pt = new Vector3[MaxPt], _ground = new Vector3[GroundN]; // points: x, z from the centre of the lot, y as a fraction of the block
    private readonly float[] _pl = new float[MaxPt], _key = new float[Lots * 3], _lotScan = new float[Lots];
    private readonly int[] _ord = new int[Lots * 3], _byRing;
    private readonly Tok[] _tok = new Tok[MaxTok];
    private readonly Car[] _car = new Car[CarN];
    private readonly Vector2[] _corner = new Vector2[8];
    private readonly List<Vector4> _placed = new();
    private int _tokN, _active = -1, _last = -1, _sig;
    private float _spin = 0.62f, _scan = -Edge, _rise, _flash, _wave = 9;
    private uint _seed;
    private StageData? _data;

    public CityScene()
    {
        for (int i = 0; i < Lots; i++)
        {
            int gx = i % N - Mid, gz = i / N - Mid;
            _lot[i] = new Lot { X = gx * Pitch, Z = gz * Pitch, W = Pitch * (0.56f + 0.22f * R01()), D = Pitch * (0.56f + 0.22f * R01()), Low = 0.05f + 0.16f * R01() * R01() };
        }
        // lots by distance from the centre, each ring clockwise: 9 towers, 40 answers, then the memory rings
        _byRing = Enumerable.Range(0, Lots).OrderBy(Ring).ThenBy(i => MathF.Atan2(_lot[i].Z, _lot[i].X)).ToArray();
        for (int i = 0; i < Lots; i++) _lot[_byRing[i]].Order = i;
        for (int i = 0; i < GroundN; i++)
        {
            float a = R11() * Edge * 1.12f, b = (Rng.Next(N + 1) - N / 2f) * Pitch + 0.006f * R11();
            _ground[i] = i % 5 == 0 ? new Vector3(a, 0, R11() * Edge * 1.12f) : i % 2 == 0 ? new Vector3(a, 0, b) : new Vector3(b, 0, a);
        }
        for (int i = 0; i < CarN; i++) _car[i] = new Car { Lane = (Rng.Next(N + 1) - N / 2f) * Pitch + (R01() < 0.5f ? -0.012f : 0.012f), U = R01(), Spd = (0.05f + 0.10f * R01()) * (R01() < 0.5f ? -1 : 1), AlongX = R01() < 0.5f };
    }

    private static int Ring(int i) => Math.Max(Math.Abs(i % N - Mid), Math.Abs(i / N - Mid));

    // ---------- plan of the city ----------
    private float Rand() { _seed ^= _seed << 13; _seed ^= _seed >> 17; _seed ^= _seed << 5; return (_seed & 0xFFFFFF) / 16777216f; }

    /// <summary>Gives every lot its meaning and scatters the points again. Runs only when the models or the past answers change.</summary>
    private void Plan(StageData d)
    {
        var models = d.Models.Where(m => m.SizeGb > 0).OrderByDescending(m => m.Active).ThenByDescending(m => m.SizeGb).Take(MaxTowers).OrderByDescending(m => m.SizeGb).ToArray();
        double top = models.Length > 0 ? models[0].SizeGb : 1, fast = Math.Max(1, d.Recent.Count > 0 ? d.Recent.Max(r => r.TokPerS) : 1);
        bool city = models.Length > 0;
        _active = _last = -1;
        for (int i = 0; i < Lots; i++)
        {
            ref var l = ref _lot[_byRing[i]];
            int ring = Ring(_byRing[i]);
            l.Use = Use.Filler; l.Item = -1; l.Col = Dim; l.LumTo = 0.55f; l.To = l.Low * (city ? 0.75f : 3.0f - 0.27f * ring);
            if (!city) continue;
            if (ring == 4) { l.Use = Use.Vram; l.Item = i - 49; l.Col = Vector4.Lerp(White, Teal, 0.55f); }
            else if (ring == 5) { l.Use = Use.Ram; l.Item = i - 81; l.Col = Vector4.Lerp(White, Violet, 0.75f); }
        }
        for (int i = 0; i < models.Length; i++)
        {
            int at = i == 0 ? _byRing[0] : _byRing[1 + (i * 3 - 3 + (i - 1) / 3) % 8]; // spread around the tallest one
            ref var l = ref _lot[at];
            bool on = models[i].Active;
            l.Use = Use.Model; l.Item = Array.FindIndex(d.Models.ToArray(), m => ReferenceEquals(m, models[i])); l.Col = on ? Gold : White; l.LumTo = on ? 1.5f : 1.15f;
            l.To = 1.30f * MathF.Max(0.08f, (float)(models[i].SizeGb / top));
            if (on && (_active < 0 || models[i].Name == d.Model)) _active = at; // several can be loaded: the lights climb the current one
        }
        if (city)
            for (int i = Math.Min(d.Recent.Count, 40) - 1; i >= 0; i--) // an answer keeps its lot: the id decides, the newest wins
            {
                int at = _byRing[9 + (int)(((d.Recent[i].Id * 11) % 40 + 40) % 40)];
                ref var l = ref _lot[at];
                l.Use = Use.Answer; l.Item = i; l.Col = Vector4.Lerp(White, Violet, 0.55f); l.LumTo = 0.95f; l.To = 0.04f + 0.62f * (float)Math.Clamp(d.Recent[i].TokPerS / fast, 0, 1);
                if (i == 0) _last = at;
            }
        Scatter();
    }

    private void Scatter()
    {
        _blk.Clear();
        float area = 0;
        for (int i = 0; i < Lots; i++)
        {
            ref var l = ref _lot[i];
            float w = l.W / 2, d = l.D / 2, h = Nominal(l);
            if (l.Use == Use.Model) w = d = Pitch * 0.40f;
            int tiers = h > 0.95f ? 3 : h > 0.42f ? 2 : 1;
            for (int t = 0; t < tiers; t++)
            {
                float s = 1 - 0.24f * t, y0 = t == 0 ? 0 : t == 1 ? (tiers == 3 ? 0.58f : 0.80f) : 0.86f, y1 = t == tiers - 1 ? 1 : t == 0 ? (tiers == 3 ? 0.58f : 0.80f) : 0.86f;
                _blk.Add(new Block { Lot = i, W = w * s, D = d * s, Y0 = y0, Y1 = y1 });
                area += (4 * (w + d) * s * (y1 - y0) * h + 4 * w * d * s * s * 1.6f) * Weight(l);
            }
        }
        float dens = MathF.Min(8800, (MaxPt - 2000) / area);
        int n = 0;
        for (int b = 0; b < _blk.Count; b++)
        {
            var q = _blk[b];
            ref var l = ref _lot[q.Lot];
            _seed = (uint)(q.Lot * 7919 + (int)(q.Y0 * 100) + 1) * 2654435761u | 1;
            float h = (q.Y1 - q.Y0) * Nominal(l), rate = dens * Weight(l);
            q.P0 = n; n = Wall(n, h * 2 * q.D * rate, h, q.W, q.D, 0);
            q.P1 = n; n = Wall(n, h * 2 * q.D * rate, h, -q.W, q.D, 0);
            q.P2 = n; n = Wall(n, h * 2 * q.W * rate, h, q.D, q.W, 1);
            q.P3 = n; n = Wall(n, h * 2 * q.W * rate, h, -q.D, q.W, 1);
            q.P4 = n; n = Wall(n, 4 * q.W * q.D * rate * 1.6f, 0, q.W, q.D, 2);
            q.P5 = n;
            _blk[b] = q;
        }
    }

    private static float Nominal(in Lot l) => l.Use is Use.Vram or Use.Ram ? 0.20f : l.To; // the memory blocks change height live, their points do not
    private static float Weight(in Lot l) => l.Use == Use.Model ? 1.9f : l.Use == Use.Filler ? 0.75f : 1.1f;

    /// <summary>Points on one face. Scanners see rows (floors), columns (windows) and dense edges; the rest is noise.</summary>
    private int Wall(int n, float count, float h, float off, float half, int kind)
    {
        int floors = Math.Max(1, (int)(h / 0.034f)), cols = Math.Max(2, (int)(half * 2 / 0.036f));
        for (int i = (int)(count + Rand()); i > 0 && n < MaxPt; i--, n++)
        {
            float u = Rand() * 2 - 1, v = Rand(), p = Rand(), lum = 0.35f + 0.5f * Rand();
            if (kind == 2)
            {
                float a = Rand() * 2 - 1;
                if (p < 0.55f) { lum = 1.15f; if (Rand() < 0.5f) u = MathF.Sign(u); else a = MathF.Sign(a); }
                _pt[n] = new Vector3(u * off, 1, a * half);
            }
            else
            {
                if (p < 0.20f) { u = MathF.Sign(u); lum = 1.1f; }                                   // corners
                else if (p < 0.27f) { v = 1; lum = 1.2f; }                                         // cornice
                else if (p < 0.62f) v = MathF.Floor(v * floors) / floors;                          // floors
                else if (p < 0.82f) u = MathF.Round((u + 1) / 2 * cols) / cols * 2 - 1;            // window columns
                _pt[n] = kind == 0 ? new Vector3(off, v, u * half) : new Vector3(u * half, v, off);
            }
            _pl[n] = lum;
        }
        return n;
    }

    // ---------- frame ----------
    public override void Draw(Surface s, in Frame f)
    {
        float dt = f.Dt, k = s.K, t = (float)f.T;
        if (!ReferenceEquals(f.Data, _data))
        {
            _data = f.Data;
            var hash = new HashCode();
            hash.Add(_data.Model);
            foreach (var m in _data.Models) hash.Add(m);
            foreach (var r in _data.Recent) hash.Add(r.Id);
            int sig = hash.ToHashCode();
            if (sig != _sig || _blk.Count == 0) { _sig = sig; Plan(_data); }
        }

        _spin += dt * (0.055f + 0.05f * f.Gpu);
        float wide = Math.Clamp((float)s.W / s.H, 0.6f, 2.2f), yaw = _spin + f.Yaw, pitch = Math.Clamp(0.33f + 0.05f * MathF.Sin(t * 0.23f) + f.Pitch, 0.06f, 1.35f);
        const float Dist = 4.4f;
        var target = new Vector3(0, 0.44f, 0);
        var cam = new Cam(s, yaw, pitch, Dist, (wide > 1 ? 0.40f + 0.06f * MathF.Min(1, wide - 1) : 0.36f) * f.Zoom, target, 0.5f, 0.56f);
        var eye = target + Dist * new Vector3(-MathF.Cos(pitch) * MathF.Sin(yaw), MathF.Sin(pitch), MathF.Cos(pitch) * MathF.Cos(yaw));

        Simulate(f);
        Ground(s, f, cam, k);
        Buildings(s, f, cam, eye, k, t);
        Tower(s, f, cam, yaw, k, t);
        Ruler(s, k);
        if (f.Age > 1.5f && s.W >= 420) Labels(s, f, cam, k);
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 3.5f);
        _scan += dt * (0.32f + 0.75f * f.Gpu);
        if (_scan > Edge * 1.35f) _scan = -Edge * 1.1f;
        _rise = (_rise + dt * (0.04f + 0.012f * (float)Math.Min(f.Tps, 120))) % 1;
        _flash *= MathF.Exp(-dt * 5);
        _wave += dt * 1.6f;
        if (f.Phase == GenPhase.Prefill && _wave > 2.6f) _wave = 0;
        for (int i = 0; i < Lots; i++)
        {
            ref var l = ref _lot[i];
            if (l.Use is Use.Vram or Use.Ram)
            {
                float fill = Math.Clamp((l.Use == Use.Vram ? f.Vram * 32 : f.Ram * 40) - l.Item, 0, 1);
                l.To = 0.035f + 0.165f * fill; l.LumTo = 0.22f + 0.95f * fill;
            }
            float born = Smooth(0, 1, (f.Age - 0.12f * Ring(i)) * 1.4f);
            l.H += (l.To * born - l.H) * ease; l.Lum += (l.LumTo * born - l.Lum) * ease;
            float d = _scan - l.X;
            _lotScan[i] = d > -Pitch && d < 0.75f ? 1 : 0;
        }
        for (int i = 0; i < f.Tokens && _tokN < MaxTok; i++) _tok[_tokN++] = new Tok { Y = -0.10f * i / f.Tokens, A = R01() * 4, Spd = 0.62f + 0.25f * R01() };
        for (int i = 0; i < _tokN;)
        {
            float was = _tok[i].Y;
            _tok[i].Y += _tok[i].Spd * dt;
            if (was < 1 && _tok[i].Y >= 1) _flash = MathF.Min(1, _flash + 0.35f);
            if (_tok[i].Y < 1.5f) i++; else _tok[i] = _tok[--_tokN];
        }
        float traffic = 0.35f + 1.6f * f.Pcie;
        for (int i = 0; i < CarN; i++) { ref var c = ref _car[i]; c.U += c.Spd * traffic * dt; c.U -= MathF.Floor(c.U); }
    }

    private void Ground(Surface s, in Frame f, in Cam cam, float k)
    {
        float grow = Smooth(0, 1.2f, f.Age), r = Edge * 1.12f * grow;
        for (int i = 0; i <= N; i++)
        {
            float a = (i - N / 2f) * Pitch;
            if (cam.Project(new Vector3(a, 0, -r), out var p) && cam.Project(new Vector3(a, 0, r), out var q)) s.Line(p.X, p.Y, q.X, q.Y, Dim * (0.030f * p.Z), Dim * (0.030f * q.Z), 0.45f * k);
            if (cam.Project(new Vector3(-r, 0, a), out p) && cam.Project(new Vector3(r, 0, a), out q)) s.Line(p.X, p.Y, q.X, q.Y, Dim * (0.030f * p.Z), Dim * (0.030f * q.Z), 0.45f * k);
        }
        float ring = Edge * 1.3f - _wave;
        for (int i = 0; i < GroundN; i++)
        {
            var w = _ground[i] * grow;
            if (!cam.Project(w, out var p)) continue;
            float d = _scan - w.X, l = 0.20f * p.Z * p.Z, hot = d > 0 && d < 0.5f ? 1 - d * 2 : 0;
            if (ring > 0) { float e = MathF.Abs(MathF.Max(MathF.Abs(w.X), MathF.Abs(w.Z)) - ring); if (e < 0.12f) hot += 1.6f * (1 - e / 0.12f); } // prefill: the prompt flows in from outside
            s.Splat(p.X, p.Y, Vector4.Lerp(Dim, Teal, MathF.Min(1, hot)) * ((l + 0.7f * hot) * k));
        }
        // the scanner: a sheet of light across the whole city
        float edge = Edge * 1.12f, seen = grow * Smooth(edge, edge * 0.8f, MathF.Abs(_scan));
        if (seen > 0 && cam.Project(new Vector3(_scan, 0, -edge), out var g0) && cam.Project(new Vector3(_scan, 0, edge), out var g1))
        {
            s.Line(g0.X, g0.Y, g1.X, g1.Y, Teal * (0.9f * seen), Teal * (0.9f * seen), 0.7f * k);
            for (int i = 0; i <= 60; i++)
                if (cam.Project(new Vector3(_scan, 0, edge * (i / 30f - 1)), out var a) && cam.Project(new Vector3(_scan, 0.9f, edge * (i / 30f - 1)), out var b))
                    s.Line(a.X, a.Y, b.X, b.Y, Teal * (0.16f * seen), default, 0.5f * k);
        }
        for (int i = 0; i < CarN; i++)
        {
            ref var c = ref _car[i];
            float u = (c.U * 2 - 1) * r, tail = u - MathF.Sign(c.Spd) * 0.05f;
            if (cam.Project(c.AlongX ? new Vector3(u, 0.01f, c.Lane) : new Vector3(c.Lane, 0.01f, u), out var p) && cam.Project(c.AlongX ? new Vector3(tail, 0.01f, c.Lane) : new Vector3(c.Lane, 0.01f, tail), out var q))
                s.Line(q.X, q.Y, p.X, p.Y, default, (c.Spd > 0 ? Violet : Teal) * (0.75f * p.Z * grow), 0.5f * k);
        }
    }

    private void Buildings(Surface s, in Frame f, in Cam cam, Vector3 eye, float k, float t)
    {
        int n = _blk.Count;
        for (int i = 0; i < n; i++)
        {
            ref var l = ref _lot[_blk[i].Lot];
            _ord[i] = i;
            _key[i] = -Vector2.DistanceSquared(new Vector2(l.X, l.Z), new Vector2(eye.X, eye.Z)) + _blk[i].Y0 * 0.001f; // far to near, lower part first
        }
        Array.Sort(_key, _ord, 0, n);
        for (int o = 0; o < n; o++)
        {
            var b = _blk[_ord[o]];
            ref var l = ref _lot[b.Lot];
            float y0 = b.Y0 * l.H, dy = (b.Y1 - b.Y0) * l.H;
            if (dy < 0.002f || !Hide(s, cam, l.X, l.Z, b.W, b.D, y0, y0 + dy)) continue;
            bool scan = _lotScan[b.Lot] > 0, live = b.Lot == _active;
            float ground = Vector2.Distance(new Vector2(eye.X, eye.Z), new Vector2(l.X, l.Z)), fog = Math.Clamp(1.55f - 0.27f * ground, 0.30f, 1.25f), speed = live && f.Phase == GenPhase.Write ? 1 : 0;
            for (int face = 0; face < 5; face++)
            {
                var c0 = new Vector3(l.X + Normal[face].X * b.W, y0 + (face == 4 ? dy : dy / 2), l.Z + Normal[face].Z * b.D);
                if (Vector3.Dot(Normal[face], eye - c0) <= 0) continue; // looking away
                var (from, to) = face switch { 0 => (b.P0, b.P1), 1 => (b.P1, b.P2), 2 => (b.P2, b.P3), 3 => (b.P3, b.P4), _ => (b.P4, b.P5) };
                var col = l.Col * (l.Lum * fog * FaceLum[face] * k * 0.56f);
                for (int i = from; i < to; i++)
                {
                    var q = _pt[i];
                    float x = l.X + q.X, y = y0 + q.Y * dy;
                    if (!cam.Project(new Vector3(x, y, l.Z + q.Z), out var p)) continue;
                    var c = col * _pl[i];
                    if (scan) { float d = _scan - x; if (d > 0 && d < 0.5f) { float e = 1 - d * 2; c = Vector4.Lerp(c, new Vector4(Teal.X, Teal.Y, Teal.Z, 0) * (c.Y * 1.3f), e * 0.6f) * (1 + 2.6f * e * e); } }
                    if (live) { float e = y / MathF.Max(0.01f, l.H) * 5 - _rise * 5; e -= MathF.Floor(e); c *= 1 + (0.5f + 1.5f * speed) * e * e * e; } // light climbs the running model
                    s.Splat(p.X, p.Y, c);
                }
            }
        }
    }

    /// <summary>Darkens what lies behind a block, following its outline in thin columns: gives solid buildings on an additive canvas.</summary>
    private bool Hide(Surface s, in Cam cam, float x, float z, float w, float d, float y0, float y1)
    {
        float lo = float.MaxValue, hi = float.MinValue;
        for (int i = 0; i < 8; i++)
        {
            if (!cam.Project(new Vector3(x + ((i & 1) == 0 ? -w : w), (i & 4) == 0 ? y0 : y1, z + ((i & 2) == 0 ? -d : d)), out var p)) return false;
            _corner[i] = new Vector2(p.X, p.Y);
            lo = MathF.Min(lo, p.X); hi = MathF.Max(hi, p.X);
        }
        if (hi < 0 || lo > s.W) return false;
        float step = MathF.Max(3, (hi - lo) / 32);
        for (float a = MathF.Max(0, MathF.Round(lo)); a < MathF.Min(hi, s.W); a += step)
        {
            float m = MathF.Min(a + step / 2, hi - 0.01f), top = float.MaxValue, bot = float.MinValue;
            foreach (var (i, j) in Edges)
            {
                Vector2 p = _corner[i], q = _corner[j];
                if (p.X > q.X) (p, q) = (q, p);
                if (m < p.X || m > q.X || q.X - p.X < 1e-3f) continue;
                float y = p.Y + (q.Y - p.Y) * (m - p.X) / (q.X - p.X);
                top = MathF.Min(top, y); bot = MathF.Max(bot, y);
            }
            if (bot > top) s.Shade(a, top, step, bot - top, 0.10f);
        }
        return true;
    }

    /// <summary>The running model: gold edges, a mast, and one light per token that climbs around it and leaves at the top.</summary>
    private void Tower(Surface s, in Frame f, in Cam cam, float yaw, float k, float t)
    {
        if (_active < 0) return;
        ref var l = ref _lot[_active];
        float h = l.H, on = f.Phase == GenPhase.Idle ? 0.5f : 1;
        if (cam.Project(new Vector3(l.X, h, l.Z), out var a) && cam.Project(new Vector3(l.X, h + 0.17f, l.Z), out var b))
        {
            s.Line(a.X, a.Y, b.X, b.Y, Gold * 0.9f, Gold * 0.3f, 0.6f * k);
            s.Dot(b.X, b.Y, Gold * (1.0f + 0.5f * MathF.Sin(t * 2.4f) + 1.5f * _flash), (2.4f + 2 * _flash) * k);
            s.Dot(a.X, a.Y, Gold * (0.035f + 0.06f * _flash * on), 40 * k);
        }
        float r = Pitch * 0.47f;
        var eye = new Vector2(-MathF.Sin(yaw), MathF.Cos(yaw));
        for (int i = 0; i < _tokN; i++)
        {
            ref var q = ref _tok[i];
            if (q.Y < 0) continue;
            bool outside = q.Y <= 1;
            Vector2 last = default;
            float e = outside ? 1 : 1 - (q.Y - 1) * 2;
            for (int j = 0; j < 7; j++) // head first, then the tail
            {
                float y = q.Y - j * 0.022f;
                if (y < 0) break;
                var at = y > 1 ? default : Around(q.A + y * 1.6f, r * (1 - 0.24f * (y > 0.86f ? 2 : y > 0.58f ? 1 : 0)));
                if (!cam.Project(new Vector3(l.X + at.X, y <= 1 ? y * h : h + (y - 1) * 1.3f, l.Z + at.Y), out var p)) break;
                if (j == 0)
                {
                    if (outside && Vector2.Dot(at, eye) < 0) e = 0.16f; // on the far side: only a glimmer through the points
                    s.Dot(p.X, p.Y, Gold * (2.2f * e), 2.4f * k); s.Dot(p.X, p.Y, Gold * (0.12f * e), 9 * k);
                }
                else s.Line(last.X, last.Y, p.X, p.Y, Gold * (1.1f * e * (1 - (j - 1) / 6f)), Gold * (1.1f * e * (1 - j / 6f)), 0.7f * k);
                last = new Vector2(p.X, p.Y);
            }
        }
    }

    /// <summary>A walk around a square; one unit of <paramref name="a"/> is one side.</summary>
    private static Vector2 Around(float a, float r)
    {
        a %= 4;
        float u = (a - MathF.Floor(a)) * 2 - 1;
        return (int)a switch { 0 => new Vector2(u, -1), 1 => new Vector2(1, u), 2 => new Vector2(-u, 1), _ => new Vector2(-1, -u) } * r;
    }

    /// <summary>Scale at the bottom: the marker is the position of the scan line.</summary>
    private void Ruler(Surface s, float k)
    {
        float y = s.H - 9 * k, x0 = s.W * 0.03f, w = s.W * 0.94f, u = Math.Clamp((_scan + Edge * 1.1f) / (Edge * 2.45f), 0, 1);
        s.Line(x0, y, x0 + w, y, Dim * 0.12f, 0.5f);
        for (int i = 0; i <= 48; i++) s.Line(x0 + w * i / 48, y - (i % 4 == 0 ? 3.5f : 1.8f) * k, x0 + w * i / 48, y, Dim * (i % 4 == 0 ? 0.4f : 0.18f), 0.5f);
        s.Rect(x0 + w * u - 0.6f * k, y - 5 * k, 1.4f * k, 8 * k, White * 1.3f);
    }

    private void Labels(Surface s, in Frame f, in Cam cam, float k)
    {
        _placed.Clear();
        var d = f.Data;
        if (_active >= 0) Call(s, cam, _active, Short(d.Models[_lot[_active].Item].Name, 24), Fmt.Num(d.Models[_lot[_active].Item].SizeGb, 1) + " GB" +
            f.Phase switch { GenPhase.Prefill => "  READING PROMPT", GenPhase.Write => "  " + Fmt.Num(f.Tps, 1) + " TOK/S", _ => "  IN MEMORY" }, Gold, k);
        int left = s.W < 800 ? 3 : 6;
        for (int i = 0; i < 9 && left > 0; i++)
        {
            int at = _byRing[i];
            if (_lot[at].Use != Use.Model || at == _active) continue;
            var m = d.Models[_lot[at].Item];
            Call(s, cam, at, Short(m.Name, 20), Fmt.Num(m.SizeGb, 1) + " GB", White, k);
            left--;
        }
        if (_last >= 0) Call(s, cam, _last, "LAST ANSWER", Fmt.Num(d.Recent[0].TokPerS, 1) + " TOK/S", Violet, k);
        if (_active < 0 && _lot[_byRing[0]].Use != Use.Model) return;
        if (f.VramTotalGb > 0) Call(s, cam, _byRing[49 + 6], "VRAM", Fmt.Num(f.VramGb, 1) + "/" + Fmt.Num(f.VramTotalGb, 1) + " GB", Teal, k);
        if (f.RamTotalGb > 0) Call(s, cam, _byRing[81 + 28], "RAM", Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 0) + " GB", Violet, k);
    }

    /// <summary>A card with a leader line from a roof; it moves up until it is clear of the cards already placed.</summary>
    private void Call(Surface s, in Cam cam, int lot, string text, string sub, Vector4 c, float k)
    {
        ref var l = ref _lot[lot];
        if (!cam.Project(new Vector3(l.X, l.H, l.Z), out var p) || p.X < 0 || p.X > s.W || p.Y > s.H - 30) return;
        float w = MathF.Max(text.Length * 6.3f, sub.Length * 5.7f) + 14, x = p.X + (p.X < s.W * 0.5f ? -w - 14 * k : 14 * k), y = p.Y - 26 * k - 14;
        x = Math.Clamp(x, 4, MathF.Max(4, s.W - w - 4));
        if (lot == _active) y = MathF.Max(4, y); // placed first, so it always finds room
        for (int pass = 0; pass < 12; pass++)
        {
            int hit = _placed.FindIndex(b => x < b.X + b.Z + 4 && x + w + 4 > b.X && y < b.Y + b.W + 4 && y + 36 > b.Y);
            if (hit < 0) break;
            y = _placed[hit].Y - 37;
        }
        if (y < 4 || (x < 190 && y < 112)) return; // no room: better no card than one on top of another
        _placed.Add(new Vector4(x, y, w, 32));
        float ex = Math.Clamp(p.X, x, x + w);
        s.Line(p.X, p.Y, ex, y + 32, c * 0.75f, 0.5f * MathF.Max(1, k * 0.8f));
        s.Dot(p.X, p.Y, c * 1.2f, 2.2f * k);
        s.Label(x, y, text, c, LabelKind.Card, sub);
    }
}
