using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>Translucent spheres woven from thousands of threads. The huge one is the memory of the PC (VRAM + RAM), the others are the installed models
/// and the processes that use VRAM; volume = GB. Every token is a light that runs along a thread of the active model.</summary>
public sealed class SpheresScene : Scene
{
    public override string Legend => "VOLUME = GB  //  HUGE = MEMORY  //  GREEN = MODELS, CORAL = VRAM  //  1 BRIGHT LIGHT = 1 TOKEN";

    private const int Pool = 2600, Huge = 800, MaxModels = 8, MaxProcs = 4, Balls = 1 + MaxModels + MaxProcs, MaxRun = 240, Steps = 128;
    private static readonly Vector4 Green = Surface.Rgb(0x4FD964), Pale = Surface.Rgb(0xA9E8A0), Cream = Surface.Rgb(0xF3E3BE), Coral = Surface.Rgb(0xFF6A55), White = Surface.Rgb(0xFFFBEA), Lime = Surface.Rgb(0x9CFF6B);
    private static readonly Vector2[] Circle = Enumerable.Range(0, Steps + 64).Select(i => new Vector2(MathF.Cos(i * MathF.Tau / Steps), MathF.Sin(i * MathF.Tau / Steps))).ToArray();

    /// <summary>Part of a circle on the unit sphere: C + U cos + V sin, from step I0 over N chords of <see cref="Stride"/> steps.</summary>
    private struct Thread { public Vector3 C, U, V; public int I0, N, Stride; public float Lum, Tone, Phase; }
    private struct Ball { public string Name; public double Gb; public bool Model, Active; public float R, To, Mix, Spin, Speed, Tilt; public int First; public Vector3 P; }
    private struct Run { public int Ball, Thread; public float U, Spd; public bool Token; }

    private readonly Thread[] _th = new Thread[Pool];
    private readonly float[] _hot = new float[Pool];
    private readonly Ball[] _b = new Ball[Balls];
    private readonly Run[] _run = new Run[MaxRun];
    private readonly Vector3[] _center = new Vector3[Balls]; // on screen: x, y, radius
    private readonly Matrix4x4[] _rot = new Matrix4x4[Balls];
    private readonly List<(float X, float Y, float W)> _tags = new();
    private StageData? _data;
    private double _totalGb;
    private float _vramShare, _vramUsed, _orbit, _pulse;
    private int _runN, _active = -1;

    public SpheresScene()
    {
        for (int i = 0; i < Pool; i++)
        {
            Vector3 n = RandDir(), u = Vector3.Normalize(Vector3.Cross(n, MathF.Abs(n.Y) < 0.9f ? Vector3.UnitY : Vector3.UnitX)), v = Vector3.Cross(n, u);
            float off = R11() * 0.30f * R01(), shell = 1 - 0.07f * MathF.Pow(R01(), 2), r = MathF.Sqrt(1 - off * off) * shell;
            _th[i] = new Thread { C = n * (off * shell), U = u * r, V = v * r, I0 = Rng.Next(Steps), Stride = 3, N = 5 + Rng.Next(10), Lum = 0.22f + 1.5f * MathF.Pow(R01(), 4), Tone = R01(), Phase = R01() * MathF.Tau };
        }
        for (int i = 0; i < Balls; i++)
            _b[i] = new Ball { Name = "", First = i == 0 ? 0 : Huge + (i * 211) % (Pool - Huge), Spin = R01() * 6, Speed = (0.10f + 0.10f * R01()) * (i % 2 == 0 ? 1 : -1), Tilt = R11() * 0.7f };
    }

    // ---------- data ----------
    private void Read(in Frame f)
    {
        if (ReferenceEquals(_data, f.Data)) return;
        _data = f.Data;
        double vram = 0, used = 0;
        foreach (var g in f.Data.Gpus) if (g.VramTotalGb >= 2) { vram += g.VramTotalGb; used += double.IsFinite(g.VramUsedGb) ? g.VramUsedGb : 0; } // all the cards, not the shared slice of an integrated GPU
        if (vram <= 0) (vram, used) = (f.VramTotalGb, f.VramGb);
        _vramUsed = vram > 0 ? (float)Math.Clamp(used / vram, 0, 1) : 0;
        _totalGb = vram + f.RamTotalGb;
        _vramShare = _totalGb > 0 ? (float)(vram / _totalGb) : 0;
        var models = f.Data.Models.Where(m => m.SizeGb > 0).OrderByDescending(m => m.Active).ThenByDescending(m => m.SizeGb).Select(m => (m.Name, m.SizeGb, m.Active)).ToList();
        double loaded = f.Data.ModelVramGb + f.Data.ModelRamGb;
        if (f.Data.Model.Length > 0 && loaded > 0 && !models.Any(m => m.Active)) { models.RemoveAll(m => m.Name == _data.Model); models.Insert(0, (f.Data.Model, loaded, true)); } // servers that do not list their models
        Assign(1, MaxModels, true, models.Take(MaxModels).ToList());
        Assign(1 + MaxModels, MaxProcs, false, f.Data.Procs.Where(p => p.VramGb >= 0.1).Take(MaxProcs).Select(p => (p.Name, p.VramGb, false)).ToList());
        _active = Array.FindIndex(_b, b => b.Active);
    }

    /// <summary>Gives every item a sphere and keeps the sphere it already had, so that spheres grow and shrink instead of jumping.</summary>
    private void Assign(int first, int count, bool model, List<(string Name, double Gb, bool Active)> items)
    {
        for (int i = first; i < first + count; i++)
        {
            ref var b = ref _b[i];
            string name = b.Name;
            int at = name.Length == 0 ? -1 : items.FindIndex(x => x.Name == name);
            b.To = 0; b.Active = false;
            if (at < 0) continue;
            Set(ref b, items[at]);
            items.RemoveAt(at);
        }
        for (int i = first; i < first + count && items.Count > 0; i++)
            if (_b[i].To == 0) { _b[i].Name = items[0].Name; _b[i].Model = model; Set(ref _b[i], items[0]); items.RemoveAt(0); }
        void Set(ref Ball b, (string Name, double Gb, bool Active) x)
        {
            (b.Gb, b.Active) = (x.Gb, x.Active);
            b.To = _totalGb > 0 ? Math.Clamp((float)Math.Cbrt(x.Gb / _totalGb), 0.07f, 1.1f) : 0.3f;
        }
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 2.5f);
        _orbit += dt * (0.035f + 0.05f * f.Gpu);
        _pulse += dt * (0.5f + 2.2f * f.Gpu);
        _b[0].R = 1;
        for (int i = 0; i < Balls; i++)
        {
            ref var b = ref _b[i];
            b.Spin += dt * b.Speed * (1 + (b.Active || i == 0 ? 1.8f * f.Gpu : 0));
            if (i == 0) continue;
            b.R += (b.To - b.R) * ease;
            b.Mix += ((b.Active ? 1 : 0) - b.Mix) * ease;
        }
        float cool = MathF.Exp(-dt * 2.2f);
        for (int i = 0; i < Pool; i++) _hot[i] *= cool;
        for (int i = 0; i < _runN;) if ((_run[i].U += _run[i].Spd * dt) > 1) _run[i] = _run[--_runN]; else i++;
        int home = _active > 0 ? _active : 0;
        for (int i = 0; i < f.Tokens; i++) Launch(home, true);
        for (int n = Events(4 + 16 * f.Pcie + (f.Phase == GenPhase.Prefill ? 60 : 0), dt); n > 0; n--) Launch(0, false); // memory traffic
    }

    private void Launch(int ball, bool token)
    {
        if (_runN >= MaxRun) return;
        int t = Rng.Next(Count(ball));
        if (token) _hot[_b[ball].First + t] = 1;
        _run[_runN++] = new Run { Ball = ball, Thread = t, Spd = 0.7f + 0.5f * R01(), Token = token };
    }

    private int Count(int ball) => ball == 0 ? Huge : Math.Min(Pool - _b[ball].First, (int)(80 + (_b[ball].Active ? 380 : 200) * _b[ball].To));

    // ---------- drawing ----------
    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, grow = Smooth(0, 1.5f, f.Age);
        Read(f);
        Simulate(f);
        float radius = MathF.Min(0.485f * s.H, 0.44f * s.W) * f.Zoom * (0.6f + 0.4f * grow);
        var view = Matrix4x4.CreateRotationY(f.Yaw) * Matrix4x4.CreateRotationX(0.18f + 0.05f * MathF.Sin((float)f.T * 0.21f) + f.Pitch);
        Place(s, view, radius, grow);
        for (int i = Balls - 1; i >= 0; i--)
        {
            if (_b[i].R < 0.02f) continue;
            _rot[i] = Matrix4x4.CreateRotationY(_b[i].Spin) * Matrix4x4.CreateRotationZ(_b[i].Tilt) * view;
            Weave(s, f, i, grow);
        }
        Lights(s, k, grow);
        if (grow > 0.9f) Tags(s, f, k);
    }

    /// <summary>The active model sits inside the memory sphere, the others drift around its rim, processes stay in the VRAM corner.</summary>
    private void Place(Surface s, in Matrix4x4 view, float radius, float grow)
    {
        var mid = new Vector2(0.5f * s.W, 0.5f * s.H);
        float wide = MathF.Min(1.75f, 0.40f * s.W / radius);
        for (int i = 0; i < Balls; i++)
        {
            ref var b = ref _b[i];
            if (i == 0) { _center[0] = new Vector3(mid, radius); continue; }
            Vector3 p;
            if (i <= MaxModels)
            {
                float a = _orbit + i * 2.4f;
                p = Vector3.Lerp(new Vector3(MathF.Cos(a) * wide, MathF.Sin(a * 1.0f) * 0.62f, MathF.Sin(a + 1) * 0.6f), new Vector3(0.26f * MathF.Cos(_orbit * 1.3f), 0.12f * MathF.Sin(_orbit * 1.7f), 0.3f), b.Mix);
            }
            else
            {
                float a = -_orbit * 1.4f + i * 1.57f;
                p = new Vector3(0.62f * MathF.Cos(a), 0.62f * MathF.Sin(a), 0.35f * MathF.Sin(a * 2));
            }
            b.P = Vector3.TransformNormal(p, view) * (2 - grow);
            float per = 1 / (1 - b.P.Z * 0.22f);
            _center[i] = new Vector3(mid.X + b.P.X * radius * per, mid.Y - b.P.Y * radius * per, b.R * radius * per);
        }
    }

    private void Weave(Surface s, in Frame f, int ball, float grow)
    {
        ref var b = ref _b[ball];
        var c = _center[ball];
        if (c.X + c.Z < 0 || c.Y + c.Z < 0 || c.X - c.Z > s.W || c.Y - c.Z > s.H) return;
        int count = Count(ball), vramN = (int)(Huge * _vramShare), vramUsed = (int)(vramN * _vramUsed), ramUsed = vramN + (int)((Huge - vramN) * f.Ram);
        float hw = 0.32f * MathF.Max(1, s.K * 0.75f), near = 0.6f + 0.4f * Math.Clamp(b.P.Z + 0.6f, 0, 1.2f);
        float power = (ball == 0 ? 0.45f : b.Active ? 0.42f + 0.38f * f.Gpu : 0.36f * near) * grow;
        for (int i = 0; i < count; i++)
        {
            ref var t = ref _th[b.First + i];
            Vector4 col;
            float lum = t.Lum * power * (0.85f + 0.3f * MathF.Sin(t.Phase + _pulse));
            if (ball == 0) // memory in use is bright, free memory is dim
            {
                bool vram = i < vramN;
                col = vram ? Coral : t.Tone < 0.6f ? Cream : Pale;
                lum *= (vram ? i < vramUsed : i < ramUsed) ? 1.25f : 0.5f;
            }
            else if (b.Model) col = t.Tone < 0.62f ? Green : t.Tone < 0.9f ? Pale : Cream;
            else col = t.Tone < 0.75f ? Coral : Cream;
            float hot = b.Active || ball == 0 && _active <= 0 ? _hot[b.First + i] : 0;
            if (hot > 0.02f) { col = Vector4.Lerp(col, Lime, hot); lum += 1.6f * hot; }
            Vector3 u = Vector3.TransformNormal(t.U, _rot[ball]), v = Vector3.TransformNormal(t.V, _rot[ball]), o = Vector3.TransformNormal(t.C, _rot[ball]);
            var prev = Vector3.Zero;
            float pl = 0;
            for (int j = 0; j <= t.N; j++)
            {
                var q = Circle[t.I0 + (j * t.Stride) % Steps];
                var p = o + u * q.X + v * q.Y;
                float per = c.Z / (1 - p.Z * 0.13f), z = p.Z, rim = 1 - MathF.Abs(z);
                var at = new Vector3(c.X + p.X * per, c.Y - p.Y * per, z);
                float l = lum * ((z > 0 ? 0.42f : 0.15f) + 0.85f * rim * rim * rim);
                if (j > 0 && l + pl > 0.11f) s.Line(prev.X, prev.Y, at.X, at.Y, col * pl, col * l, hw); // the faintest parts only cost time and contrast
                else if (j == 0 && t.Lum > 0.4f) s.Splat(at.X, at.Y, White * (l * 7));
                prev = at; pl = l;
            }
        }
    }

    private Vector2 OnThread(int ball, int thread, float u)
    {
        ref var t = ref _th[_b[ball].First + thread];
        var (sn, cs) = MathF.SinCos((t.I0 + u * t.N * t.Stride) * MathF.Tau / Steps);
        var p = Vector3.TransformNormal(t.C + t.U * cs + t.V * sn, _rot[ball]);
        var c = _center[ball];
        float per = c.Z / (1 - p.Z * 0.13f);
        return new Vector2(c.X + p.X * per, c.Y - p.Y * per);
    }

    private void Lights(Surface s, float k, float grow)
    {
        for (int i = 0; i < _runN; i++)
        {
            ref var r = ref _run[i];
            if (r.Thread >= Count(r.Ball) || _b[r.Ball].R < 0.02f) continue;
            float lum = Smooth(0, 0.1f, r.U) * (1 - Smooth(0.85f, 1, r.U)) * grow * (r.Token ? 0.9f : 0.22f);
            var head = OnThread(r.Ball, r.Thread, r.U);
            var c = r.Token ? White : Cream;
            var a = head;
            for (int j = 1; j <= 6; j++)
            {
                var b = OnThread(r.Ball, r.Thread, MathF.Max(0, r.U - j * 0.05f));
                s.Line(a.X, a.Y, b.X, b.Y, c * (lum * 2.2f * (1 - (j - 1) / 6f)), c * (lum * 2.2f * (1 - j / 6f)), (r.Token ? 0.55f : 0.4f) * k);
                a = b;
            }
            s.Dot(head.X, head.Y, c * (2.4f * lum), (r.Token ? 2.3f : 1.5f) * k);
            if (r.Token) s.Dot(head.X, head.Y, Lime * (0.16f * lum), 9 * k);
        }
    }

    // ---------- labels ----------
    private void Tags(Surface s, in Frame f, float k)
    {
        _tags.Clear();
        bool small = s.W < 420;
        if (_active > 0)
        {
            var d = f.Data;
            string sub = Fmt.Num(_b[_active].Gb, 1) + " GB";
            if (f.Phase == GenPhase.Write) sub += "  " + Fmt.Num(f.Tps, 1) + " TOK/S";
            else if (d.SplitKnown && d.ModelVramGb + d.ModelRamGb > 0) sub += "  " + Fmt.Num(100 * d.ModelVramGb / (d.ModelVramGb + d.ModelRamGb), 0) + "% IN VRAM";
            Tag(s, _active, 0.1f, 0.1f, Short(_b[_active].Name), sub, Lime, k);
        }
        if (small) return;
        if (_totalGb > 0)
        {
            string sub = _vramShare * _totalGb >= 1 ? "VRAM " + Fmt.Num(100 * _vramUsed, 0) + "%  RAM " + Fmt.Num(100 * f.Ram, 0) + "%" : "RAM " + Fmt.Num(100 * f.Ram, 0) + "%";
            Tag(s, 0, 0.70f, -0.71f, "MEMORY " + Fmt.Num(_totalGb, 1) + " GB", sub, Cream, k);
        }
        for (int i = 1; i < Balls; i++)
            if (i != _active && _b[i].To > 0 && _b[i].R > 0.02f)
                Tag(s, i, _center[i].X < s.W * 0.5f ? -0.3f : 0.3f, 0.3f, Short(_b[i].Name, 20), Fmt.Num(_b[i].Gb, _b[i].Gb < 1 ? 2 : 1) + " GB", _b[i].Model ? Green : Coral, k);
    }

    /// <summary>A small card tied to a point of a sphere; it moves down when another card is in the way.</summary>
    private void Tag(Surface s, int ball, float ox, float oy, string text, string sub, Vector4 color, float k)
    {
        var c = _center[ball];
        float px = c.X + ox * c.Z, py = c.Y + oy * c.Z, w = MathF.Max(text.Length * 6.4f, sub.Length * 5.6f) + 12;
        if (px < 0 || py < 0 || px > s.W || py > s.H) return;
        float x = Math.Clamp(px + 14 * k, 4, MathF.Max(4, s.W - w - 4)), y = Math.Clamp(py - 14 * k, 4, MathF.Max(4, s.H - 52));
        if (x < 194) y = MathF.Max(y, MathF.Min(116, s.H - 52));
        for (int tries = 0; tries < 12; tries++)
        {
            int hit = _tags.Count - 1;
            while (hit >= 0 && !(x < _tags[hit].X + _tags[hit].W && _tags[hit].X < x + w && MathF.Abs(_tags[hit].Y - y) < 36)) hit--;
            if (hit < 0) break;
            y = _tags[hit].Y + 37;
        }
        if (y > s.H - 50) return;
        _tags.Add((x, y, w));
        s.Line(px, py, x, y + 9, color * 0.8f, 0.5f);
        s.Dot(px, py, color * 1.5f, 2.4f * k);
        s.Label(x, y, text, color, LabelKind.Card, sub);
    }
}
