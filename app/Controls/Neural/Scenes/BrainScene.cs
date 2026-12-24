using System.Numerics;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A brain made of points, neurons and synapses. Each region is one part of the PC and glows with its load; every token fires a neuron.</summary>
public sealed class BrainScene : Scene
{
    public override string Legend => "1 GOLD SPARK = 1 TOKEN  //  EACH REGION GLOWS WITH ITS LOAD  //  DRAG TO TURN";

    private const int Front = 0, Top = 1, Side = 2, Back = 3, Cereb = 4, Stem = 5, Regions = 6, DustN = 900, PointN = 52000, NodeN = 760, MaxSparks = 900;
    private static readonly uint[] Hex = { 0xFF7A5C, 0xFF9E7A, 0xE8657A, 0xC85CC8, 0x7C6BFF, 0x4FC3E8 };
    private static readonly Vector4[] Col = Hex.Select(h => Surface.Rgb(h)).ToArray();
    private static readonly Vector4 Gold = Surface.Rgb(0xFFC94A), White = Surface.Rgb(0xFFF1E0);
    // where each callout is attached, and which way it is pushed out
    private static readonly Vector3[] Anchor = { new(0.35f, 0.25f, 0.95f), new(0.2f, 0.66f, 0.05f), new(0.80f, -0.28f, 0.25f), new(0.2f, 0.25f, -1.05f), new(0.35f, -0.62f, -0.72f), new(0, -1.05f, -0.42f) };

    private struct Node { public Vector3 P; public int R; public float Size, Hot, Gold; public int L0, LN; }
    private struct Spark { public int Link; public bool Rev; public float U, Spd, E; public bool Token; }

    private readonly Vector3[] _pt = new Vector3[PointN];
    private readonly byte[] _ptR = new byte[PointN];
    private readonly float[] _ptL = new float[PointN];
    private readonly Vector3[] _dust = new Vector3[DustN];
    private readonly Node[] _n = new Node[NodeN];
    private readonly List<(int A, int B, float Bow)> _links = new();
    private readonly int[] _adj;                        // link indices grouped by node
    private float[] _linkHot;
    private readonly Spark[] _sp = new Spark[MaxSparks];
    private int _spN;
    private readonly Vector2[] _tag = new Vector2[Regions];
    private readonly float[] _load = new float[Regions], _wave = new float[4];
    private readonly Vector3[] _scr = new Vector3[NodeN];
    private float _spin = 0.7f;
    private int _waveI, _focus;

    public BrainScene()
    {
        for (int i = 0; i < PointN; i++)
        {
            float ridge;
            do { _pt[i] = Shape(out int r, out ridge); _ptR[i] = (byte)r; } while (R01() > 0.05f + ridge * ridge * 1.1f); // crowd the points on the folds
            _ptL[i] = 0.12f + 0.88f * ridge * ridge;
        }
        for (int i = 0; i < DustN; i++) _dust[i] = RandDir() * (1.3f + 1.7f * R01());
        for (int i = 0; i < NodeN; i++)
        {
            var p = Shape(out int r, out _) * (0.35f + 0.65f * MathF.Pow(R01(), 0.35f));
            _n[i] = new Node { P = p, R = r, Size = 0.6f + 2.2f * MathF.Pow(R01(), 4) };
        }
        // synapses: nearest neighbours, plus long fibres between regions
        for (int i = 0; i < NodeN; i++)
        {
            int me = i;
            foreach (int j in Enumerable.Range(0, NodeN).Where(j => j != me).OrderBy(j => Vector3.DistanceSquared(_n[me].P, _n[j].P)).Take(4))
                if (i < j || R01() < 0.35f) _links.Add((i, j, R11() * 0.04f));
            if (R01() < 0.45f) _links.Add((i, Rng.Next(NodeN), 0.10f + 0.12f * R01()));
        }
        _links.RemoveAll(l => l.A == l.B);
        _linkHot = new float[_links.Count];
        var adj = new List<int>();
        var by = _links.SelectMany((l, i) => new[] { (N: l.A, I: i), (N: l.B, I: i) }).ToLookup(x => x.N, x => x.I);
        for (int i = 0; i < NodeN; i++) { _n[i].L0 = adj.Count; adj.AddRange(by[i]); _n[i].LN = adj.Count - _n[i].L0; }
        _adj = adj.ToArray();
        _focus = Enumerable.Range(0, NodeN).Where(i => _n[i].R == Front).MaxBy(i => _n[i].P.X + _n[i].P.Y * 0.4f + _n[i].P.Z * 0.6f);
    }

    /// <summary>A random point on the brain. <paramref name="ridge"/> is 1 on top of a fold and 0 inside a groove.</summary>
    private Vector3 Shape(out int region, out float ridge)
    {
        float pick = R01();
        if (pick < 0.035f) // brain stem
        {
            float t = R01(), a = R01() * MathF.Tau, r = 0.15f - 0.05f * t;
            region = Stem; ridge = 0.6f + 0.4f * MathF.Sin(t * 40);
            return new Vector3(MathF.Cos(a) * r, -0.52f - 0.75f * t, -0.28f - 0.22f * t + MathF.Sin(a) * r);
        }
        var d = RandDir();
        if (pick < 0.15f) // cerebellum: fine horizontal leaves
        {
            region = Cereb; ridge = 0.5f + 0.5f * MathF.Sin(d.Y * 34 + MathF.Abs(d.X) * 5);
            return new Vector3(d.X * 0.56f, d.Y * 0.30f - 0.60f, d.Z * 0.36f - 0.66f) * (1 + 0.02f * ridge);
        }
        // folds: thin bands where a warped sine field crosses zero
        float w1 = MathF.Sin(d.X * 5.1f + d.Z * 3.7f) + MathF.Sin(d.Y * 6.3f - d.Z * 4.4f + 1.7f), w2 = MathF.Sin(d.Z * 5.7f - d.X * 3.1f + 0.6f) + MathF.Cos(d.Y * 4.9f + d.X * 2.3f);
        float n = MathF.Sin(d.X * 9 + w1 * 1.9f) * MathF.Cos(d.Y * 10 + w2 * 1.7f) + 0.6f * MathF.Sin(d.Z * 13 + w1 * 1.5f + w2);
        ridge = MathF.Exp(-n * n * 14);
        var p = new Vector3(d.X * 0.74f, d.Y * 0.78f, d.Z * 1.04f);
        if (p.Y < 0) p.Y *= 0.72f;                                                     // flatter base
        p.X += MathF.Sign(p.X) * 0.12f * MathF.Exp(-Sq((p.Y + 0.28f) / 0.25f) - Sq((p.Z - 0.2f) / 0.45f)); // temporal lobes
        p *= 1 + 0.055f * (ridge - 0.5f) - 0.13f * MathF.Exp(-Sq(p.X / 0.055f)) * (d.Y > -0.2f ? 1 : 0);       // folds and the central fissure
        region = p.Z < -0.52f ? Back : p.Y < -0.08f && MathF.Abs(p.X) > 0.3f && p.Z < 0.62f ? Side : p.Z > 0.22f ? Front : Top;
        return p;
    }

    private static float Sq(float x) => x * x;

    private void Fire(int node, float e, bool token, int from = -1)
    {
        ref var n = ref _n[node];
        n.Hot = MathF.Min(1.6f, n.Hot + e);
        if (token) n.Gold = MathF.Min(1.5f, n.Gold + e);
        int fan = e > 0.75f ? 3 : e > 0.35f ? 2 : 1;
        for (int i = 0; i < fan && _spN < MaxSparks && n.LN > 0; i++)
        {
            int l = _adj[n.L0 + Rng.Next(n.LN)];
            if (l == from) continue;
            _sp[_spN++] = new Spark { Link = l, Rev = _links[l].B == node, Spd = 2.2f + 2.6f * R01(), E = e * (0.62f + 0.2f * R01()), Token = token };
        }
    }

    private int RandomIn(int region) { int i; int guard = 0; do i = Rng.Next(NodeN); while (_n[i].R != region && ++guard < 60); return i; }

    public override void Draw(Surface s, in Frame f)
    {
        float dt = f.Dt, k = s.K, grow = Smooth(0, 1.6f, f.Age);
        Simulate(f);
        _spin += dt * (0.10f + 0.25f * f.Gpu);
        var cam = new Cam(s, _spin + f.Yaw, 0.14f + 0.05f * MathF.Sin((float)f.T * 0.3f) + f.Pitch, 4.2f, 0.47f * f.Zoom, new Vector3(0, -0.14f, 0), 0.5f, 0.49f);

        // floor grid and dust: they give the turning brain a space to turn in
        for (int i = -8; i <= 8; i++)
            for (int j = 0; j < 2; j++)
            {
                float a = i * 0.3f, fade = 0.16f * (1 - MathF.Abs(i) / 9f) * grow;
                for (int q = -8; q < 8; q++)
                {
                    float b0 = q * 0.3f, b1 = b0 + 0.3f, e = fade * (1 - MathF.Abs(q + 0.5f) / 8.5f);
                    if (cam.Project(j == 0 ? new Vector3(a, -1.42f, b0) : new Vector3(b0, -1.42f, a), out var g0) && cam.Project(j == 0 ? new Vector3(a, -1.42f, b1) : new Vector3(b1, -1.42f, a), out var g1))
                        s.Line(g0.X, g0.Y, g1.X, g1.Y, Col[Stem] * e, 0.4f);
                }
            }
        foreach (var d in _dust) if (cam.Project(d, out var p)) s.Splat(p.X, p.Y, Col[Side] * (0.22f * p.Z * grow));

        // cortex
        float shell = 0.9f + 0.1f * MathF.Sin((float)f.T * 1.3f);
        for (int i = 0; i < PointN; i++)
        {
            var w = _pt[i];
            if (grow < 1) w *= 1 + (1 - grow) * (1.5f + 2.5f * ((i * 0x9E37 & 255) / 255f)); // entrance: the points fly in
            if (!cam.Project(w, out var p)) continue;
            int r = _ptR[i];
            float depth = Math.Clamp((p.Z - 0.78f) * 2.2f, 0.05f, 1.25f), l = _ptL[i] * depth * shell;
            for (int j = 0; j < _wave.Length; j++) if (_wave[j] < 2.6f) l *= 1 + 2.4f * MathF.Exp(-Sq((w - _n[_focus].P).Length() - _wave[j]) * 160) * (1 - _wave[j] / 2.6f);
            s.Splat(p.X, p.Y, Col[r] * (l * (0.17f + 0.62f * _load[r]) * k));
        }

        // synapses
        for (int i = 0; i < NodeN; i++) { ref var n = ref _n[i]; _scr[i] = cam.Project(grow < 1 ? n.P * (2 - grow) : n.P, out var p) ? p : new Vector3(float.NaN); }
        for (int i = 0; i < _links.Count; i++)
        {
            var (a, b, bow) = _links[i];
            Vector3 pa = _scr[a], pb = _scr[b];
            if (!(pa.Z + pb.Z > 0)) continue;
            float d = Math.Clamp((pa.Z + pb.Z) * 0.5f - 0.72f, 0.04f, 1), hot = _linkHot[i];
            _linkHot[i] = hot * MathF.Exp(-dt * 3.5f);
            var ca = Vector4.Lerp(Col[_n[a].R], White, MathF.Min(1, hot)) * (d * (0.10f + 0.25f * _load[_n[a].R] + 1.6f * hot) * grow);
            var cb = Vector4.Lerp(Col[_n[b].R], White, MathF.Min(1, hot)) * (d * (0.10f + 0.25f * _load[_n[b].R] + 1.6f * hot) * grow);
            var (va, vb) = (new Vector2(pa.X, pa.Y), new Vector2(pb.X, pb.Y));
            if (MathF.Abs(bow) < 0.06f) { s.Line(va.X, va.Y, vb.X, vb.Y, ca, cb, 0.42f * MathF.Max(1, k * 0.8f)); continue; }
            var up = new Vector2(0, -bow * cam.F);
            s.Curve(va, Vector2.Lerp(va, vb, 0.3f) + up, Vector2.Lerp(va, vb, 0.7f) + up, vb, ca, cb, 0.4f * MathF.Max(1, k * 0.8f), 10);
        }

        // sparks travelling on them
        for (int i = 0; i < _spN; i++)
        {
            ref var q = ref _sp[i];
            var (a, b, bow) = _links[q.Link];
            if (q.Rev) (a, b) = (b, a);
            if (!(_scr[a].Z + _scr[b].Z > 0)) continue;
            Vector2 va = new(_scr[a].X, _scr[a].Y), vb = new(_scr[b].X, _scr[b].Y), up = new(0, MathF.Abs(bow) < 0.06f ? 0 : -bow * cam.F);
            var c = (q.Token ? Gold : White) * (q.E * 2.6f);
            var at = Surface.Bezier(va, Vector2.Lerp(va, vb, 0.3f) + up, Vector2.Lerp(va, vb, 0.7f) + up, vb, q.U);
            var tail = Surface.Bezier(va, Vector2.Lerp(va, vb, 0.3f) + up, Vector2.Lerp(va, vb, 0.7f) + up, vb, MathF.Max(0, q.U - 0.22f));
            s.Line(tail.X, tail.Y, at.X, at.Y, c * 0.1f, c, 0.6f * k);
            s.Dot(at.X, at.Y, c, (q.Token ? 2.2f : 1.5f) * k);
        }

        // neurons
        for (int i = 0; i < NodeN; i++)
        {
            ref var n = ref _n[i];
            var p = _scr[i];
            if (!(p.Z > 0)) continue;
            float d = Math.Clamp((p.Z - 0.74f) * 2, 0.08f, 1.2f);
            var c = Vector4.Lerp(Vector4.Lerp(Col[n.R], White, MathF.Min(1, n.Hot)), Gold, MathF.Min(1, n.Gold)) * (d * (0.45f + 0.7f * _load[n.R] + 2.2f * n.Hot));
            s.Dot(p.X, p.Y, c, (0.7f + 0.9f * n.Size + 1.8f * n.Hot) * k * p.Z);
            if (n.Hot > 0.6f) s.Dot(p.X, p.Y, c * 0.12f, 11 * k * n.Hot);
        }

        Focus(s, f, k, grow);
        Callouts(s, f, cam, k, grow);
    }

    private void Simulate(in Frame f)
    {
        float dt = f.Dt;
        _load[Front] = f.Gpu; _load[Top] = f.Vram; _load[Side] = f.Ram; _load[Back] = f.Cpu; _load[Cereb] = f.MemCtrl; _load[Stem] = f.Pcie;
        for (int i = 0; i < NodeN; i++) { ref var n = ref _n[i]; n.Hot *= MathF.Exp(-dt * 4); n.Gold *= MathF.Exp(-dt * 2.2f); }
        for (int i = 0; i < _wave.Length; i++) _wave[i] += dt * 1.5f;

        for (int i = 0; i < _spN;)
        {
            ref var q = ref _sp[i];
            _linkHot[q.Link] = MathF.Max(_linkHot[q.Link], q.E * 0.5f);
            if ((q.U += q.Spd * dt) < 1) { i++; continue; }
            var (link, e, token) = (q.Link, q.E, q.Token);
            int to = q.Rev ? _links[link].A : _links[link].B;
            _sp[i] = _sp[--_spN];
            if (e > 0.16f) Fire(to, e, token, link);
        }

        for (int i = 0; i < f.Tokens; i++) Fire(i == 0 ? _focus : RandomIn(Front), 1, true);
        if (f.Tokens > 0 && _wave[(_waveI + 3) % 4] > 0.55f) { _wave[_waveI] = 0; _waveI = (_waveI + 1) % 4; }
        for (int r = 0; r < Regions; r++)
            for (int n = Events(26 * _load[r] * (r == Stem ? 0.5f : 1), dt); n > 0; n--) Fire(RandomIn(r), 0.45f, false);
        if (f.Phase == GenPhase.Prefill) for (int n = Events(70, dt); n > 0; n--) Fire(RandomIn(Back), 0.7f, false); // reading: input arrives from the back
    }

    /// <summary>The active model: a gold neuron with a beam across the picture and rings that expand while it writes.</summary>
    private void Focus(Surface s, in Frame f, float k, float grow)
    {
        var p = _scr[_focus];
        if (f.Data.Model.Length == 0 || !(p.Z > 0)) return;
        float on = grow * (f.Phase == GenPhase.Idle ? 0.55f : 1), hot = MathF.Min(1, _n[_focus].Hot);
        float half = s.W * 0.30f * grow;
        s.Line(p.X - half, p.Y, p.X, p.Y, default, Gold * (1.3f * on), 0.6f * k);
        s.Line(p.X, p.Y, p.X + half, p.Y, Gold * (1.3f * on), default, 0.6f * k);
        s.Dot(p.X, p.Y, Gold * (2.2f + 2 * hot), (4.5f + 3 * hot) * k);
        s.Dot(p.X, p.Y, Gold * (0.22f * on), 26 * k);
        for (int i = 0; i < _wave.Length; i++)
            if (_wave[i] < 1.6f) s.Ring(p.X, p.Y, (8 + 62 * _wave[i]) * k, Gold * (0.9f * (1 - _wave[i] / 1.6f)), 0.5f * k);
        string state = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => NeuralTelemetry.Controls.Fmt.Num(f.Tps, 1) + " TOK/S", _ => "IN MEMORY" };
        s.Label(p.X + 12 * k, p.Y - 34 * k, Short(f.Data.Model), Gold, LabelKind.Card, state);
    }

    /// <summary>Region values in two columns beside the brain, joined to their region. They glide when a region turns to the other side.</summary>
    private void Callouts(Surface s, in Frame f, in Cam cam, float k, float grow)
    {
        if (grow < 0.9f || s.W < 420) return;
        Span<float> free = stackalloc float[2];                 // next free height on each side
        free[0] = MathF.Max(125, s.H * 0.2f); free[1] = s.H * 0.1f;  // the readout covers the top-left corner of the dashboard
        for (int r = 0; r < Regions; r++)
        {
            string text = r switch
            {
                Front => f.HasGpu ? "GPU " + Fmt.Num(f.Gpu * 100, 0) + "%" : "",
                Top => f.VramTotalGb > 0 ? "VRAM " + Fmt.Num(f.VramGb, 1) + "/" + Fmt.Num(f.VramTotalGb, 1) + " GB" : "",
                Side => "RAM " + Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 0) + " GB",
                Back => "CPU " + Fmt.Num(f.Cpu * 100, 0) + "%",
                Cereb => f.HasPower ? "MEM BUS " + Fmt.Num(f.MemCtrl * 100, 0) + "%" : "",
                _ => f.HasPcie ? "PCIe " + Fmt.Num(Math.Round((f.RxMBs + f.TxMBs) / 10) * 10, 0) + " MB/s" : "",
            };
            if (text.Length == 0 || !cam.Project(Anchor[r], out var p)) continue;
            int side = p.X > s.W * 0.5f ? 1 : 0;
            float w = text.Length * 6.1f + 10, y = MathF.Max(free[side], MathF.Min(p.Y - 12 * k, s.H - 40)); // a low stage has less room than the labels want
            free[side] = y + 24;
            var to = new Vector2(side == 1 ? s.W * 0.80f : s.W * 0.20f - w, y);
            _tag[r] = _tag[r] == default ? to : Vector2.Lerp(_tag[r], to, 1 - MathF.Exp(-f.Dt * 6));
            var at = _tag[r];
            float edge = at.X + (at.X + w * 0.5f > p.X ? -2 : w + 2), bend = edge + (at.X + w * 0.5f > p.X ? -14 : 14) * k;
            var c = Col[r] * (p.Z > 1 ? 0.8f : 0.4f);
            s.Line(p.X, p.Y, bend, at.Y + 8, c, 0.5f);
            s.Line(bend, at.Y + 8, edge, at.Y + 8, c, 0.5f);
            s.Dot(p.X, p.Y, Col[r] * 1.4f, 2.4f * k);
            s.Label(at.X, at.Y, text, Col[r], LabelKind.Tag);
        }
    }
}
