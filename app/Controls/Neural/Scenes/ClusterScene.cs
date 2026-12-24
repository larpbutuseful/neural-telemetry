using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>Every PC of the network as one hologram: this one in the middle, the others on a ring, all tied to a shared core by nerve fibres. Alone, its engines take the ring.</summary>
public sealed class ClusterScene : Scene
{
    public override string Legend => "1 LIGHT = 1 TOKEN  //  EACH TOWER IS A PC  //  SLAB LEVEL = VRAM USED  //  RING SPEED = GPU LOAD";

    private enum Kind : byte { Self, App, Engine, Worker, Sat } // Sat = an engine of this PC, shown while it is the only one
    private const int MaxNodes = 16, MaxGpu = 8, MaxFib = 260, PoolN = 9000, DustN = 1500, MaxPulse = 1600;
    private const float CoreY = 1.62f, SelfTop = 0.98f, Rim = 3.5f, HexR = 0.19f;

    private static readonly Vector4 Amber = Surface.Rgb(0xFFA22E), Gold = Surface.Rgb(0xFFD277), Blue = Surface.Rgb(0x2C62FF), Cyan = Surface.Rgb(0x35D6FF), Ice = Surface.Rgb(0xBFE6FF),
        Deep = Surface.Rgb(0x2447C8), Ghost = Surface.Rgb(0x8E9BFF), Mint = Surface.Rgb(0x3DF0C0), Grey = Surface.Rgb(0x6F83A8);

    private sealed class Node
    {
        public string Id = "", Title = "", Sub = "", Brief = "", Host = "";
        public Kind Kind;
        public bool Gone, Online, Moved;
        public float P, Wait, A, ATo, R, RTo, Size, SizeTo, Load = -1, Cpu = -1, Ram = -1, Busy, Spin, Acc, Tps, Lit, Rot, Blip;
        public int Gpus, Spot, Salt, Side; // Side: -1 left, 1 right, 0 not placed yet
        public readonly float[] Fill = new float[MaxGpu], FillTo = new float[MaxGpu], Use = new float[MaxGpu], Fan = new float[MaxGpu]; // Fill and Use: -1 = not shared
        public Vector3 Pos;
        public Vector4 Col;
        public Vector2 Tag;
    }
    private struct Fibre { public float A, R, X, Z, L; public Vector3 End; }
    private struct Pulse { public Node N; public int J; public float U, Spd; public bool Out; }

    private readonly List<Node> _nodes = new();
    private readonly Node _self;
    private readonly Fibre[] _fib = new Fibre[MaxFib];
    private readonly Vector4[] _pool = new Vector4[PoolN];       // points of a unit box (y 0..1), w = brightness
    private readonly Vector3[] _dust = new Vector3[DustN];
    private readonly Vector2[] _hex, _hexV = new Vector2[6];
    private readonly Pulse[] _pulse = new Pulse[MaxPulse];
    private readonly (Vector3 A, Vector3 B, float L)[] _orb = new (Vector3, Vector3, float)[48];
    private readonly float[] _wave = { 9, 9, 9 };
    private readonly List<Vector4> _placed = new(), _bodies = new(); // x, y, w, h: cards, and what they should not cover
    private readonly HashSet<string> _seen = new();
    private StageData? _data;
    private int _pulseN, _waveI, _more, _peers;
    private float _ease, _spin, _sweep, _heat, _reach = 2, _inflow, _writing;
    // the machine being drawn
    private Cam _cam;
    private Vector3 _o;
    private float _sz, _sn, _cs, _k, _lum;

    public ClusterScene()
    {
        _self = new Node { Kind = Kind.Self, Size = 1, SizeTo = 1, Col = Amber, Salt = 3 };
        _nodes.Add(_self);
        for (int i = 0; i < MaxFib; i++) _fib[i] = new Fibre { A = R01() * MathF.Tau, R = MathF.Sqrt(R01()), X = R11(), Z = R11(), L = 0.22f + 1.5f * MathF.Pow(R01(), 4), End = RandDir() };
        for (int i = 0; i < PoolN; i++)
        {
            var q = new Vector3(R11() / 2, R01(), R11() / 2);
            int face = Rng.Next(5), edge = Rng.Next(100);
            if (face < 2) q.X = face - 0.5f; else if (face < 4) q.Z = face - 2.5f; else q.Y = R01() < 0.6f ? 1 : q.Y;
            if (edge < 34) { q.X = MathF.CopySign(0.5f, q.X); q.Z = MathF.CopySign(0.5f, q.Z); }
            _pool[i] = new Vector4(q, edge < 34 ? 1.1f : 0.25f + 0.75f * R01());
        }
        for (int i = 0; i < DustN; i++) { float a = R01() * MathF.Tau, r = 0.5f + (Rim - 0.4f) * MathF.Sqrt(R01()); _dust[i] = new Vector3(MathF.Cos(a) * r, 2.4f * MathF.Pow(R01(), 1.7f), MathF.Sin(a) * r); }
        for (int i = 0; i < _orb.Length; i++) { var a = RandDir(); var b = Vector3.Normalize(Vector3.Cross(a, RandDir())); _orb[i] = (a, b, 0.3f + 0.7f * R01()); }
        var hex = new List<Vector2>();
        for (int q = -14; q <= 14; q++)
            for (int r = -14; r <= 14; r++)
            {
                var c = new Vector2(HexR * 1.5f * q, HexR * MathF.Sqrt(3) * (r + q * 0.5f));
                if (c.Length() < Rim) hex.Add(c);
            }
        _hex = hex.ToArray();
        for (int i = 0; i < 6; i++) { var (s, c) = MathF.SinCos(i * MathF.Tau / 6); _hexV[i] = new Vector2(c, s) * HexR; }
    }

    // ---------- data ----------
    /// <summary>Matches the machines by id: new ones are assembled, missing ones dissolve, the others keep their place as far as possible.</summary>
    private void Sync(in Frame f)
    {
        var d = f.Data;
        MachineInfo? me = null;
        foreach (var m in d.Machines) if (m.Self) { me = m; break; }
        Describe(_self, me, d);
        if (d.Gpus.Count > 0) // the local sensors are fresher than the network's copy
        {
            _self.Gpus = Math.Min(MaxGpu, d.Gpus.Count);
            for (int i = 0; i < _self.Gpus; i++) { var g = d.Gpus[i]; _self.FillTo[i] = Part(g.VramUsedGb, g.VramTotalGb); _self.Use[i] = double.IsFinite(g.Utilization) ? Math.Clamp((float)g.Utilization / 100, 0, 1) : -1; }
            _self.Host = Cards(d.Gpus.Select(g => (g.Name, g.VramUsedGb, g.VramTotalGb)));
        }

        _seen.Clear();
        _seen.Add(_self.Id);
        int n = 0;
        _more = 0;
        bool first = _data == null;
        foreach (var m in d.Machines)
        {
            if (m.Self) continue;
            string id = "m" + (m.Id.Length > 0 ? m.Id : m.Address.Length > 0 ? m.Address : m.Name);
            if (_seen.Contains(id)) continue;
            if (n == MaxNodes - 1) { _more++; continue; }
            _seen.Add(id);
            Describe(Find(id, m.Source switch { "engine" => Kind.Engine, "worker" => Kind.Worker, _ => Kind.App }, first ? n : 0), m, d);
            n++;
        }
        _peers = n;
        if (n == 0) // alone: its engines are the satellites
            foreach (var e in (IEnumerable<string>)(me is { Engines.Count: > 0 } ? me.Engines : d.Servers))
            {
                if (n == 8) break;
                if (!_seen.Add("e" + e)) continue;
                var s = Find("e" + e, Kind.Sat, first ? n : 0);
                bool on = d.Model.Length > 0 && d.Provider.Length > 0 && string.Equals(e, d.Provider, StringComparison.OrdinalIgnoreCase);
                s.Online = true; s.Col = on ? Amber : Vector4.Lerp(Blue, Cyan, 0.65f); s.Load = on ? 0 : -1;
                s.Title = Short(e, 22); s.Brief = on ? "MODEL IN MEMORY" : "ENGINE READY"; s.Sub = on ? Short(d.Model, 24) + "\nIN MEMORY" : "ENGINE READY";
                n++;
            }

        // a machine keeps its side for as long as it stays; one changes over only when the sides get uneven
        int left = 0, right = 0;
        foreach (var x in _nodes) if (x != _self && !_seen.Contains(x.Id)) x.Gone = true; else if (x.Side > 0) right++; else if (x.Side < 0) left++;
        for (int i = _nodes.Count - 1; i > 0; i--)
        {
            var x = _nodes[i];
            if (x.Gone) continue;
            if (x.Side > 0 && right > left + 1) { right--; x.Side = 0; } else if (x.Side < 0 && left > right + 1) { left--; x.Side = 0; }
        }
        float size = n <= 4 ? 1 : n <= 7 ? 0.84f : n <= 10 ? 0.72f : 0.60f;
        int ri = 0, li = 0;
        foreach (var x in _nodes) if (x != _self && !x.Gone && x.Side == 0) { x.Side = right <= left ? 1 : -1; if (x.Side > 0) right++; else left++; }
        foreach (var x in _nodes)
        {
            if (x == _self || x.Gone) continue;
            bool r = x.Side > 0;
            int i = r ? ri++ : li++, c = r ? right : left;
            float u = c == 1 ? (n == 1 ? 0.42f : 0.5f) : i / (c - 1f);
            x.ATo = (r ? 1 : -1) * (0.60f + u * 1.40f + (r || n < 2 ? 0 : 0.10f)); // from the back to the front, never straight in front of this PC
            x.SizeTo = x.Kind == Kind.Worker ? size * 0.8f : size;
            x.RTo = x.Kind == Kind.Worker ? 1.22f : x.Kind == Kind.Sat ? 1.55f : 1.95f + (c > 4 ? (i % 2 == 0 ? 0.24f : -0.36f) : 0);
            if (!x.Moved) { x.Moved = true; x.A = x.ATo; x.R = x.RTo; x.Size = x.SizeTo; }
        }
        _data = d;
    }

    private Node Find(string id, Kind kind, int order)
    {
        foreach (var x in _nodes) if (x.Id == id) { x.Gone = false; x.Kind = kind; return x; }
        int salt = 17;
        foreach (char c in id) salt = salt * 31 + c & 0xFFFFFF;
        var n = new Node { Id = id, Kind = kind, Salt = salt, Wait = 0.45f + 0.16f * order, Rot = (salt % 100 - 50) * 0.006f };
        Array.Fill(n.Fill, -1);
        _nodes.Add(n);
        return n;
    }

    private static float Part(double used, double total) => total > 0 && double.IsFinite(used) ? (float)Math.Clamp(used / total, 0, 1) : -1;

    private static void Describe(Node n, MachineInfo? m, StageData d)
    {
        string name = m == null ? "" : m.Name.Trim() is { Length: > 0 } a ? a : m.Address;
        n.Title = Short(name.Length > 0 ? name : n.Kind == Kind.Self ? "THIS PC" : "UNNAMED PC", 20);
        n.Online = n.Kind == Kind.Self || m is { Online: true };
        n.Gpus = Math.Min(MaxGpu, m?.Gpus.Count ?? 0);
        float load = -1;
        for (int i = 0; i < n.Gpus; i++)
        {
            var g = m!.Gpus[i];
            n.FillTo[i] = n.Online ? Part(g.VramUsedGb, g.VramTotalGb) : -1; // the last figures of a PC that is off are not true any more
            n.Use[i] = n.Online && g.Load >= 0 ? MathF.Min(1, (float)g.Load / 100) : -1;
            load = MathF.Max(load, n.Use[i]);
        }
        n.Load = load;
        n.Cpu = n.Online && m is { CpuPct: >= 0 } ? MathF.Min(1, (float)m.CpuPct / 100) : -1;
        n.Ram = m == null || !n.Online ? -1 : Part(m.RamUsedGb, m.RamTotalGb);
        n.Tps = n.Online && m != null && double.IsFinite(m.Tps) ? Math.Clamp((float)m.Tps, 0, 400) : 0;
        n.Host = m == null ? "" : Cards(m.Gpus.Select(g => (g.Name, g.VramUsedGb, g.VramTotalGb)));
        if (n.Kind == Kind.Self) return;
        n.Col = !n.Online ? Grey : n.Kind == Kind.Engine ? Ghost : n.Kind == Kind.Worker ? Mint : Vector4.Lerp(Blue, Cyan, 0.45f + 0.5f * (n.Salt % 97 / 97f));
        n.Brief = !n.Online ? "OFFLINE" : n.Tps > 0 ? Fmt.Num(n.Tps, 1) + " TOK/S" : n.Kind == Kind.Worker ? "LENDS ITS HARDWARE" : n.Kind == Kind.Engine ? (m!.Engines.Count > 0 ? Short(m.Engines[0], 20) : "LLM SERVER") : "IDLE";
        n.Sub = !n.Online ? n.Brief : string.Join('\n', new[] { n.Host, m!.Models.Count > 0 ? Short(m.Models[0], 24) + (m.Models.Count > 1 ? " +" + (m.Models.Count - 1) : "") : "", n.Brief }.Where(x => x.Length > 0));
    }

    /// <summary>"2x RTX 3090  38/48 GB". GPUs of another kind are only counted.</summary>
    private static string Cards(IEnumerable<(string Name, double Used, double Total)> gpus)
    {
        static string Plain(string n) { int i = n.IndexOf(" #", StringComparison.Ordinal); return (i > 0 ? n[..i] : n).Replace("NVIDIA ", "").Replace("GeForce ", "").Replace("AMD ", "").Replace("Intel", "").Replace("(R)", "").Replace("(TM)", "").Trim(); }
        var all = gpus.GroupBy(g => Plain(g.Name)).OrderByDescending(g => g.Max(x => x.Total)).ToArray();
        if (all.Length == 0) return "";
        var top = all[0];
        double total = top.Sum(x => x.Total), used = top.Sum(x => double.IsFinite(x.Used) ? x.Used : 0);
        int others = all.Skip(1).Sum(g => g.Count());
        return ((top.Count() > 1 ? top.Count() + "x " : "") + Short(top.Key.Length > 0 ? top.Key : "GPU", 17) + (total >= 1 ? "  " + Fmt.Num(used, 0) + "/" + Fmt.Num(total, 0) + " GB" : "") + (others > 0 ? " +" + others : "")).Trim();
    }

    // ---------- frame ----------
    public override void Draw(Surface s, in Frame f)
    {
        if (!ReferenceEquals(f.Data, _data)) Sync(f);
        float t = (float)f.T, wide = Math.Clamp((float)s.W / s.H, 0.5f, 2.2f), tall = Smooth(1.25f, 0.65f, wide), grow = Smooth(0, 1.6f, f.Age);
        _k = s.K;
        float reach = 1.3f, ax = 0.70f + 0.42f * Smooth(0.7f, 1.8f, wide), az = 1.30f - 0.42f * Smooth(0.7f, 1.7f, wide) - 0.08f * Smooth(1.7f, 2.2f, wide);
        foreach (var x in _nodes) if (x != _self && !x.Gone) reach = MathF.Max(reach, x.RTo * ax + 0.55f);
        _reach += (reach - _reach) * (1 - MathF.Exp(-f.Dt * 2));
        Simulate(f, ax, az);
        float px = MathF.Min(s.W * 0.47f / _reach, s.H * (0.37f - 0.02f * tall)), pitch = Math.Clamp(0.34f + 0.42f * tall + 0.03f * MathF.Sin(t * 0.21f) + f.Pitch, 0.04f, 1.45f), yaw = 0.24f * MathF.Sin(t * 0.13f) + f.Yaw;
        _cam = new Cam(s, yaw, pitch, 5.6f, px / MathF.Min(s.W, s.H) * f.Zoom, new Vector3(0, 0.80f, 0), 0.5f, 0.45f);

        Floor(s, f, grow, yaw);
        foreach (var n in _nodes) if (n.P > 0.01f) { Bundle(s, n, t); Machine(s, n, f, t, yaw); }
        Core(s, t, grow);
        Pulses(s);
        if (f.Age > 1.2f && s.W >= 420) Labels(s, f);
    }

    private void Simulate(in Frame f, float ax, float az)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 3), glide = 1 - MathF.Exp(-dt * 2.2f);
        bool alone = _peers == 0;
        // this PC at frame rate: the monitored card, the memory, the processor
        _self.Cpu = f.Cpu; _self.Ram = f.RamTotalGb > 0 ? f.Ram : -1; _self.Load = f.HasGpu ? f.Gpu : _self.Load; _self.Tps = f.Phase == GenPhase.Write ? (float)f.Tps : 0;
        for (int i = 0; i < _self.Gpus && i < f.Data.Gpus.Count; i++) if (f.Data.Gpus[i].Monitored) { if (f.VramTotalGb > 0) _self.FillTo[i] = f.Vram; if (f.HasGpu) _self.Use[i] = f.Gpu; }
        _spin += dt * 0.16f;
        _self.Rot = 0.42f + 0.42f * MathF.Sin(_spin * 1.1f); // it shows its front, never only an edge
        _ease = 1 - MathF.Exp(-dt * 5.5f);
        _sweep = (_sweep + dt * 0.75f) % MathF.Tau;
        _heat *= MathF.Exp(-dt * 2.6f);
        _writing += ((f.Phase == GenPhase.Write ? 1 : 0) - _writing) * ease;
        _inflow = f.Phase == GenPhase.Prefill ? _inflow + dt * 0.8f : 0;
        for (int i = 0; i < _wave.Length; i++) _wave[i] += dt * 1.15f;

        Node? speaker = null;
        for (int i = _nodes.Count - 1; i >= 0; i--)
        {
            var n = _nodes[i];
            if ((n.Wait -= dt) <= 0) n.P = Math.Clamp(n.P + dt * (n.Gone ? -0.9f : 0.7f), 0, 1);
            if (n.Gone && n.P <= 0) { for (int j = 0; j < _pulseN;) if (_pulse[j].N == n) _pulse[j] = _pulse[--_pulseN]; else j++; _nodes.RemoveAt(i); continue; }
            n.A += (n.ATo - n.A) * glide; n.R += (n.RTo - n.R) * glide; n.Size += (n.SizeTo - n.Size) * glide;
            n.Pos = n == _self ? default : new Vector3(MathF.Sin(n.A) * n.R * ax, 0, -MathF.Cos(n.A) * n.R * az);
            n.Busy += ((n.Tps > 0 ? 1 : 0) - n.Busy) * ease;
            n.Lit += ((n.Online ? 1 : 0.2f) - n.Lit) * ease;
            n.Blip *= MathF.Exp(-dt * 1.8f);
            if (_peers > 0 && n != _self) { float a = _sweep - MathF.Atan2(n.Pos.Z, n.Pos.X); a -= MathF.Tau * MathF.Floor(a / MathF.Tau); if (a < dt * 0.8f) n.Blip = 1; }
            n.Spin += dt * (n.Load < 0 ? 0 : 0.12f + 5 * n.Load);
            for (int g = 0; g < n.Gpus; g++) { n.Fill[g] = n.FillTo[g] < 0 ? -1 : MathF.Max(0, n.Fill[g]) + (n.FillTo[g] - MathF.Max(0, n.Fill[g])) * ease; n.Fan[g] += dt * MathF.Max(0, n.Use[g]) * 11; }
            if (n.Kind == Kind.Sat && n.Load >= 0) speaker = n;
            if (n == _self || n.Gone || n.Kind == Kind.Sat) continue;
            n.Acc = n.Tps > 0 ? n.Acc + n.Tps * dt : 0; // its own tokens, at the rate it reports
            for (; n.Acc >= 1; n.Acc--) Emit(n, 0, false);
        }
        for (int i = 0; i < f.Tokens; i++) Emit(_self, -0.10f * i / f.Tokens, false);
        for (int i = 0; i < _pulseN;)
        {
            ref var p = ref _pulse[i];
            if ((p.U += p.Spd * dt) < 1) { i++; continue; }
            bool relay = p.N == _self && alone && speaker != null, core = !p.Out;
            _pulse[i] = _pulse[--_pulseN];
            if (!core) continue;
            _heat = MathF.Min(1.2f, _heat + 0.10f);
            if (_wave[(_waveI + 2) % 3] > 0.7f) { _wave[_waveI] = 0; _waveI = (_waveI + 1) % 3; }
            if (relay) Emit(speaker!, 0, true); // alone, the text leaves through the engine that serves the model
        }
    }

    private void Emit(Node n, float u, bool outward) { if (_pulseN < MaxPulse && n.P > 0.9f) _pulse[_pulseN++] = new Pulse { N = n, J = Rng.Next(Fibres(n)), U = u, Spd = 0.75f + 0.3f * R01(), Out = outward }; }

    // ---------- geometry ----------
    private Vector3 L(float x, float y, float z) => _o + new Vector3(x * _cs + z * _sn, y, z * _cs - x * _sn) * _sz;
    private static float Depth(float z) => Math.Clamp((z - 0.62f) * 2.1f, 0.12f, 1.35f);

    private void Wire(Surface s, in Vector3 a, in Vector3 b, in Vector4 ca, in Vector4 cb, float hw = 0.45f)
    {
        if (_cam.Project(a, out var p) && _cam.Project(b, out var q)) s.Line(p.X, p.Y, q.X, q.Y, ca * Depth(p.Z), cb * Depth(q.Z), hw * MathF.Max(0.9f, _k));
    }

    private int Fibres(Node n) => n == _self ? 160 : Math.Clamp(340 / Math.Max(1, _nodes.Count - 1), 24, 90);

    /// <summary>Fibre <paramref name="j"/> of a machine at <paramref name="u"/>: 0 = the machine, 1 = where it goes (the core; for a worker, this PC).</summary>
    private Vector3 At(Node n, int j, float u)
    {
        ref var q = ref _fib[(j + n.Salt) % MaxFib];
        float v = 1 - u, v4 = v * v * v * v, a = q.A + 1.7f * u + _spin * 0.5f;
        if (n == _self)
        {
            if (j % 5 < 3) // roots: a cage around the tower that closes above it
            {
                float r = (0.62f + 0.55f * v4 * v4 * v4 - 0.54f * Smooth(0.42f, 0.86f, u)) * (0.86f + 0.22f * q.R);
                return new Vector3(MathF.Cos(a) * r, 0.02f + (CoreY - 0.02f) * u, MathF.Sin(a) * r);
            }
            var (sn, cs) = MathF.SinCos(_self.Rot);
            float x = q.X * 0.40f, z = q.Z * 0.15f, w = v * v, b = 0.10f * q.R * 4 * u * v;
            return new Vector3((x * cs + z * sn) * w + MathF.Cos(a) * b, SelfTop + (CoreY - SelfTop) * u, (z * cs - x * sn) * w + MathF.Sin(a) * b);
        }
        float top = n.Kind == Kind.Sat ? 0.62f : 0.66f * n.Size;
        var p0 = n.Pos + new Vector3(0, top, 0);
        Vector3 p1, p2, p3;
        if (n.Kind == Kind.Worker) { p0.Y = 0.4f * n.Size; p1 = n.Pos * 0.85f + new Vector3(0, 0.85f, 0); p2 = n.Pos * 0.65f + new Vector3(0, 0.8f, 0); p3 = n.Pos * (0.35f / MathF.Max(0.4f, n.R)) + new Vector3(0, 0.45f, 0); }
        else { p1 = n.Pos * 0.96f + new Vector3(0, 1.30f, 0); p2 = n.Pos * 0.45f + new Vector3(0, CoreY + 0.30f, 0); p3 = new Vector3(0, CoreY, 0); }
        var c = p0 * (v * v * v) + p1 * (3 * v * v * u) + p2 * (3 * v * u * u) + p3 * (u * u * u);
        float u5 = u * u * u * u * u, thick = 0.13f * q.R * MathF.Sqrt(MathF.Max(0, 4 * u * v)) * (0.6f + 0.4f * n.Size), len = MathF.Max(0.01f, n.Pos.Length());
        var side = new Vector3(-n.Pos.Z / len, 0, n.Pos.X / len) * MathF.Cos(a) + new Vector3(0, MathF.Sin(a), 0);
        return c + side * thick + new Vector3(q.X * 0.34f, 0, q.Z * 0.18f) * (n.Size * v4) + q.End * (0.19f * u5);
    }

    private void Bundle(Surface s, Node n, float t)
    {
        int count = Fibres(n), seg = n == _self ? 18 : 12;
        float grown = Smooth(0.35f, 1, n.P) * (n.Gone ? n.P : 1), flow = n.Kind == Kind.Worker ? 1 : n.Busy;
        if (grown <= 0) return;
        var end = n.Kind == Kind.Worker ? Vector4.Lerp(Mint, Amber, 0.6f) : n == _self ? Vector4.Lerp(Gold, Ice, 0.35f) : Vector4.Lerp(n.Col, Ice, 0.45f);
        float lum = (n == _self ? 0.15f + 0.12f * _writing : 0.13f + 0.15f * n.Busy) * n.Lit * (_nodes.Count > 9 ? 0.75f : 1) * (n.Kind == Kind.Engine ? 0.55f : 1);
        for (int j = 0; j < count; j++)
        {
            float l = _fib[(j + n.Salt) % MaxFib].L * lum, ph = _fib[(j + n.Salt * 3) % MaxFib].A;
            Vector3 last = default;
            Vector4 cl = default;
            for (int i = 0; i <= seg; i++)
            {
                float u = grown * i / seg, w = 0.5f + 0.5f * MathF.Sin(u * 9 - t * (0.4f + 2.6f * flow) + ph);
                if (!_cam.Project(At(n, j, u), out var p)) { cl = default; last = new Vector3(float.NaN); continue; }
                var c = Vector4.Lerp(n.Col, end, u * u) * (l * Depth(p.Z) * (0.40f + 1.2f * w * w * w) * (1 - 0.72f * Smooth(0.78f, 1, u))); // they thin out in the core, or it would burn white
                if (i > 0) s.Line(last.X, last.Y, p.X, p.Y, cl, c, 0.42f * MathF.Max(0.9f, _k));
                last = p; cl = c;
            }
        }
    }

    private void Pulses(Surface s)
    {
        for (int i = 0; i < _pulseN; i++)
        {
            ref var q = ref _pulse[i];
            if (q.U < 0) continue;
            var c = (q.N == _self || q.Out ? Gold : Vector4.Lerp(q.N.Col, Ice, 0.45f)) * (1.9f * MathF.Min(1, MathF.Pow(110f / Math.Max(1, _pulseN), 0.7f))); // a crowd of lights must not melt into a white band
            Vector3 last = default;
            for (int j = 0; j < 6; j++) // head first, then the tail
            {
                float u = q.U - j * 0.018f;
                if (u < 0 || !_cam.Project(At(q.N, q.J, q.Out ? 1 - u : u), out var p)) break;
                if (j == 0) { s.Dot(p.X, p.Y, c * Depth(p.Z), 2.1f * _k * p.Z); s.Dot(p.X, p.Y, c * 0.07f, 9 * _k); }
                else s.Line(last.X, last.Y, p.X, p.Y, c * (0.55f * (1 - (j - 1) / 5f)), c * (0.55f * (1 - j / 5f)), 0.7f * _k);
                last = p;
            }
        }
    }

    // ---------- the place ----------
    private void Floor(Surface s, in Frame f, float grow, float yaw)
    {
        float hw = 0.42f, seen = Rim * grow;
        foreach (var c in _hex)
        {
            float r = c.Length();
            if (r > seen) continue;
            float e = 0.085f * (1 - r / Rim) + 0.012f, hot = 0;
            if (_peers > 0) { float a = _sweep - MathF.Atan2(c.Y, c.X); a -= MathF.Tau * MathF.Floor(a / MathF.Tau); hot = MathF.Exp(-a * 2.6f) * 0.42f * (1 - r / Rim); } // the radar: it only runs in a network
            foreach (float w in _wave) { float d = MathF.Abs(w * 2.1f - r); if (d < 0.22f && w < 1.6f) hot += (1 - d / 0.22f) * 0.45f * (1 - w / 1.6f); }
            if (_inflow > 0) { float d = MathF.Abs(2.6f * (1 - _inflow % 1) - r); if (d < 0.25f) hot += (1 - d / 0.25f) * 0.55f; } // reading: the prompt flows in
            var ca = Vector4.Lerp(Deep, _inflow > 0 ? Amber : Cyan, MathF.Min(1, hot * 2.4f)) * (e + hot * 0.6f);
            for (int i = 0; i < 3; i++) Wire(s, new Vector3(c.X + _hexV[i].X, 0, c.Y + _hexV[i].Y), new Vector3(c.X + _hexV[i + 1].X, 0, c.Y + _hexV[i + 1].Y), ca, ca, hw);
            if (_cam.Project(new Vector3(c.X + _hexV[0].X, 0, c.Y + _hexV[0].Y), out var p)) s.Splat(p.X, p.Y, Vector4.Lerp(Blue, Ice, MathF.Min(1, hot * 2)) * ((0.35f + 2 * hot) * Depth(p.Z) * _k));
        }
        if (_peers > 0) Wire(s, default, new Vector3(MathF.Cos(_sweep), 0, MathF.Sin(_sweep)) * (Rim * 0.95f * grow), Cyan * 0.5f, default, 0.6f);
        for (int i = 0; i < 4; i++) Arc(s, default, 1.02f + i * 0.62f, 0, 0, MathF.Tau * grow, 72, Blue * (0.22f - 0.04f * i), 0.4f);
        for (int i = 0; i < 180; i++) // graduation, and a far wall of light
        {
            var (sn, cs) = MathF.SinCos(i * MathF.Tau / 180);
            float a = i % 15 == 0 ? 0.10f : i % 5 == 0 ? 0.055f : 0.03f, h = (0.12f + 0.55f * MathF.Pow(_fib[i].L, 0.7f)) * (0.85f + 0.15f * MathF.Sin((float)f.T * 0.6f + i)) * grow;
            Wire(s, new Vector3(cs, 0, sn) * 2.88f, new Vector3(cs, 0, sn) * (2.88f + a), Cyan * 0.35f, Cyan * 0.35f, 0.4f);
            Wire(s, new Vector3(cs * Rim, 0, sn * Rim), new Vector3(cs * Rim, h, sn * Rim), Blue * 0.42f, default, 0.5f);
        }
        float t = (float)f.T;
        for (int i = 0; i < DustN; i++)
        {
            var d = _dust[i];
            d.Y = (d.Y + t * (0.015f + 0.03f * (i % 7) / 7)) % 2.4f;
            if (_cam.Project(d, out var p)) s.Splat(p.X, p.Y, (i % 9 == 0 ? Ice : Blue) * ((0.30f + 0.35f * (i % 5) / 5) * Depth(p.Z) * grow * (1 - d.Y / 2.6f) * _k));
        }
    }

    private void Arc(Surface s, in Vector3 c, float r, float y, float a0, float a1, int n, in Vector4 col, float hw)
    {
        if (a1 - a0 < 0.01f) return;
        n = Math.Max(2, (int)(n * (a1 - a0) / MathF.Tau) + 1);
        var last = c + new Vector3(MathF.Cos(a0) * r, y, MathF.Sin(a0) * r);
        for (int i = 1; i <= n; i++)
        {
            float a = a0 + (a1 - a0) * i / n;
            var p = c + new Vector3(MathF.Cos(a) * r, y, MathF.Sin(a) * r);
            Wire(s, last, p, col, col, hw);
            last = p;
        }
    }

    /// <summary>The shared core: a ball of filaments that turns brighter with every token that reaches it.</summary>
    private void Core(Surface s, float t, float grow)
    {
        float e = Smooth(0.5f, 1, grow), hot = MathF.Min(1, _heat);
        if (e <= 0) return;
        var c0 = new Vector3(0, CoreY, 0);
        for (int i = 0; i < _orb.Length; i++)
        {
            var (a, b, l) = _orb[i];
            float r = (0.09f + 0.17f * (i % 6) / 5) * e, w = t * (0.12f + 0.05f * (i % 5)) * (i % 2 == 0 ? 1 : -1);
            var c = Vector4.Lerp(i % 3 == 0 ? Amber : Vector4.Lerp(Blue, Cyan, l), Gold, hot * 0.5f) * (l * (0.13f + 0.20f * hot));
            var side = b * MathF.Cos(w) + Vector3.Cross(a, b) * MathF.Sin(w);
            Vector3 last = default;
            for (int j = 0; j <= 26; j++)
            {
                var (sn, cs) = MathF.SinCos(j * MathF.Tau / 26 + w);
                var p = c0 + (a * cs + side * sn) * r;
                if (j > 0) Wire(s, last, p, c, c, 0.4f);
                last = p;
            }
        }
        for (int i = 0; i < 120; i++) // loose nerve ends that feel around in the dark
        {
            ref var z = ref _fib[i];
            var (sn, cs) = MathF.SinCos(z.A + _spin * 0.3f);
            var to = new Vector3(cs, 0.42f * z.Z + 0.22f, sn) * (0.9f + 1.9f * z.R);
            Vector3 last = c0;
            var c = Vector4.Lerp(Blue, Cyan, 0.5f + 0.5f * z.X) * ((0.05f + 0.10f * z.L + 0.12f * hot) * e);
            for (int j = 1; j <= 10; j++)
            {
                float u = j / 10f, w = MathF.Sin(u * 7 + t * 0.7f + i) * 0.07f * u;
                var p = c0 + to * (u * e) + new Vector3(-sn * w, 0.28f * MathF.Sin(u * 2.6f) * z.X + w, cs * w);
                Wire(s, last, p, c * (1.05f - u), c * (0.95f - u), 0.4f);
                last = p;
            }
            if (i % 2 == 0 && _cam.Project(last, out var o)) s.Dot(o.X, o.Y, c * 3, 1.3f * _k);
        }
        if (_cam.Project(c0, out var q))
        {
            s.Dot(q.X, q.Y, Gold * (1.1f + 1.2f * hot), (2.8f + 2.4f * hot) * _k);
            s.Dot(q.X, q.Y, Vector4.Lerp(Cyan, Amber, 0.5f) * (0.03f + 0.04f * hot), 62 * _k * e);
            foreach (float w in _wave) if (w < 1) s.Ring(q.X, q.Y, (22 + 80 * w) * _k, Gold * (0.35f * (1 - w) * (1 - w)), 0.45f * _k, 0.4f);
        }
    }

    // ---------- machines ----------
    private void Machine(Surface s, Node n, in Frame f, float t, float yaw)
    {
        bool self = n == _self;
        _o = n.Pos; _sz = n.Size;
        (_sn, _cs) = MathF.SinCos(n.Rot + (self ? 0 : 0.22f * MathF.Sin(t * 0.17f + n.Salt) - n.A * 0.25f));
        _lum = n.Lit * (0.85f + 0.35f * n.Busy + 0.5f * n.Blip) * (n.Gone ? n.P : 1);
        float p = Smooth(0, 1, n.P);
        Stage(s, n, p, yaw);
        if (n.Kind == Kind.Sat) { Satellite(s, n, t, p); return; }
        if (n.Kind == Kind.Engine || !n.Online || (n.Gpus == 0 && n.Ram < 0 && n.Cpu < 0)) { Hologram(s, n, t, p); if (n.Kind == Kind.Engine || n.Gpus == 0) return; }

        int gpus = n.Gpus;
        float room = self ? 0.96f : 0.62f, high = self ? 0.80f : 0.50f, y0 = self ? 0.16f : 0.10f, step = gpus > 0 ? MathF.Min(self ? 0.46f : 0.30f, room / gpus) : 0, w = step * (gpus > 4 ? 0.66f : 0.78f), deep = self ? 0.32f : 0.24f;
        for (int g = 0; g < gpus; g++) Slab(s, n, g, (g - (gpus - 1) / 2f) * step, y0, w, high, deep, t, p, self ? 2600 / Math.Max(1, gpus) + 500 : Math.Clamp(5200 / _nodes.Count / gpus, 90, 700));

        float half = MathF.Max(self ? 0.36f : 0.22f, gpus * step / 2 + 0.05f);
        Chip(s, n, half + (self ? 0.12f : 0.08f), y0 * 0.62f, t, p);
        int cols = self ? 8 : 4;
        for (int i = 0; i < cols * 2 && n.Ram >= 0; i++) // memory: slim columns on both sides
        {
            float x = (i < cols ? -1 : 1) * (half + (self ? 0.09f : 0.05f)), z = (i % cols - (cols - 1) / 2f) * deep * 1.5f / cols, h = high * 0.72f * p, lit = h * n.Ram;
            var dim = (self ? Blue : n.Col) * (0.16f * _lum);
            Wire(s, L(x, y0 + lit, z), L(x, y0 + h, z), dim, dim, 0.4f);
            Wire(s, L(x, y0, z), L(x, y0 + lit, z), (self ? Cyan : n.Col) * (0.45f * _lum), (self ? Ice : Cyan) * (1.0f * _lum), (self ? 1.1f : 0.8f) * _sz);
            if (_cam.Project(L(x, y0 + lit, z), out var q)) s.Dot(q.X, q.Y, Ice * (0.9f * _lum * Depth(q.Z)), 1.5f * _k);
        }
    }

    /// <summary>Curved platform facing the core, and the rings that turn with the load.</summary>
    private void Stage(Surface s, Node n, float p, float yaw)
    {
        var c = n.Col * (0.5f * _lum);
        if (n == _self)
        {
            for (int i = 0; i < 3; i++) Arc(s, default, 0.70f + 0.05f * i * i, 0.01f + 0.02f * (2 - i), _spin * (i - 1), _spin * (i - 1) + MathF.Tau * p, 84, c * (i == 1 ? 0.9f : 0.45f), 0.5f);
            for (int i = 0; i < 72 * p; i++) { var (sn, cs) = MathF.SinCos(i * MathF.Tau / 72); Wire(s, new Vector3(cs * 0.76f, 0.02f, sn * 0.76f), new Vector3(cs, 0.02f, sn) * new Vector3(i % 6 == 0 ? 0.86f : 0.80f, 1, i % 6 == 0 ? 0.86f : 0.80f), c, c, 0.45f); }
        }
        else if (n.R > 0.05f)
        {
            float mid = MathF.Atan2(n.Pos.Z, n.Pos.X), r = n.Pos.Length(), half = 0.50f * _sz / MathF.Max(0.5f, r) * p, d = 0.34f * _sz;
            for (int i = 0; i < 6; i++) Arc(s, default, r - d + d * 2 * i / 5, i is 0 or 5 ? 0 : 0.035f, mid - half, mid + half, 90, c * (i is 0 or 5 ? 1.1f : 0.35f), 0.5f);
            for (int i = 0; i <= 14; i++)
            {
                float a = mid - half + half * 2 * i / 14;
                var v = new Vector3(MathF.Cos(a), 0, MathF.Sin(a));
                Wire(s, v * (r - d), v * (r + d), c * (i is 0 or 14 ? 1.1f : 0.16f), c * (i is 0 or 14 ? 1.1f : 0.16f), 0.45f);
            }
        }
        float ring = (n == _self ? 0.90f : 0.40f) * _sz;
        var hot = Vector4.Lerp(n.Col, n == _self ? Gold : Ice, 0.4f) * ((0.5f + 0.7f * MathF.Max(0, n.Load)) * _lum);
        for (int i = 0; i < 3 && p > 0.5f; i++)
        {
            Arc(s, n.Pos, ring, 0.05f, n.Spin + i * MathF.Tau / 3, n.Spin + i * MathF.Tau / 3 + 1.25f, 54, hot, 0.75f);
            Arc(s, n.Pos, ring * 1.09f, 0.05f, -n.Spin * 0.7f + i * MathF.Tau / 3, -n.Spin * 0.7f + i * MathF.Tau / 3 + 0.45f, 54, hot * 0.7f, 0.5f);
        }
        if (n.Kind == Kind.Sat || p < 0.9f || _k * _sz < 0.75f) return;
        // the name, engraved on the floor in front of it and always readable from the camera
        var (sy, cy) = MathF.SinCos(yaw);
        Vector3 right = new(cy, 0, sy), near = new(-sy, 0, cy);
        string text = n.Title;
        float unit = MathF.Min(0.0105f * _sz, 0.95f * _sz / (Surface.GlyphW * Math.Max(1, text.Length))) * (n == _self ? 1.5f : 1);
        var at = n.Pos + near * ((n == _self ? 1.0f : 0.42f) * _sz) - right * (unit * Surface.GlyphW * text.Length / 2);
        if (_cam.Project(at, out var o) && _cam.Project(at + right, out var x) && _cam.Project(at + near * 0.2f, out var y))
            s.Text(text, new Vector2(o.X, o.Y), new Vector2(x.X - o.X, x.Y - o.Y) * unit, new Vector2(y.X - o.X, y.Y - o.Y) * (unit * 5), n.Col * (0.75f * _lum));
    }

    /// <summary>One GPU: a glass block filled with light up to its real VRAM level, with fans that turn with its load.</summary>
    private void Slab(Surface s, Node n, int g, float x, float y0, float w, float h, float d, float t, float p, int points)
    {
        bool self = n == _self;
        float fill = n.Fill[g], w2 = w / 2, d2 = d / 2, use = MathF.Max(0, n.Use[g]);
        Vector4 low = self ? Amber : n.Col, high = self ? Gold : Vector4.Lerp(n.Col, Ice, 0.22f), empty = self ? Deep : Vector4.Lerp(Deep, n.Col, 0.35f);
        float dim = _lum * (self ? 1.15f / (1 + 0.30f * (n.Gpus - 1)) : n.Gpus > 4 ? 0.75f : 1); // many cards stand in front of each other
        int levels = self ? 30 : _nodes.Count > 9 ? 12 : 18;
        for (int i = 0; i <= levels * p; i++)
        {
            float u = i / (float)levels, y = y0 + h * u;
            bool lit = u <= fill, edge = i == 0 || i == levels;
            var c = (lit ? Vector4.Lerp(low, high, u / MathF.Max(0.05f, fill)) * (0.24f + 0.16f * use) : empty * 0.30f) * (dim * (edge ? 2.6f : 1));
            Frame4(s, x, y, w2, d2, c, edge ? 0.6f : 0.42f);
        }
        for (int i = 0; i < 4; i++)
        {
            float cx = x + (i % 2 == 0 ? -w2 : w2), cz = i < 2 ? -d2 : d2;
            Wire(s, L(cx, y0, cz), L(cx, y0 + h * p, cz), low * (0.8f * dim), high * (0.5f * dim), 0.55f);
        }
        if (fill >= 0) // the surface of the liquid
        {
            float y = y0 + h * fill * p;
            Frame4(s, x, y, w2, d2, high * (1.5f * dim), 0.8f);
            for (int i = 1; i < 8; i++) { float z = -d2 + d * i / 8; Wire(s, L(x - w2, y, z), L(x + w2, y, z), high * (0.4f * dim), high * (0.4f * dim), 0.5f); }
        }
        // fans on both faces
        int fans = Math.Clamp((int)(h / (w * 1.12f)), 1, 4);
        float r = MathF.Min(w, h / fans) * 0.41f;
        for (int k = 0; k < fans * 2 && p > 0.7f && r * _cam.F * _sz > 4; k++)
        {
            float cy = y0 + h * (k % fans + 0.5f) / fans, z = (k < fans ? 1 : -1) * (d2 + 0.004f), spin = n.Fan[g] * (k % 2 == 0 ? 1 : -1);
            var c = high * ((0.35f + 0.5f * use) * dim);
            Vector3 last = L(x + r, cy, z);
            for (int i = 1; i <= 20; i++) { var (sn, cs) = MathF.SinCos(i * MathF.Tau / 20); var q = L(x + cs * r, cy + sn * r, z); Wire(s, last, q, c, c, 0.5f); last = q; }
            for (int i = 0; i < 9 && n.Use[g] >= 0; i++)
            {
                float a = spin + i * MathF.Tau / 9;
                Wire(s, L(x + MathF.Cos(a) * r * 0.22f, cy + MathF.Sin(a) * r * 0.22f, z), L(x + MathF.Cos(a + 0.5f) * r * 0.92f, cy + MathF.Sin(a + 0.5f) * r * 0.92f, z), c * 1.2f, c * 0.5f, 0.5f);
            }
        }
        int at = (n.Salt * 31 + g * 977) % PoolN;
        float open = 1 - p;
        for (int i = 0; i < points; i++)
        {
            var q = _pool[(at + i) % PoolN];
            if (q.Y > p * 1.02f) continue;
            float fly = open * open * (0.4f + 1.6f * (i * 0x9E37 & 255) / 255f), y = q.Y;
            bool lit = y <= fill + 0.012f * MathF.Sin(t * 2.2f + q.X * 9 + g);
            var v = L(x + q.X * w * (1 + fly * 5), y0 + h * (y + fly * 1.4f), q.Z * d * (1 + fly * 5));
            if (!_cam.Project(v, out var o)) continue;
            float tw = 0.75f + 0.25f * MathF.Sin(t * 3 + i);
            s.Splat(o.X, o.Y, (lit ? Vector4.Lerp(low, high, y) * 1.15f : empty * 0.85f) * (q.W * tw * dim * Depth(o.Z) * _k));
        }
    }

    private void Frame4(Surface s, float x, float y, float w2, float d2, in Vector4 c, float hw)
    {
        Vector3 a = L(x - w2, y, -d2), b = L(x + w2, y, -d2), e = L(x + w2, y, d2), g = L(x - w2, y, d2);
        Wire(s, a, b, c, c, hw); Wire(s, b, e, c, c, hw); Wire(s, e, g, c, c, hw); Wire(s, g, a, c, c, hw);
    }

    /// <summary>The processor under the slabs: the share of lit cells is its load.</summary>
    private void Chip(Surface s, Node n, float half, float y, float t, float p)
    {
        bool self = n == _self;
        int cells = self ? 12 : 6;
        float step = half * 2 / cells;
        var c = (self ? Cyan : n.Col) * _lum;
        Frame4(s, 0, y, half * p, half * p, c * 0.7f, 0.6f);
        Frame4(s, 0, y * 0.3f, half * p, half * p, c * 0.35f, 0.5f);
        for (int i = 1; i < cells; i++)
        {
            float a = -half + step * i;
            Wire(s, L(a * p, y, -half * p), L(a * p, y, half * p), c * 0.16f, c * 0.16f, 0.4f);
            Wire(s, L(-half * p, y, a * p), L(half * p, y, a * p), c * 0.16f, c * 0.16f, 0.4f);
        }
        for (int i = 0; i < 16 && n.Gpus == 0; i++) // no GPU: the processor itself stands in the middle, lit up to its load
        {
            float h = half * (0.62f - 0.022f * i);
            Frame4(s, 0, y + 0.05f + (self ? 0.045f : 0.026f) * i * p, h, h, i < n.Cpu * 16 ? Vector4.Lerp(c, Ice * _lum, 0.4f) * 0.8f : c * 0.25f, 0.6f);
        }
        int tick = (int)(t * 1.6f);
        for (int i = 0; i < cells * cells && n.Cpu >= 0; i++)
        {
            uint h = (uint)(i * 7919 + tick * 104729 + n.Salt) * 2654435761u;
            if ((h >> 8 & 1023) / 1023f >= n.Cpu || !_cam.Project(L((-half + step * (i % cells + 0.5f)) * p, y, (-half + step * (i / cells + 0.5f)) * p), out var q)) continue;
            s.Dot(q.X, q.Y, Vector4.Lerp(c, Ice * _lum, 0.4f) * (1.1f * Depth(q.Z)), 2.4f * _k * _sz);
        }
    }

    /// <summary>A PC that shares no figures, or one that is off: only an outline, with a scan line while it answers.</summary>
    private void Hologram(Surface s, Node n, float t, float p)
    {
        const float W2 = 0.19f, D2 = 0.15f, H = 0.56f;
        var c = n.Col * (0.75f * _lum);
        for (int i = 0; i <= 3; i++) if (i / 3f <= p) Frame4(s, 0, 0.06f + H * i / 3, W2, D2, c * (i is 0 or 3 ? 1.2f : 0.35f), 0.55f);
        for (int i = 0; i < 4; i++)
        {
            float x = i % 2 == 0 ? -W2 : W2, z = i < 2 ? -D2 : D2;
            for (int j = 0; j < 9 * p; j++) Wire(s, L(x, 0.06f + H * j / 9, z), L(x, 0.06f + H * (j + 0.6f) / 9, z), c, c, 0.55f); // dashed: this is only a guess of a shape
        }
        for (int i = 0; i < 2; i++) { float z = i == 0 ? D2 : -D2; Wire(s, L(-W2, 0.06f, z), L(W2, 0.06f + H * p, z), c * 0.22f, c * 0.22f, 0.4f); Wire(s, L(W2, 0.06f, z), L(-W2, 0.06f + H * p, z), c * 0.22f, c * 0.22f, 0.4f); }
        if (!n.Online) return;
        float y = 0.06f + H * p * (0.5f + 0.5f * MathF.Sin(t * 0.9f + n.Salt));
        Frame4(s, 0, y, W2 * 1.12f, D2 * 1.12f, Vector4.Lerp(n.Col, Ice, 0.5f) * _lum, 0.7f);
        for (int i = 0; i < 260 * p; i++)
        {
            var q = _pool[(n.Salt + i * 7) % PoolN];
            if (_cam.Project(L(q.X * 2 * W2, 0.06f + H * q.Y, q.Z * 2 * D2), out var o)) s.Splat(o.X, o.Y, n.Col * (q.W * 0.9f * _lum * Depth(o.Z) * _k));
        }
    }

    /// <summary>An engine of this PC: a small armillary sphere above its platform. The one that holds the model is amber.</summary>
    private void Satellite(Surface s, Node n, float t, float p)
    {
        var c0 = n.Pos + new Vector3(0, 0.44f + 0.025f * MathF.Sin(t * 0.8f + n.Salt), 0);
        bool on = n.Load >= 0;
        for (int i = 0; i < 26 * p; i++)
        {
            var (a, b, l) = _orb[(i + n.Salt) % _orb.Length];
            float w = t * (0.15f + 0.07f * (i % 4)) * (i % 2 == 0 ? 1 : -1) * (on ? 1 + 1.5f * _writing : 1), r = 0.155f + 0.03f * (i % 3);
            var c = n.Col * (l * (on ? 0.62f + 0.3f * _writing : 0.5f) * _lum);
            var side = b * MathF.Cos(w) + Vector3.Cross(a, b) * MathF.Sin(w);
            Vector3 last = default;
            for (int j = 0; j <= 22; j++)
            {
                var (sn, cs) = MathF.SinCos(j * MathF.Tau / 22 + w);
                var q = c0 + (a * cs + side * sn) * r;
                if (j > 0) Wire(s, last, q, c, c, 0.42f);
                last = q;
            }
        }
        for (int i = 0; i < 26 * p; i++) { var (sn, cs) = MathF.SinCos(i * MathF.Tau / 26); Wire(s, n.Pos + new Vector3(cs * 0.30f, 0.03f, sn * 0.30f), c0 + new Vector3(cs * 0.10f, -0.17f, sn * 0.10f), n.Col * (0.3f * _lum), n.Col * (0.08f * _lum), 0.4f); }
        if (_cam.Project(c0, out var o)) { s.Dot(o.X, o.Y, Vector4.Lerp(n.Col, Ice, 0.3f) * (1.3f * _lum * p), 3.4f * _k); s.Dot(o.X, o.Y, n.Col * (0.06f * _lum * p), 34 * _k); }
    }

    // ---------- labels ----------
    private void Labels(Surface s, in Frame f)
    {
        _placed.Clear(); _bodies.Clear();
        _placed.Add(new Vector4(0, 0, 192, 112)); // the readout of the dashboard
        float k = _k;
        int shown = _nodes.Count - 1;
        bool roomy = s.W >= 900 && s.H >= 460 && shown <= 6;
        var d = f.Data;
        string state = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", _ => d.Model.Length > 0 ? "IN MEMORY" : "NO MODEL IN MEMORY" };
        _self.Sub = roomy ? string.Join('\n', new[] { _self.Host, Short(d.Model, 26), state }.Where(x => x.Length > 0)) : state;
        foreach (var n in _nodes)
        {
            float top = n == _self ? CoreY + 0.1f : n.Kind == Kind.Sat ? 0.6f : 0.62f * n.Size;
            if (n.Gone || !_cam.Project(n.Pos, out var lo) || !_cam.Project(n.Pos + new Vector3(0, top, 0), out var hi)) continue;
            float w = (n == _self ? 0.40f : 0.24f * n.Size) * _cam.F * lo.Z;
            _bodies.Add(new Vector4(lo.X - w, hi.Y, w * 2, lo.Y - hi.Y));
        }
        if (_cam.Project(new Vector3(0, 0.80f, 0), out var c)) Put(s, _self, new Vector2(c.X, c.Y), LabelKind.Card, 0.46f * _cam.F);
        if (_peers == 0 && roomy && _self.P >= 1) Parts(s, f, k);
        if (_more > 0) _placed.Add(new Vector4(0, s.H - 40, 110, 22));
        foreach (var n in _nodes) // the ones that write get their place first
            if (n != _self && n.Tps > 0) Peer(s, n, roomy, shown);
        foreach (var n in _nodes) if (n != _self && !(n.Tps > 0)) Peer(s, n, roomy, shown);
        if (_more > 0) s.Label(8, s.H - 36, "+ " + _more + " MORE PCs", Ice, LabelKind.Dim);
    }

    private void Peer(Surface s, Node n, bool roomy, int shown)
    {
        if (n.P < 0.95f || n.Gone || !_cam.Project(n.Pos + new Vector3(0, (n.Kind == Kind.Sat ? 0.62f : 0.60f) * n.Size, 0), out var p)) { n.Tag = default; return; }
        string full = n.Sub;
        if (!roomy) n.Sub = n.Brief;
        Put(s, n, new Vector2(p.X, p.Y), shown > 9 && n.Tps <= 0 ? LabelKind.Tag : LabelKind.Card, (0.30f * n.Size) * _cam.F * p.Z);
        n.Sub = full;
    }

    /// <summary>Puts a card in the first free place around its machine, the current one first so that it does not jump, and joins them with a line.</summary>
    private void Put(Surface s, Node n, Vector2 at, LabelKind kind, float gap)
    {
        string text = kind == LabelKind.Tag || _nodes.Count > 8 || s.W < 900 ? Short(n.Title, 14) : n.Title, sub = kind == LabelKind.Tag ? "" : n.Sub;
        int lines = 0, widest = 0, run = 0;
        foreach (char ch in sub) if (ch == '\n') { lines++; run = 0; } else widest = Math.Max(widest, ++run);
        if (sub.Length > 0) lines++;
        float w = MathF.Max(text.Length * 6.3f, widest * 5.7f) + 14, h = kind == LabelKind.Tag ? 15 : 21 + 12.5f * lines, side = at.X >= s.W * 0.5f ? 1 : -1;
        if (n == _self) side = 1;
        int spot = -1;
        Vector2 to = default;
        for (int i = -1; i < 24 && spot < 0; i++) // the second round accepts to cover a machine, never another card
        {
            int c = i < 0 ? n.Spot : i % 12;
            float x = (c % 3) switch { 0 => side > 0 ? at.X + gap : at.X - gap - w, 1 => at.X - w / 2, _ => side > 0 ? at.X - gap - w : at.X + gap };
            float y = at.Y + (c / 3) switch { 0 => c == 1 ? -h - 16 : -h * 0.8f - 8, 1 => 6, 2 => -h * 1.7f - 12, _ => h + 14 };
            x = Math.Clamp(x, 4, MathF.Max(4, s.W - w - 4));
            if (y >= 4 && y + h <= s.H - 18 && Free(_placed, x, y, w, h, 5) && (i >= 12 || Free(_bodies, x, y, w, h, 0))) { spot = c; to = new Vector2(x, y); }
        }
        if (spot < 0) { n.Tag = default; return; } // no room: better no card than one on top of another
        n.Spot = spot;
        _placed.Add(new Vector4(to, w, h));
        n.Tag = n.Tag == default ? to : Vector2.Lerp(n.Tag, to, _ease);
        var edge = new Vector2(Math.Clamp(at.X, n.Tag.X, n.Tag.X + w), Math.Clamp(at.Y, n.Tag.Y, n.Tag.Y + h));
        s.Line(at.X, at.Y, edge.X, edge.Y, n.Col * (0.9f * n.Lit), 0.5f);
        s.Dot(at.X, at.Y, n.Col * (1.6f * n.Lit), 2.2f * _k);
        s.Label(n.Tag.X, n.Tag.Y, text, n.Col, kind, sub);
    }

    private static bool Free(List<Vector4> taken, float x, float y, float w, float h, float gap)
    {
        foreach (var q in taken) if (x < q.X + q.Z + gap && x + w + gap > q.X && y < q.Y + q.W + gap && y + h + gap > q.Y) return false;
        return true;
    }

    /// <summary>Alone there is room to name the parts of this PC.</summary>
    private void Parts(Surface s, in Frame f, float k)
    {
        Part("RAM", f.RamTotalGb > 0 ? Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 0) + " GB" : "", Cyan, 0.42f, f);
        Part("CPU", Fmt.Num(f.Cpu * 100, 0) + "%", Ice, 0.10f, f);
        Part("GPU", f.HasGpu ? Fmt.Num(f.Gpu * 100, 0) + "%" : "", Amber, 0.74f, f);
        void Part(string name, string value, Vector4 c, float y, in Frame f)
        {
            if (value.Length == 0 || !_cam.Project(new Vector3(0, y, 0), out var p)) return;
            string text = name + " " + value;
            float w = text.Length * 6.1f + 10, x = p.X - 0.72f * _cam.F - w, h = 16;
            s.Line(x + w, p.Y, p.X - 0.34f * _cam.F, p.Y, c * 0.7f, c * 0.1f, 0.5f);
            s.Label(x, p.Y - h / 2, text, c, LabelKind.Tag);
            _placed.Add(new Vector4(x, p.Y - h / 2, w, h));
        }
    }
}
