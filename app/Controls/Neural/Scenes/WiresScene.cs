using System.Numerics;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A node editor seen from above: boxes with live values, bundles of thick wires that glow with the load, and hundreds of running dashes.</summary>
public sealed class WiresScene : Scene
{
    public override string Legend => "1 GOLD DASH = 1 TOKEN  //  WIRES GLOW WITH THE LOAD  //  TOP BAND = BUSIEST BUS OR CHIP";

    private const int Model = 0, Servers = 1, Library = 2, Vram = 3, Ram = 4, Gpu = 5, Cpu = 6, Pcie = 7, Live = 8, Last = 9, Procs = 10, Runs = 11, Cards = 12, NodeN = 13;
    private const int MaxRows = 6, Strands = 6, WireN = 180, DashN = 460, BandWires = 50, BandDashes = 170, MaxTok = 200;
    private const float RowH = 17, HeadH = 20;

    private static readonly Vector4 White = Surface.Rgb(0xE8FFFB), Teal = Surface.Rgb(0x3FBFB4), Grey = Surface.Rgb(0x7FA3A3), Cyan = Surface.Rgb(0x2FE0F0), Lime = Surface.Rgb(0xA8F03C),
        Coral = Surface.Rgb(0xFF5A5F), Violet = Surface.Rgb(0x8A6BFF), Lilac = Surface.Rgb(0xC9C2FF), Amber = Surface.Rgb(0xFF9A2E), Gold = Surface.Rgb(0xFFD45A), Blue = Surface.Rgb(0x3D8BFF),
        Panel = Surface.Rgb(0x0F1C1F);
    private static readonly Vector4[] Pin = { Surface.Rgb(0xFFD84F), Surface.Rgb(0xFF5A78), Surface.Rgb(0x4FE8E0) };

    private struct Row { public string Key, Val; public float Level, Shown; public int Check; } // Level < 0: no bar. Check: 0 none, 1 empty, 2 ticked
    private sealed class Node
    {
        public string Title = "";
        public Vector2 P;                   // top centre
        public float W, Load, Hot;
        public Vector4 C;
        public readonly Row[] R = new Row[MaxRows];
        public int N;
        public float H => HeadH + 6 + N * RowH + 5;
    }
    private struct Edge { public int A, B; public Vector4 C; public float Load; public bool On; }
    private struct Wire { public Vector2 A, B, C, D; public float Lum; }
    private struct Dash { public int Wire; public float U, Spd, Len, Hot, Rank; }
    private struct Tok { public int Edge, Strand; public float U, Spd; }

    private readonly Node[] _n = new Node[NodeN];
    private readonly Edge[] _e;
    private readonly float[] _jit = new float[64];
    private readonly Wire[] _w = new Wire[WireN];
    private readonly Dash[] _d = new Dash[DashN];
    private readonly (float Y, float Amp, float Freq, float Phase, float Lum)[] _band = new (float, float, float, float, float)[BandWires];
    private readonly Dash[] _bd = new Dash[BandDashes];
    private readonly Tok[] _tok = new Tok[MaxTok];
    private int _toks;
    private float _refresh = 9, _bus, _work, _flowT, _unit;
    private Vector2 _cam, _mid;

    public WiresScene()
    {
        void Add(int i, float x, float y, float w, Vector4 c) => _n[i] = new Node { P = new(x, y), W = w, C = c };
        Add(Model, -10, -80, 316, Violet); Add(Servers, 446, -62, 224, Blue); Add(Library, -474, -76, 262, Blue);
        Add(Vram, 24, 146, 224, Cyan * 0.6f); Add(Ram, -314, 128, 216, Coral); Add(Gpu, 362, 112, 226, Lime * 0.45f); Add(Cpu, -622, 150, 230, Coral);
        Add(Pcie, -156, 338, 206, Amber * 0.7f); Add(Live, 172, 330, 214, Amber * 0.7f); Add(Last, 486, 322, 214, Amber * 0.7f); Add(Procs, -462, 342, 236, Teal);
        Add(Runs, 60, 505, 300, Blue); Add(Cards, 696, 134, 250, Lime * 0.45f);

        Edge E(int a, int b, Vector4 c) => new() { A = a, B = b, C = c };
        _e = new[] { E(Servers, Model, Lilac), E(Library, Model, Lilac), E(Model, Vram, Cyan), E(Model, Ram, Coral), E(Model, Gpu, Lime), E(Ram, Cpu, Coral), E(Ram, Pcie, Coral), E(Vram, Pcie, Cyan),
            E(Vram, Gpu, Cyan), E(Gpu, Live, Lime), E(Cpu, Live, Coral), E(Gpu, Last, Lime), E(Vram, Procs, Cyan), E(Live, Runs, Lime), E(Last, Runs, Amber), E(Gpu, Cards, Lime) };
        for (int i = 0; i < _jit.Length; i++) _jit[i] = R11();
        for (int i = 0; i < WireN; i++)
        {
            float a = R01() * MathF.PI, len = 320 + 620 * R01();
            Vector2 mid = new(R11() * 900, 130 + R11() * 480), dir = new(MathF.Cos(a), MathF.Sin(a)), n = new(-dir.Y, dir.X);
            float b1 = R11() * 0.16f * len, b2 = R11() * 0.16f * len;
            _w[i] = new Wire { A = mid - dir * len, B = mid - dir * len * 0.35f + n * b1, C = mid + dir * len * 0.35f + n * b2, D = mid + dir * len, Lum = 0.35f + 0.65f * R01() };
        }
        for (int i = 0; i < DashN; i++) _d[i] = new Dash { Wire = Rng.Next(WireN), U = R01(), Spd = (0.5f + R01()) * (R01() < 0.5f ? -1 : 1), Len = 0.6f + 0.9f * R01(), Rank = i / (float)DashN };
        for (int i = 0; i < BandWires; i++) _band[i] = (R01(), 0.05f + 0.16f * R01(), 0.8f + 1.6f * R01(), R01() * 9, 0.3f + 0.7f * R01());
        for (int i = 0; i < BandDashes; i++) _bd[i] = new Dash { Wire = Rng.Next(BandWires), U = R01(), Spd = (0.4f + 1.2f * R01()) * (R01() < 0.5f ? -1 : 1), Len = 0.5f + R01(), Rank = i / (float)BandDashes, Hot = R01() };
    }

    // ---------- content ----------
    private void Put(int node, string key, string val, float level = -1, int check = 0)
    {
        var n = _n[node];
        if (n.N >= MaxRows) return;
        ref var r = ref n.R[n.N++];
        r.Key = key; r.Val = val; r.Check = check;
        r.Level = float.IsFinite(level) ? MathF.Min(level, 1) : -1;
    }
    private static float Part(double a, double b) => b > 0 && double.IsFinite(a) ? (float)Math.Clamp(a / b, 0, 1) : -1;
    private static string Gb(double v) => Fmt.Num(v, 1) + " GB";
    private static string Pct(double v) => Fmt.Num(v * 100, 0) + "%";
    /// <summary>Like Short, with an ellipsis that exists in the glyph set of the surface.</summary>
    private static string Cut(string name, int max) => Short(name, 99) is var n && n.Length > max ? n[..(max - 2)] + ".." : n;
    private static bool OnCpu(in Frame f) => f.Data.SplitKnown ? f.Data.ModelVramGb < 0.05 && f.Data.ModelRamGb > 0 : f.VramTotalGb < 1;

    private void Fill(in Frame f)
    {
        var d = f.Data;
        foreach (var n in _n) n.N = 0;
        double room = Math.Max(f.VramTotalGb, f.RamTotalGb);

        _n[Model].Title = d.Model.Length > 0 ? Cut(d.Model, 34) : "no model in memory";
        if (d.Model.Length > 0)
        {
            if (d.Params.Length > 0) Put(Model, "parameters", d.Params);
            if (d.Quant.Length > 0) Put(Model, "quantization", d.Quant);
            if (d.SplitKnown) { Put(Model, "in VRAM", Gb(d.ModelVramGb), Part(d.ModelVramGb, d.ModelVramGb + d.ModelRamGb)); Put(Model, "in RAM", Gb(d.ModelRamGb), Part(d.ModelRamGb, d.ModelVramGb + d.ModelRamGb)); }
        }
        Put(Model, "reading prompt", "", -1, f.Phase == GenPhase.Prefill ? 2 : 1);
        Put(Model, "writing", "", -1, f.Phase == GenPhase.Write ? 2 : 1);

        _n[Servers].Title = "servers";
        foreach (var s in d.Servers.Take(MaxRows)) { int c = d.Models.Count(m => m.Provider == s); Put(Servers, Cut(s, 18), c > 0 ? Fmt.Num(c, 0) + (c == 1 ? " model" : " models") : "", Part(c, d.Models.Count), s == d.Provider ? 2 : 1); }
        _n[Library].Title = "models on disk";
        foreach (var m in d.Models.OrderByDescending(m => m.Name == d.Model).Take(MaxRows)) Put(Library, Cut(m.Name, 21), m.SizeGb > 0 ? Gb(m.SizeGb) : "", Part(m.SizeGb, room), m.Name == d.Model ? 2 : 1);
        _n[Vram].Title = "VRAM";
        if (f.VramTotalGb > 0) { Put(Vram, "used", Gb(f.VramGb), f.Vram); Put(Vram, "free", Gb(Math.Max(0, f.VramTotalGb - f.VramGb)), 1 - f.Vram); Put(Vram, "total", Gb(f.VramTotalGb)); if (f.HasPower) Put(Vram, "memory bus", Pct(f.MemCtrl), f.MemCtrl); }
        _n[Ram].Title = "RAM";
        if (f.RamTotalGb > 0) { Put(Ram, "used", Gb(f.RamGb), f.Ram); Put(Ram, "free", Gb(Math.Max(0, f.RamTotalGb - f.RamGb)), 1 - f.Ram); Put(Ram, "total", Gb(f.RamTotalGb)); if (d.SplitKnown && d.ModelRamGb > 0) Put(Ram, "model", Gb(d.ModelRamGb), Part(d.ModelRamGb, f.RamTotalGb)); }
        _n[Gpu].Title = d.Gpu.Length > 0 ? Cut(d.Gpu.Replace("NVIDIA ", "").Replace("(R)", "").Replace("(TM)", ""), 25) : "GPU";
        if (f.HasGpu) Put(Gpu, "load", Pct(f.Gpu), f.Gpu);
        if (f.HasPower) Put(Gpu, "power", Fmt.Num(f.PowerW, 0) + " W", f.Power);
        if (f.HasTemp) Put(Gpu, "temperature", Fmt.Num(f.TempC, 0) + " C", Part(f.TempC, 100));
        _n[Cpu].Title = "CPU";
        Put(Cpu, "load", Pct(f.Cpu), f.Cpu);
        if (d.Cpu.Length > 0) Put(Cpu, "chip", Cut(d.Cpu, 21));
        _n[Pcie].Title = "PCIe";
        if (f.HasPcie) { Put(Pcie, "to GPU", Fmt.Num(f.RxMBs, 0) + " MB/s", Scale(f.RxMBs)); Put(Pcie, "from GPU", Fmt.Num(f.TxMBs, 0) + " MB/s", Scale(f.TxMBs)); }
        float best = Math.Max(1, d.TpsHistory.Length > 0 ? d.TpsHistory.Max() : 1);
        bool busy = f.Phase != GenPhase.Idle;
        _n[Live].Title = "tokens";
        Put(Live, "speed", Fmt.Num(f.Tps, 1) + " tok/s", Part(f.Tps, Math.Max(best, f.Tps)));
        if (busy) { Put(Live, "written", Fmt.Num(f.TotalTokens, 0)); if (f.PromptTokens > 0) Put(Live, "prompt", Fmt.Num(f.PromptTokens, 0)); }
        if (best > 1) Put(Live, "best in 60 s", Fmt.Num(best, 1));
        _n[Last].Title = "last run";
        if (d.Recent.Count > 0)
        {
            var r = d.Recent[0];
            Put(Last, "speed", Fmt.Num(r.TokPerS, 1) + " tok/s", Part(r.TokPerS, Math.Max(r.PeakTokPerS, r.TokPerS)));
            Put(Last, "written", Fmt.Num(r.CompletionTokens, 0)); Put(Last, "prompt", Fmt.Num(r.PromptTokens, 0));
            if (r.TtftMs > 0) Put(Last, "first token", Fmt.Num(r.TtftMs, 0) + " ms");
        }
        _n[Procs].Title = "programs using the GPU";
        foreach (var p in d.Procs.Take(MaxRows)) Put(Procs, Cut(p.Name, 19), Fmt.Num(p.VramGb, 2) + " GB", Part(p.VramGb, f.VramTotalGb));
        _n[Runs].Title = "recent runs";
        double top = d.Recent.Count > 0 ? d.Recent.Take(MaxRows).Max(r => r.TokPerS) : 1;
        foreach (var r in d.Recent.Take(MaxRows)) Put(Runs, Cut(r.Model, 22), Fmt.Num(r.TokPerS, 1) + " tok/s", Part(r.TokPerS, top));
        _n[Cards].Title = "all GPUs";
        if (d.Gpus.Count > 1)
            foreach (var g in d.Gpus.Take(MaxRows))
            {
                double load = g.Monitored && f.HasGpu ? f.Gpu : g.Utilization / 100; // the monitored card is the live one: same number as in its own box
                Put(Cards, Cut(g.Name.Replace("NVIDIA ", "").Replace("(R)", "").Replace("(TM)", ""), 22), double.IsFinite(load) ? Pct(load) : "", Part(load, 1));
            }
    }

    private static float Scale(double mbs) => (float)Math.Clamp(Math.Log2(1 + mbs / 16) / 9, 0, 1); // same curve as Frame.Pcie

    private void Simulate(in Frame f)
    {
        float dt = f.Dt, ease = 1 - MathF.Exp(-dt * 5);
        if ((_refresh += dt) > 0.2f) { _refresh = 0; Fill(f); }
        bool cpu = OnCpu(f), write = f.Phase == GenPhase.Write, read = f.Phase == GenPhase.Prefill;
        float busy = f.Phase == GenPhase.Idle ? 0 : 1;
        _work += ((cpu ? f.Cpu : f.Gpu) - _work) * ease;
        _bus += (MathF.Max(f.MemCtrl, f.HasPcie ? f.Pcie : cpu ? f.Cpu : f.Gpu) - _bus) * ease;
        _flowT += dt * (0.10f + 0.55f * _work);

        Span<float> load = stackalloc float[NodeN] { 0.25f + 0.6f * busy, 0.1f + 0.8f * busy, 0.1f, f.Vram, f.Ram, f.Gpu, f.Cpu, f.Pcie, write ? 1 : 0, 0.1f, f.Vram * 0.4f, 0.1f, f.Gpu };
        for (int i = 0; i < NodeN; i++)
        {
            var n = _n[i];
            n.Load += (load[i] - n.Load) * ease; n.Hot *= MathF.Exp(-dt * 5);
            for (int r = 0; r < n.N; r++) n.R[r].Shown += (MathF.Max(0, n.R[r].Level) - n.R[r].Shown) * ease;
        }
        // each bundle carries the load of the part it feeds or drains
        bool noRam = !cpu && f.Data.SplitKnown && f.Data.ModelRamGb < 0.05;
        for (int i = 0; i < _e.Length; i++)
        {
            ref var e = ref _e[i];
            e.On = _n[e.A].N > 0 && _n[e.B].N > 0 && !(noRam && e is { A: Cpu, B: Live } or { A: Model, B: Ram }) && !(cpu && e is { A: Gpu, B: Live } or { A: Model, B: Vram or Gpu });
            float to = e.A switch { Servers => 0.15f + 0.85f * busy, Library => 0.12f, Model => e.B == Gpu ? _n[Gpu].Load : _n[e.B].Load * (0.35f + 0.65f * busy), Ram => e.B == Pcie ? f.Pcie : f.Cpu,
                Vram => e.B == Pcie ? f.Pcie : e.B == Gpu ? MathF.Max(f.MemCtrl, f.Gpu * 0.6f) : 0.15f, Gpu => e.B == Live ? _n[Live].Load : f.Gpu * 0.6f, Cpu => _n[Live].Load * 0.7f, _ => 0.12f };
            e.Load += (to - e.Load) * ease;
        }

        for (int i = 0; i < _toks;)
        {
            ref var q = ref _tok[i];
            if ((q.U += q.Spd * dt) < 1) { i++; continue; }
            var n = _n[_e[q.Edge].B];
            n.Hot = MathF.Min(1, n.Hot + 0.35f);
            _tok[i] = _tok[--_toks];
        }
        int src = Array.FindIndex(_e, e => e is { B: Live } && e.On);
        if (f.Age > 0.6f && src >= 0)
            for (int i = 0; i < f.Tokens; i++)
            {
                if (_toks < MaxTok) _tok[_toks++] = new Tok { Edge = src, Strand = Rng.Next(Strands), Spd = 0.85f + 0.3f * R01() };
                _d[Rng.Next(DashN)].Hot = 1; // and one of the loose dashes flares up
            }
        float speed = 0.06f + 0.34f * _work + (read ? 0.25f : 0);
        for (int i = 0; i < DashN; i++)
        {
            ref var q = ref _d[i];
            q.Hot *= MathF.Exp(-dt * 1.4f);
            q.U += q.Spd * speed * dt;
            if (q.U is > 1 or < 0) { q.U = q.Spd > 0 ? 0 : 1; q.Wire = Rng.Next(WireN); }
        }
        for (int i = 0; i < BandDashes; i++) { ref var q = ref _bd[i]; q.U += q.Spd * (0.035f + 0.22f * _bus) * dt; q.U -= MathF.Floor(q.U); }
    }

    // ---------- drawing ----------
    private Vector2 X(Vector2 w) => _mid + (w - _cam) * _unit;

    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, t = (float)f.T, grow = Smooth(0, 1.5f, f.Age);
        Simulate(f);
        _unit = (0.44f + 0.33f * k) * f.Zoom * (0.85f + 0.15f * grow);
        // the camera wanders between the boxes and leans towards the part that works
        var aim = f.Phase switch { GenPhase.Prefill => new Vector2(60, 95), _ => new Vector2(-30, 118) };
        if (f.Phase == GenPhase.Write) aim = new Vector2(OnCpu(f) ? -150 : 130, Math.Clamp(425 - 0.44f * s.H / _unit, 145, 235)); // short surfaces: keep the token box in view
        aim += new Vector2(210 * MathF.Sin(t * 0.115f), 40 * MathF.Sin(t * 0.163f + 1)) - new Vector2(f.Yaw, f.Pitch) * 260;
        _cam = f.Age < 0.1f ? aim : Vector2.Lerp(_cam, aim, 1 - MathF.Exp(-f.Dt * 0.7f));
        _mid = new Vector2(s.W * 0.5f, s.H * 0.56f);

        for (int y = 0; y < s.H; y += 2) // dark teal glow, strongest in the middle
        {
            float v = y / (float)s.H - 0.45f;
            s.Rect(0, y, s.W, 2, Teal * (0.0075f * MathF.Max(0.15f, 1 - 3.4f * v * v)));
        }
        Loose(s, k, grow);
        for (int i = 0; i < _e.Length; i++) if (_e[i].On) Bundle(s, i, t, k, Smooth(0.25f + 0.05f * i, 0.9f + 0.05f * i, f.Age));
        for (int i = 0; i < _toks; i++)
        {
            var q = _tok[i];
            Ends(q.Edge, q.Strand, t, out var a, out var b, out var c, out var d);
            Vector2 p = Surface.Bezier(a, b, c, d, q.U), m = Surface.Bezier(a, b, c, d, MathF.Max(0, q.U - 0.06f)), o = Surface.Bezier(a, b, c, d, MathF.Max(0, q.U - 0.12f));
            s.Line(o.X, o.Y, m.X, m.Y, Gold * 0.1f, Gold * 1.3f, 0.9f * k); s.Line(m.X, m.Y, p.X, p.Y, Gold * 1.3f, Gold * 2.6f, 1.2f * k);
            s.Dot(p.X, p.Y, White * 2.2f, 2.8f * k); s.Dot(p.X, p.Y, Gold * 0.10f, 9 * k);
        }
        for (int i = 0; i < NodeN; i++) if (_n[i].N > 0) Box(s, _n[i], k, Smooth(0.05f * i, 0.05f * i + 0.6f, f.Age));
        Band(s, f, t, k, grow);
    }

    /// <summary>The thin background wires and the dashes that run along them. Busier processor = more and faster dashes.</summary>
    private void Loose(Surface s, float k, float grow)
    {
        float hw = 0.42f * MathF.Max(1, k * 0.7f), lit = 0.40f + 0.6f * MathF.Min(1, _work * 1.2f);
        for (int i = 0; i < WireN; i++)
        {
            ref var w = ref _w[i];
            var c = Grey * (w.Lum * (0.10f + 0.10f * _work) * grow);
            s.Curve(X(w.A), X(w.B), X(w.C), X(w.D), c, c, hw, 10);
        }
        for (int i = 0; i < DashN; i++)
        {
            ref var q = ref _d[i];
            float on = MathF.Max(Smooth(0, 0.08f, lit - q.Rank), q.Hot) * grow * MathF.Min(1, MathF.Min(q.U, 1 - q.U) * 12);
            if (on < 0.02f) continue;
            ref var w = ref _w[q.Wire];
            Vector2 a = X(Surface.Bezier(w.A, w.B, w.C, w.D, q.U)), dir = X(Surface.Bezier(w.A, w.B, w.C, w.D, q.U + 0.01f)) - a;
            dir *= q.Len * 24 * k / MathF.Max(0.01f, dir.Length());
            var c = Vector4.Lerp(White, Gold, q.Hot) * (on * (0.75f + 0.45f * _work + 1.6f * q.Hot));
            s.Line(a.X, a.Y, a.X + dir.X, a.Y + dir.Y, c * 0.45f, c, (0.62f + 0.35f * q.Hot) * k);
        }
    }

    /// <summary>Control points (on screen) of one strand of a bundle: out of the bottom of A, into the top of B.</summary>
    private void Ends(int edge, int strand, float t, out Vector2 a, out Vector2 b, out Vector2 c, out Vector2 d)
    {
        ref var e = ref _e[edge];
        Node na = _n[e.A], nb = _n[e.B];
        float o = (strand + 0.5f) / Strands - 0.5f, o2 = ((strand * 5 + edge) % Strands + 0.5f) / Strands - 0.5f, j = _jit[(edge * Strands + strand) % 64], j2 = _jit[(edge * 5 + strand * 7 + 11) % 64];
        float lean = Math.Clamp((nb.P.X - na.P.X) / 700, -0.3f, 0.3f);
        a = na.P + new Vector2((o * 0.42f + lean) * na.W, na.H); d = nb.P + new Vector2((o2 * 0.66f - lean * 0.8f + 0.04f * j) * nb.W, 0);
        float dy = d.Y - a.Y, reach = 18 + 0.45f * MathF.Abs(dy) + 0.21f * MathF.Abs(d.X - a.X) + 22 * j, sway = 7 * MathF.Sin(t * 0.7f + strand * 1.3f + edge);
        b = a + new Vector2(24 * j2 + sway, reach); c = d - new Vector2(24 * j - sway, reach + 22 * j2);
        (a, b, c, d) = (X(a), X(b), X(c), X(d));
    }

    private void Bundle(Surface s, int edge, float t, float k, float show)
    {
        if (show <= 0) return;
        ref var e = ref _e[edge];
        for (int i = 0; i < Strands; i++)
        {
            Ends(edge, i, t, out var a, out var b, out var c, out var d);
            float l = (0.20f + 1.25f * e.Load) * (0.75f + 0.25f * _jit[(edge + i * 9) % 64]) * show;
            s.Curve(a, b, c, d, e.C * l, Vector4.Lerp(e.C, White, 0.25f) * l, 0.95f * k, 20);
            int runs = e.Load > 0.45f ? 2 : 1; // small lights that travel with the load
            for (int r = 0; r < runs; r++)
            {
                float u = _flowT * (0.8f + 0.4f * _jit[i + 20]) + i * 0.37f + r * 0.5f + edge * 0.21f; u -= MathF.Floor(u);
                Vector2 p = Surface.Bezier(a, b, c, d, u), q = Surface.Bezier(a, b, c, d, MathF.Max(0, u - 0.05f));
                s.Line(q.X, q.Y, p.X, p.Y, e.C * l, White * (1.0f + 1.6f * l), 1.1f * k);
                s.Dot(p.X, p.Y, White * (0.8f + 1.6f * l), 2.3f * k);
            }
        }
    }

    private void Box(Surface s, Node n, float k, float show)
    {
        if (show <= 0) return;
        float u = _unit, w = n.W * u, h = n.H * u * show, hot = n.Hot;
        var p = X(n.P); p.X -= w * 0.5f;
        if (p.X > s.W + 20 || p.X + w < -20 || p.Y > s.H + 20 || p.Y + h < -20) return;
        s.Shade(p.X - 5 * k, p.Y - 4 * k, w + 10 * k, h + 9 * k, 0.45f);
        s.Shade(p.X, p.Y, w, h, 0.05f);
        // wide lines instead of Rect: their edges move in fractions of a pixel, so the slow pan does not stutter
        void Bar(float x, float y, float bw, float bh, Vector4 c0, Vector4 c1) { if (bw > 0.5f) s.Line(p.X + x * u, p.Y + (y + bh * 0.5f) * u, p.X + x * u + bw * u, p.Y + (y + bh * 0.5f) * u, c0, c1, bh * 0.5f * u); }
        Bar(0, 0, n.W, n.H * show, Panel, Panel * 0.8f);
        Bar(0, 0, n.W, HeadH, n.C * (0.40f + 0.30f * n.Load + 0.4f * hot), n.C * (0.28f + 0.16f * n.Load + 0.25f * hot));
        var edge = n.C * (0.30f + 1.0f * n.Load + 1.6f * hot);
        s.Box(p.X, p.Y, w, h, edge, (0.4f + 0.3f * n.Load) * k);
        for (int i = 0; i < 5; i++) // pins
        {
            float x = p.X + w * (i + 0.8f) / 5.6f;
            s.Dot(x, p.Y - 1.5f * k, Pin[(i + 2) % 3] * 1.6f, 2.2f * k); s.Dot(x, p.Y + h + 1.5f * k, Pin[i % 3] * 1.6f, 2.2f * k);
        }
        if (show < 0.95f) return;
        void Say(string text, float x, float y, float size, Vector4 c) => s.Text(text, p.X + x * u, p.Y + y * u, size * u, c);
        Say(n.Title, 8, 2, 16, White * 1.5f);
        for (int i = 0; i < n.N; i++)
        {
            ref var r = ref n.R[i];
            float y = HeadH + 5 + i * RowH, x = 9;
            if (r.Check > 0)
            {
                s.Box(p.X + 9 * u, p.Y + (y + 3) * u, 9 * u, 9 * u, White * 0.55f, 0.45f * k);
                if (r.Check == 2) Bar(11, y + 5, 5, 5, Lime * 1.6f, Lime * 1.6f);
                x = 23;
            }
            if (r.Level >= 0)
            {
                Bar(x - 2, y, n.W - x - 5, RowH - 3, n.C * 0.025f, n.C * 0.025f);
                Bar(x - 2, y, (n.W - x - 5) * r.Shown, RowH - 3, n.C * (0.09f + 0.06f * n.Load), n.C * (0.20f + 0.16f * n.Load));
            }
            Say(r.Key, x + 2, y - 0.5f, 14, White * 0.62f);
            Say(r.Val, n.W - 9 - r.Val.Length * 7, y - 0.5f, 14, White * 1.25f);
        }
    }

    /// <summary>The band of streaks across the top: bus traffic. Under it a ruler with the speed of the last minute.</summary>
    private void Band(Surface s, in Frame f, float t, float k, float grow)
    {
        float h = s.H * 0.155f * grow, pan = (_cam.X * _unit * 0.3f + s.W * 4) / s.W, ruler = 19 * k;
        if (h < 6) return;
        s.Shade(0, 0, s.W, h, 0.05f); s.Shade(0, h, s.W, ruler, 0);
        float Y(int i, float x)
        {
            var b = _band[i];
            return h * Math.Clamp(0.06f + 0.86f * b.Y + b.Amp * MathF.Sin((x + pan) * b.Freq * 3 + b.Phase + t * 0.12f), 0.02f, 0.97f);
        }
        const int Seg = 11;
        for (int i = 0; i < BandWires; i++)
        {
            var c = Teal * (_band[i].Lum * (0.10f + 0.22f * _bus));
            for (int j = 0; j < Seg; j++) s.Line(j * s.W / (float)Seg, Y(i, j / (float)Seg), (j + 1) * s.W / (float)Seg, Y(i, (j + 1) / (float)Seg), c, 0.4f * MathF.Max(1, k * 0.7f));
        }
        for (int i = 0; i < BandDashes; i++)
        {
            ref var q = ref _bd[i];
            float on = Smooth(0, 0.1f, 0.45f + 0.6f * _bus - q.Rank);
            if (on <= 0) continue;
            float x = (q.U + pan) % 1 * 1.1f - 0.05f, x1 = x + q.Len * 34 * k / s.W;
            var c = Vector4.Lerp(Teal, White, 0.10f + 0.6f * q.Hot * q.Hot) * (on * (0.55f + 0.7f * _bus));
            s.Line(x * s.W, Y(q.Wire, x), x1 * s.W, Y(q.Wire, x1), c * 0.5f, c, 0.75f * k);
        }

        s.Rect(0, h, s.W, ruler, Panel * 0.7f);
        s.Line(0, h, s.W, h, Teal * 0.5f, 0.5f * k); s.Line(0, h + ruler, s.W, h + ruler, Teal * 0.5f, 0.5f * k);
        var hist = f.Data.TpsHistory;
        float top = hist.Length > 0 ? hist.Max() : 0;
        for (int i = 0; i < hist.Length && top > 0; i++)
        {
            float x = (i + 0.5f) * s.W / hist.Length, v = hist[i] / top * (ruler - 5 * k);
            if (v > 0.5f) s.Line(x, h + ruler, x, h + ruler - v, Lime * 0.30f, Lime * 0.10f, s.W * 0.36f / hist.Length);
        }
        for (int i = 0; i <= 12; i++)
        {
            float x = i * s.W / 12f;
            s.Line(x, h, x, h + 4 * k, White * 0.7f, 0.5f * k);
            s.Dot(x, h - 2 * k, Pin[2], 1.8f * k);
            if (i is 0 or 12 || s.W < 420 || s.W < 700 && i % 2 == 1) continue;
            string text = "-" + Fmt.Num(60 - i * 5, 0) + " s";
            s.Text(text, x - text.Length * 2.6f * k, h + 4.5f * k, 10.5f * k, White * 0.9f);
        }
        if (top > 0 && s.W >= 420) { const string cap = "tok/s"; s.Text(cap, s.W - (cap.Length * 5.4f + 6) * k, h + 4.5f * k, 10.5f * k, Lime * 1.2f); }
    }
}
