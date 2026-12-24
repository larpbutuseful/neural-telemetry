using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A tilted wall of cards with real names and values, split by glowing neural trunks. A neon route follows the request from card to card.</summary>
public sealed class ColumnsScene : Scene
{
    public override string Legend => "PINK ROUTE = PATH OF THE REQUEST  //  1 BEAD = 1 TOKEN  //  TRUNKS GLOW WITH THE LOAD";

    private const int Procs = 0, Servers = 1, Models = 2, Memory = 3, Compute = 4, Output = 5, History = 6, Cols = 7, Rows = 7, Gaps = Cols + 1;
    private const float PitchU = 0.70f, PitchV = 0.262f, CardW = 0.54f, CardH = 0.215f, UnitW = 176, UnitH = 70, Roll = 0.05f;
    private const int Stages = 5, PerCard = 8, PerGap = 24, Step = PerCard + PerGap, RouteN = (Stages - 1) * Step + PerCard + 1;
    private const int StarN = 300, MaxBeads = 160;

    private static readonly Vector4 Pink = Surface.Rgb(0xFF2E88), Hot = Surface.Rgb(0xFFD0E4), White = Surface.Rgb(0xEDEBFF), Cyan = Surface.Rgb(0x4FE3E8),
        Magenta = Surface.Rgb(0xFF4FA8), Violet = Surface.Rgb(0x9C86FF), Glass = Surface.Rgb(0x1D1C2C);
    private static readonly Vector4[] Accent = new uint[] { 0x4FD8D0, 0x58B8FF, 0xFF4F8E, 0xA98BFF, 0xFFB648, 0xD8F050, 0x4FD8D0 }.Select(h => Surface.Rgb(h)).ToArray();
    private static readonly int[] RowShift = { 0, 1, -1, 1, 0, -1, 0 }; // the most important card of each column sits on a different row: the route has to climb

    private sealed class Card
    {
        public string Title = "";
        public readonly string[] Key = { "", "", "" }, Val = { "", "", "" };
        public float Level, Shown, Lit; // Level < 0: no bar
        public int N;
    }
    private struct Strand { public int P0, N, Gap; public Vector4 C; public float Phase, Lum, Hw; }
    private struct Star { public Vector3 P; public float Phase, Size; public Vector4 C; }
    private struct Bead { public float I; public int Branch; }

    private readonly Card[,] _card = new Card[Cols, Rows];
    private readonly int[] _used = new int[Cols];
    private readonly List<Vector3> _pt = new();
    private readonly List<Strand> _strand = new();
    private readonly List<(Vector3 P, int Gap, float Phase, float Size)> _knot = new();
    private readonly Star[] _star = new Star[StarN];
    private readonly Vector3[] _starScr = new Vector3[StarN];
    private readonly List<(int A, int B, float Bow, Vector4 C)> _web = new();
    private readonly Vector2[][] _route = { new Vector2[RouteN], new Vector2[RouteN] };
    private readonly int[,] _stop = new int[2, Stages]; // row of the card visited at each stage, per branch
    private readonly Bead[] _bead = new Bead[MaxBeads];
    private readonly float[] _glow = new float[Gaps];
    private int _beads, _branches;
    private float _head = Step, _on, _refresh = 9, _camU, _flash, _ring = 9;
    private GenPhase _was;

    public ColumnsScene()
    {
        for (int c = 0; c < Cols; c++) for (int r = 0; r < Rows; r++) _card[c, r] = new Card();
        for (int g = 0; g < Gaps; g++) Trunk(g);
        for (int i = 0; i < StarN; i++)
        {
            float pick = R01();
            _star[i] = new Star { P = new Vector3(R11() * PitchU * 3.9f, R11() * 1.06f, 0.04f + 0.30f * R01() * R01()), Phase = R01() * 9, Size = 0.6f + 1.3f * MathF.Pow(R01(), 3),
                C = pick < 0.6f ? White : pick < 0.75f ? Cyan : pick < 0.88f ? Magenta : Violet };
        }
        for (int i = 0; i < StarN; i++)
        {
            int me = i;
            foreach (int j in Enumerable.Range(0, StarN).Where(j => j != me).OrderBy(j => Vector3.DistanceSquared(_star[me].P, _star[j].P)).Take(2))
                if (i < j || R01() < 0.3f) _web.Add((i, j, 0, _star[i].C * 0.17f));
            // long loose fibres that cross one or two columns
            if (i % 5 == 0) _web.Add((i, Enumerable.Range(0, 12).Select(_ => Rng.Next(StarN)).MinBy(j => MathF.Abs(Vector3.Distance(_star[me].P, _star[j].P) - 0.7f)), 0.10f * R11(), _star[i].C * 0.15f));
        }
    }

    private static float GapU(int g) => (g - Cols * 0.5f) * PitchU;
    private static float CardU(int c) => GapU(c) + PitchU * 0.5f;
    private static float RowV(int r) => ((Rows - 1) * 0.5f - r) * PitchV;
    /// <summary>Wall coordinates to world: the whole wall leans a little.</summary>
    private static Vector3 Wall(float u, float v, float z = 0) => new(u - v * Roll, v + u * Roll, z);

    /// <summary>One trunk: filaments that meet in knots, and twigs that reach for the cards on both sides.</summary>
    private void Trunk(int g)
    {
        float u0 = GapU(g), seed = R01() * 9;
        float Spread(float v) => 0.010f + 0.034f * MathF.Pow(MathF.Abs(MathF.Sin(v * 4.6f + seed)), 1.5f);
        float Bend(float v) => 0.014f * MathF.Sin(v * 3.1f + seed) + 0.008f * MathF.Sin(v * 8.3f + seed * 2);
        Vector4 tint = (g % 3) switch { 0 => Cyan, 1 => Magenta, _ => Violet };
        void Add(int from, float lum, float hw, Vector4 c) => _strand.Add(new Strand { P0 = from, N = _pt.Count - from, Gap = g, C = c, Phase = R01() * 9, Lum = lum, Hw = hw });

        for (int i = 0; i < 18; i++)
        {
            float a = R11(), w = 3 + 5 * R01(), ph = R01() * 9, top = 1.12f - 0.5f * R01() * R01(), bottom = -1.10f + 0.5f * R01() * R01();
            int from = _pt.Count;
            for (int j = 0; j <= 24; j++)
            {
                float v = top + (bottom - top) * j / 24f, swirl = MathF.Sin(v * w + ph);
                _pt.Add(new Vector3(u0 + Bend(v) + Spread(v) * (0.55f * a + 0.6f * swirl), v, 0.05f + 0.6f * Spread(v) * MathF.Cos(v * w + ph)));
            }
            Add(from, 0.16f + 1.5f * MathF.Pow(R01(), 3), 0.35f + 0.35f * R01() * R01(), i < 10 ? White : Vector4.Lerp(tint, White, 0.4f * R01()));
        }
        for (int r = 0; r <= Rows; r++)
            for (int n = 0; n < 9; n++) // twigs
            {
                float side = n % 2 * 2 - 1, v1 = RowV(r) + PitchV * 0.5f + R11() * 0.10f, v0 = v1 + (R01() < 0.5f ? -1 : 1) * (0.07f + 0.16f * R01()), reach = 0.04f + 0.05f * R01() + (n > 6 ? 0.12f : 0);
                int from = _pt.Count;
                for (int j = 0; j <= 7; j++)
                {
                    float q = j / 7f;
                    _pt.Add(new Vector3(u0 + Bend(v0) * (1 - q) + side * reach * q * q * q, v0 + (v1 - v0) * MathF.Sin(q * MathF.PI * 0.5f), 0.06f - 0.03f * q));
                }
                Add(from, 0.5f + 0.5f * R01(), 0.35f, R01() < 0.6f ? White : tint);
                if (n < 4) _knot.Add((_pt[^1], g, R01() * 9, 0.5f + 0.5f * R01()));
            }
        for (int i = 0; i < 18; i++)
        {
            float v = 1.0f - 2.0f * R01();
            _knot.Add((new Vector3(u0 + Bend(v) + R11() * Spread(v) * 0.8f, v, 0.07f), g, R01() * 9, i < 5 ? 1.7f : 0.7f + 0.6f * R01()));
        }
        for (int i = 0; i < 9; i++) // roots under the wall
        {
            float u = u0 + R11() * PitchU * 0.5f, len = 0.10f + 0.22f * R01();
            int from = _pt.Count;
            for (int j = 0; j <= 5; j++) _pt.Add(new Vector3(u + (u0 - u) * 0.12f * (1 - j / 5f), -0.93f - len * j / 5f, 0.02f));
            Add(from, 0.35f, 0.35f, R01() < 0.5f ? tint : White);
            _knot.Add((_pt[^1], g, R01() * 9, 0.5f));
        }
    }

    // ---------- content ----------
    private Card Next(int col, string title, float level = -1)
    {
        if (_used[col] >= Rows) return new Card();
        var c = _card[col, RowOf(col, _used[col]++)];
        c.Title = title; c.Level = level; c.N = 0;
        return c;
    }
    /// <summary>Slot of the n-th card of a column: from the middle outwards.</summary>
    private static int RowOf(int col, int n)
    {
        int mid = Rows / 2 + RowShift[col];
        for (int d = 0, k = 0; ; d++)
            foreach (int r in d == 0 ? stackalloc[] { mid } : stackalloc[] { mid - d, mid + d })
                if (r >= 0 && r < Rows && k++ == n) return r;
    }
    private static void Row(Card c, string key, string val) { if (c.N < 3 && val.Length > 0) { c.Key[c.N] = key; c.Val[c.N++] = val; } }
    /// <summary>Like Short, with an ellipsis that exists in the glyph set of the surface.</summary>
    private static string Cut(string name, int max) => Short(name, 99) is var n && n.Length > max ? n[..(max - 2)] + ".." : n;
    private static string Gb(double v) => Fmt.Num(v, 1) + " GB";
    private static string Pct(double v) => Fmt.Num(v * 100, 0) + "%";
    private static float Part(double a, double b) => b > 0 && double.IsFinite(a) ? (float)Math.Clamp(a / b, 0, 1) : -1;

    private void Fill(in Frame f)
    {
        var d = f.Data;
        Array.Clear(_used);
        foreach (var p in d.Procs) { var c = Next(Procs, Cut(p.Name, 20), Part(p.VramGb, f.VramTotalGb)); Row(c, "gpu memory", Fmt.Num(p.VramGb, 2) + " GB"); }
        foreach (var name in d.Servers.OrderByDescending(n => n == d.Provider))
        {
            var c = Next(Servers, Cut(name, 20));
            int n = d.Models.Count(m => m.Provider == name);
            if (n > 0) Row(c, "models", Fmt.Num(n, 0));
            if (name == d.Provider && d.Model.Length > 0) Row(c, "in memory", Cut(d.Model, 15));
        }
        double room = Math.Max(f.VramTotalGb, f.RamTotalGb);
        if (d.Model.Length > 0)
        {
            var c = Next(Models, Cut(d.Model, 21), Part(d.ModelVramGb + d.ModelRamGb, room));
            Row(c, "parameters", d.Params); Row(c, "quant", d.Quant); Row(c, "state", "in memory");
        }
        foreach (var m in d.Models.Where(m => m.Name != d.Model))
        {
            var c = Next(Models, Cut(m.Name, 21), Part(m.SizeGb, room));
            if (m.SizeGb > 0) Row(c, "size", Gb(m.SizeGb));
            Row(c, "server", m.Provider);
        }
        bool onCpu = OnCpu(f), both = !onCpu && d.SplitKnown && d.ModelRamGb > 0.05 && d.Model.Length > 0;
        void Vram(in Frame q) { if (q.VramTotalGb <= 0) return; var c = Next(Memory, "VRAM", q.Vram); Row(c, "used", Gb(q.VramGb)); Row(c, "total", Gb(q.VramTotalGb)); if (d.SplitKnown && d.ModelVramGb > 0) Row(c, d.ModelVramGb > q.VramTotalGb ? "model, all GPUs" : "model", Gb(d.ModelVramGb)); }
        void Ram(in Frame q) { if (q.RamTotalGb <= 0) return; var c = Next(Memory, "RAM", q.Ram); Row(c, "used", Gb(q.RamGb)); Row(c, "total", Gb(q.RamTotalGb)); if (d.SplitKnown && d.ModelRamGb > 0) Row(c, "model", Gb(d.ModelRamGb)); }
        void Cpu(in Frame q) { var c = Next(Compute, "CPU", q.Cpu); Row(c, "load", Pct(q.Cpu)); Row(c, "chip", Cut(d.Cpu, 20)); }
        if (onCpu) { Ram(f); Vram(f); Cpu(f); } else { Vram(f); Ram(f); }
        if (f.HasPcie) { var c = Next(Memory, "PCIe bus", f.Pcie); Row(c, "to GPU", Fmt.Num(f.RxMBs, 0) + " MB/s"); Row(c, "from GPU", Fmt.Num(f.TxMBs, 0) + " MB/s"); }
        if (f.HasPower) { var c = Next(Memory, "Memory bus", f.MemCtrl); Row(c, "load", Pct(f.MemCtrl)); }
        bool first = true;
        foreach (var g in d.Gpus.OrderByDescending(g => g.Monitored))
        {
            double load = first && f.HasGpu ? f.Gpu : g.Utilization / 100;
            var c = Next(Compute, Cut(g.Name.Replace("NVIDIA ", "").Replace("(R)", "").Replace("(TM)", ""), 21), Part(load, 1));
            if (double.IsFinite(load)) Row(c, "load", Pct(load));
            if (double.IsFinite(g.TempC) && g.TempC > 0) Row(c, "temperature", Fmt.Num(g.TempC, 0) + " C");
            if (double.IsFinite(g.PowerW) && g.PowerW > 0) Row(c, "power", Fmt.Num(g.PowerW, 0) + " W"); else if (g.VramTotalGb > 0) Row(c, "memory", Gb(g.VramTotalGb));
            if (first && !onCpu) Cpu(f);
            first = false;
        }
        if (first && !onCpu) Cpu(f);

        float best = Math.Max(1, d.TpsHistory.Length > 0 ? d.TpsHistory.Max() : 1);
        var live = Next(Output, "Tokens", f.Phase == GenPhase.Write ? Part(f.Tps, Math.Max(best, f.Tps)) : 0);
        Row(live, "state", f.Phase switch { GenPhase.Prefill => "reading prompt", GenPhase.Write => "writing", _ => "idle" });
        if (f.Phase != GenPhase.Idle) { Row(live, "speed", Fmt.Num(f.Tps, 1) + " tok/s"); Row(live, "written", Fmt.Num(f.TotalTokens, 0)); }
        if (f.PromptTokens > 0 && f.Phase != GenPhase.Idle) Row(Next(Output, "Prompt"), "tokens", Fmt.Num(f.PromptTokens, 0));
        if (best > 1) Row(Next(Output, "Last 60 s"), "best speed", Fmt.Num(best, 1) + " tok/s");
        if (d.Recent.Count > 0)
        {
            var r = d.Recent[0];
            if (r.TtftMs > 0) Row(Next(Output, "First token"), "last run", Fmt.Num(r.TtftMs, 0) + " ms");
            if (r.PrefillTokPerS > 0) Row(Next(Output, "Prompt speed"), "last run", Fmt.Num(r.PrefillTokPerS, 0) + " tok/s");
            if (r.DurationS > 0) Row(Next(Output, "Duration"), "last run", Fmt.Num(r.DurationS, 1) + " s");
        }
        double top = d.Recent.Count > 0 ? d.Recent.Max(r => r.TokPerS) : 1;
        foreach (var r in d.Recent.Take(Rows))
        {
            var c = Next(History, Cut(r.Model, 21), Part(r.TokPerS, top));
            Row(c, "speed", Fmt.Num(r.TokPerS, 1) + " tok/s"); Row(c, "written", Fmt.Num(r.CompletionTokens, 0)); Row(c, "prompt", Fmt.Num(r.PromptTokens, 0));
        }
        for (int c = 0; c < Cols; c++) for (int n = _used[c]; n < Rows; n++) { var e = _card[c, RowOf(c, n)]; e.Title = ""; e.N = 0; e.Level = -1; }

        // the way of the request: server, model, memory, processor, tokens. A model split between VRAM and RAM takes both ways
        _branches = _used[Servers] > 0 && _used[Models] > 0 && _used[Memory] > 0 && _used[Compute] > 0 && d.Model.Length > 0 ? both && _used[Memory] > 1 && _used[Compute] > 1 ? 2 : 1 : 0;
        for (int b = 0; b < _branches; b++)
        {
            for (int st = 0; st < Stages; st++) _stop[b, st] = RowOf(Servers + st, b == 1 && st is 2 or 3 ? 1 : 0);
            for (int i = 0; i < RouteN; i++)
            {
                int st = i / Step, k = i % Step;
                float u = CardU(Servers + st), v = RowV(_stop[b, st]) - CardH * 0.5f;
                if (k <= PerCard) { _route[b][i] = new Vector2(u + CardW * (k / (float)PerCard - 0.5f), v); continue; }
                float v2 = RowV(_stop[b, st + 1]) - CardH * 0.5f, ua = u + CardW * 0.5f, ub = ua + PitchU - CardW, um = (ua + ub) * 0.5f;
                _route[b][i] = Surface.Bezier(new(ua, v), new(um + 0.02f, v), new(um - 0.02f, v2), new(ub, v2), (k - PerCard) / (float)PerGap);
            }
        }
    }

    private static bool OnCpu(in Frame f) => f.Data.SplitKnown ? f.Data.ModelVramGb < 0.05 && f.Data.ModelRamGb > 0 : f.VramTotalGb < 1;

    private void Simulate(in Frame f)
    {
        float dt = f.Dt;
        if ((_refresh += dt) > 0.2f || f.Phase != _was) { _refresh = 0; Fill(f); }
        bool busy = f.Phase != GenPhase.Idle;
        if (busy && _was == GenPhase.Idle) { _head = 0; _ring = 0; }
        _was = f.Phase;

        // the head: runs to the processor while the prompt is read, then loops memory > processor > tokens while the model writes
        float end = RouteN - 1, hold = 3 * Step + PerCard, parked = Step + PerCard * 0.5f, before = _head;
        if (busy || _head > parked + 1)
        {
            _head += dt * (f.Phase == GenPhase.Prefill ? 105 : 46);
            if (f.Phase == GenPhase.Prefill) _head = MathF.Min(_head, hold);
            if (_head >= end) { _head = busy ? 2 * Step : parked; before = _head; _ring = busy ? _ring : 9; }
        }
        _on += ((busy ? 1 : f.Data.Model.Length > 0 ? 0.32f : 0) - _on) * (1 - MathF.Exp(-dt * 2.5f));
        _ring += dt;
        _flash *= MathF.Exp(-dt * 6);
        foreach (var c in _card) { c.Lit *= MathF.Exp(-dt * (busy ? 0.22f : 0.7f)); c.Shown += (MathF.Max(0, c.Level) - c.Shown) * (1 - MathF.Exp(-dt * 6)); }
        for (int b = 0; b < _branches; b++)
        {
            for (int st = 0; st < Stages; st++) if (busy && before <= st * Step + PerCard && _head >= st * Step) { var c = _card[Servers + st, _stop[b, st]]; c.Lit = MathF.Max(c.Lit, MathF.Min(1, c.Lit + dt * 9)); }
            var home = _card[Models, _stop[b, 1]]; home.Lit = MathF.Max(home.Lit, 0.30f);
        }
        for (int i = 0; i < _beads;)
        {
            ref var q = ref _bead[i];
            if ((q.I += dt * 62) < end - PerCard && q.Branch < _branches) { i++; continue; }
            _flash = MathF.Min(1, _flash + 0.3f);
            _bead[i] = _bead[--_beads];
        }
        for (int i = 0; f.Age > 0.6f && i < f.Tokens && _beads < MaxBeads && _branches > 0; i++) _bead[_beads++] = new Bead { I = 2 * Step + PerCard - 6 * R01(), Branch = Rng.Next(_branches) };

        float work = OnCpu(f) ? f.Cpu : f.Gpu, write = f.Phase == GenPhase.Write ? 1 : 0;
        Span<float> load = stackalloc float[Gaps] { f.Cpu, f.Cpu, busy ? 0.9f : 0.15f, MathF.Max(f.Vram, f.Ram) * (busy ? 1 : 0.6f), MathF.Max(f.MemCtrl, f.Pcie), work, write * 0.9f, f.Ram };
        for (int g = 0; g < Gaps; g++) _glow[g] += (load[g] - _glow[g]) * (1 - MathF.Exp(-dt * 4));
    }

    // ---------- drawing ----------
    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, t = (float)f.T, grow = Smooth(0, 1.5f, f.Age);
        Simulate(f);
        int side = Math.Min(s.W, s.H);
        float px = MathF.Max(0.56f * side * MathF.Pow(Math.Clamp(640f / side, 0.6f, 2.2f), 0.6f), s.H / 2.05f), seen = s.W / px; // small surfaces show fewer, larger cards
        var h2 = At(0, _head);
        float slack = MathF.Max(0.25f, Cols * PitchU * 0.5f - seen * 0.40f), to = Math.Clamp((_branches > 0 ? h2.X * 0.75f : 0) + 0.12f * MathF.Sin(t * 0.21f), -slack, slack);
        _camU += (to - _camU) * (f.Age < 0.1f ? 1 : 1 - MathF.Exp(-f.Dt * 1.1f));
        float camV = seen < 2.2f || s.H / px < 1.5f ? h2.Y * 0.5f : 0.02f;
        var cam = new Cam(s, 0.27f + 0.10f * MathF.Sin(t * 0.17f) + f.Yaw, 0.10f + 0.05f * MathF.Sin(t * 0.23f) + f.Pitch, 2.7f, px / side * f.Zoom * (0.86f + 0.14f * grow), Wall(_camU, camV * (_branches > 0 ? 1 : 0)), 0.5f, 0.5f);

        for (int c = 0; c < Cols; c++) for (int r = 0; r < Rows; r++) DrawCard(s, cam, c, r, k, Smooth(0.10f * c, 0.10f * c + 0.7f, f.Age - 0.03f * r));
        Beam(s, cam, h2, k, grow);
        Trunks(s, cam, t, k, grow);
        Web(s, cam, t, k, grow, f.Phase == GenPhase.Idle ? 0.7f : 1);
        Route(s, cam, k, grow);
        if (_branches > 0 && grow > 0.9f && s.W >= 420 && cam.Project(Wall(h2.X, h2.Y, 0.04f), out var p))
        {
            string state = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", _ => "IN MEMORY" };
            s.Label(p.X + 16 * k, MathF.Min(p.Y + 14 * k, s.H - 56), Short(f.Data.Model), Pink, LabelKind.Card, state);
        }
    }

    private Vector2 At(int branch, float i)
    {
        i = Math.Clamp(i, 0, RouteN - 1);
        int a = (int)i, b = Math.Min(a + 1, RouteN - 1);
        return Vector2.Lerp(_route[branch][a], _route[branch][b], i - a);
    }

    private void DrawCard(Surface s, in Cam cam, int col, int row, float k, float show)
    {
        if (show <= 0) return;
        var c = _card[col, row];
        float u = CardU(col), v = RowV(row), z = -0.25f * (1 - show) - (c.Title.Length == 0 ? 0.03f : 0), lit = c.Lit;
        if (!cam.Project(Wall(u - CardW / 2, v + CardH / 2, z), out var a) || !cam.Project(Wall(u + CardW / 2, v + CardH / 2, z), out var b)
            || !cam.Project(Wall(u + CardW / 2, v - CardH / 2, z), out var e) || !cam.Project(Wall(u - CardW / 2, v - CardH / 2, z), out var d)) return;
        if (MathF.Max(b.X, e.X) < 0 || MathF.Min(a.X, d.X) > s.W || MathF.Max(d.Y, e.Y) < 0 || MathF.Min(a.Y, b.Y) > s.H) return;
        Vector2 A = new(a.X, a.Y), B = new(b.X, b.Y), E = new(e.X, e.Y), D = new(d.X, d.Y);
        float near = Math.Clamp((a.Z + b.Z) * 0.5f, 0.6f, 1.4f) * show, has = c.Title.Length == 0 ? 0.45f : 1;
        Quad(s, A, B, E, D, Glass * (0.75f * near * has) + Pink * (0.045f * lit), Glass * (0.32f * near * has) + Pink * (0.17f * lit));
        var edge = Vector4.Lerp(Glass * (2.6f * has), Pink * 1.8f, MathF.Min(1, lit * 1.3f)) * near;
        void Frame(Vector4 col4, float hw) { s.Line(A.X, A.Y, B.X, B.Y, col4, hw); s.Line(B.X, B.Y, E.X, E.Y, col4, hw); s.Line(E.X, E.Y, D.X, D.Y, col4, hw); s.Line(D.X, D.Y, A.X, A.Y, col4, hw); }
        Frame(edge, (0.45f + 0.75f * lit) * k);
        if (lit > 0.05f) { Frame(Pink * (0.34f * lit), 2.8f * k); Frame(Hot * (0.30f * lit * lit), 0.5f * k); }
        if (c.Title.Length == 0) return;

        Vector2 r = (B - A) / UnitW, dn = (D - A) / UnitH;
        Vector2 Pt(float x, float y) => A + r * x + dn * y;
        var accent = Accent[col];
        var m = Pt(8, 11.5f);
        s.Dot(m.X, m.Y, Vector4.Lerp(accent, White, lit) * (1.6f * near), 2.6f * k * near);
        s.Text(c.Title, Pt(14, 3.5f), r * 0.92f, dn * 0.92f, White * (1.25f * near));
        for (int i = 0; i < c.N; i++)
        {
            float y = 21 + i * 11.5f;
            s.Text(c.Key[i], Pt(14, y), r * 0.70f, dn * 0.70f, White * (0.42f * near));
            s.Text(c.Val[i], Pt(UnitW - 8 - c.Val[i].Length * 5.6f, y), r * 0.70f, dn * 0.70f, Vector4.Lerp(i == 0 ? accent : White, White, lit * 0.8f) * (1.05f * near));
        }
        if (c.Level < 0) return;
        Vector2 l0 = Pt(14, 62), l1 = Pt(UnitW - 10, 62), lv = Vector2.Lerp(l0, l1, c.Shown);
        s.Line(l0.X, l0.Y, l1.X, l1.Y, White * (0.10f * near), 0.6f * k);
        s.Line(l0.X, l0.Y, lv.X, lv.Y, Vector4.Lerp(accent, Hot, lit) * (1.1f * near), 0.9f * k);
    }

    /// <summary>Fills a convex, almost upright quad (top-left, top-right, bottom-right, bottom-left) with a vertical gradient.</summary>
    private static void Quad(Surface s, Vector2 a, Vector2 b, Vector2 c, Vector2 d, Vector4 top, Vector4 bottom)
    {
        float y0 = MathF.Min(a.Y, b.Y), y1 = MathF.Max(c.Y, d.Y), inv = 1 / MathF.Max(1, y1 - y0);
        for (int y = Math.Max(0, (int)y0), last = Math.Min(s.H - 1, (int)y1); y <= last; y++)
        {
            float lo = float.MaxValue, hi = float.MinValue, py = y + 0.5f;
            void Cut(Vector2 p, Vector2 q)
            {
                if (p.Y > py == q.Y > py) return;
                float x = p.X + (q.X - p.X) * (py - p.Y) / (q.Y - p.Y);
                lo = MathF.Min(lo, x); hi = MathF.Max(hi, x);
            }
            Cut(a, b); Cut(b, c); Cut(c, d); Cut(d, a);
            if (hi > lo) s.Rect(lo, y, hi - lo, 1, Vector4.Lerp(top, bottom, (py - y0) * inv));
        }
    }

    /// <summary>The vertical column of light that stands on the head of the route.</summary>
    private void Beam(Surface s, in Cam cam, Vector2 at, float k, float grow)
    {
        if (_branches == 0 || !cam.Project(Wall(at.X, 1.1f, 0.02f), out var a) || !cam.Project(Wall(at.X, at.Y, 0.02f), out var m) || !cam.Project(Wall(at.X, -1.1f, 0.02f), out var b)) return;
        float e = _on * grow;
        for (int i = -14; i <= 14; i++) // strips side by side: a smooth cross-section for the price of one wide line
        {
            float x = i * 2.4f * k, q = 1 - i * i / 225f;
            var c = Pink * (e * (0.17f * q * q * q + (i == 0 ? 0.25f : 0)));
            s.Line(a.X + x, a.Y, m.X + x, m.Y, c * 0.25f, c, 1.2f * k); s.Line(m.X + x, m.Y, b.X + x, b.Y, c, c * 0.25f, 1.2f * k);
        }
    }

    private void Trunks(Surface s, in Cam cam, float t, float k, float grow)
    {
        float floor = 1.15f - 2.6f * grow; // entrance: they grow down from the top
        float headGap = _branches > 0 ? At(0, _head).X : 99;
        foreach (ref readonly var q in System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_strand))
        {
            float glow = _glow[q.Gap], pink = _on * MathF.Max(0, 1 - MathF.Abs(GapU(q.Gap) - headGap) / 0.30f), speed = 0.22f + 0.75f * glow, lum = q.Lum * (0.13f + 0.75f * glow + 0.45f * pink);
            var c = Vector4.Lerp(q.C, Pink, 0.75f * pink);
            Vector3 last = default; float lastL = 0; bool ok = false;
            for (int i = 0; i < q.N; i++)
            {
                var w = _pt[q.P0 + i];
                if (w.Y < floor) break;
                bool on = cam.Project(Wall(w.X + 0.006f * MathF.Sin(t * 1.1f + w.Y * 7 + q.Phase), w.Y, w.Z), out var p);
                if (i == 0 && (p.X < -140 * k || p.X > s.W + 140 * k)) break;
                float wave = w.Y * 0.55f + t * speed + q.Phase; wave -= MathF.Floor(wave);           // light running down the filament
                float l = lum * (0.45f + 2.6f * MathF.Pow(1 - MathF.Abs(wave * 2 - 1), 5)) * Math.Clamp(p.Z * 1.5f - 0.6f, 0.3f, 1.3f);
                if (ok && on) s.Line(last.X, last.Y, p.X, p.Y, c * lastL, c * l, q.Hw * MathF.Max(1, k * 0.8f));
                (last, lastL, ok) = (p, l, on);
            }
        }
        foreach (var (w, g, ph, size) in _knot)
        {
            if (w.Y < floor || !cam.Project(Wall(w.X, w.Y, w.Z), out var p)) continue;
            float l = (0.35f + 1.1f * _glow[g]) * (0.65f + 0.35f * MathF.Sin(t * 1.7f + ph * 5));
            s.Dot(p.X, p.Y, White * (2.0f * l), (0.8f + 1.0f * size) * k * p.Z);
            if (size > 1.4f) s.Dot(p.X, p.Y, Vector4.Lerp(White, Violet, 0.5f) * (0.16f * l), 11 * k * p.Z);
        }
    }

    private void Web(Surface s, in Cam cam, float t, float k, float grow, float e)
    {
        for (int i = 0; i < StarN; i++)
        {
            ref var q = ref _star[i];
            var w = q.P + new Vector3(0.022f * MathF.Sin(t * 0.33f + q.Phase), 0.022f * MathF.Cos(t * 0.27f + q.Phase * 3), 0);
            _starScr[i] = cam.Project(Wall(w.X, w.Y, w.Z + 1.2f * (1 - grow)), out var p) ? p : new Vector3(float.NaN);
            if (p.Z > 0) s.Dot(p.X, p.Y, Vector4.Lerp(q.C, White, 0.6f) * (e * grow * (1.1f + 0.7f * MathF.Sin(t * 1.3f + q.Phase * 7))), (0.8f + q.Size) * k * p.Z);
        }
        foreach (var (i, j, bow, c) in _web)
        {
            Vector3 a = _starScr[i], b = _starScr[j];
            if (!(a.Z + b.Z > 0)) continue;
            var col = c * (e * grow);
            if (bow == 0) { s.Line(a.X, a.Y, b.X, b.Y, col, 0.35f * MathF.Max(1, k * 0.8f)); continue; }
            Vector2 p = new(a.X, a.Y), q = new(b.X, b.Y), n = new Vector2(p.Y - q.Y, q.X - p.X) * bow * 3;
            s.Curve(p, Vector2.Lerp(p, q, 0.3f) + n, Vector2.Lerp(p, q, 0.7f) + n, q, col, col, 0.35f * MathF.Max(1, k * 0.8f), 14);
        }
    }

    private void Route(Surface s, in Cam cam, float k, float grow)
    {
        for (int b = 0; b < _branches; b++)
        {
            Vector3 last = default; float lastL = 0;
            int from = b == 0 ? 0 : Step + PerCard, to = b == 0 ? RouteN : 4 * Step + 1; // both ways share the first and the last cards
            for (int i = from; i < to; i++)
            {
                var w = _route[b][i];
                if (!cam.Project(Wall(w.X, w.Y, 0.03f), out var p)) { lastL = -1; continue; }
                float back = _head - i, l = grow * _on * (0.30f + (back >= 0 ? 1.5f * MathF.Exp(-back / 34) : 0));
                if (i > from && lastL >= 0)
                {
                    s.Line(last.X, last.Y, p.X, p.Y, Pink * (0.55f * lastL), Pink * (0.55f * l), 3.4f * k);
                    s.Line(last.X, last.Y, p.X, p.Y, Vector4.Lerp(Pink, Hot, 0.35f) * (1.7f * lastL), Vector4.Lerp(Pink, Hot, 0.35f) * (1.7f * l), 0.9f * k);
                }
                (last, lastL) = (p, l);
            }
            if (b == 1 && _head < Step + PerCard) continue;
            var h = At(b, _head);
            if (!cam.Project(Wall(h.X, h.Y, 0.04f), out var c)) continue;
            float e = _on * grow * (b == 0 ? 1 : 0.7f);
            s.Dot(c.X, c.Y, Pink * (0.40f * e), 34 * k); s.Dot(c.X, c.Y, Pink * (2.2f * e), 13 * k); s.Dot(c.X, c.Y, Hot * (4 * e), 6.5f * k);
            if (_ring < 1.4f) s.Ring(c.X, c.Y, (10 + 85 * _ring) * k, Pink * (0.9f * (1 - _ring / 1.4f)), 0.8f * k, 0.9f);
        }
        for (int i = 0; i < _beads; i++)
        {
            if (_bead[i].Branch >= _branches) continue;
            var w = At(_bead[i].Branch, _bead[i].I);
            if (!cam.Project(Wall(w.X, w.Y, 0.05f), out var p)) continue;
            s.Dot(p.X, p.Y, Hot * 3.2f, 3.0f * k * p.Z); s.Dot(p.X, p.Y, Pink * 0.6f, 8 * k);
        }
        if (_branches > 0 && _flash > 0.02f && cam.Project(Wall(At(0, RouteN).X - CardW, At(0, RouteN).Y, 0.04f), out var o)) s.Dot(o.X, o.Y, Hot * (2.5f * _flash), 9 * k);
    }
}
