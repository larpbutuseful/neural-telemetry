using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A chain of command: the loaded model, three routers (memory and GPU) and a swarm of tiny agents. Every token lights one agent, which drops one line into the collector.</summary>
public sealed class SwarmScene : Scene
{
    public override string Legend => "1 TEAL LINE = 1 TOKEN  //  MORE RAYS = MORE LOAD  //  MORE RED AGENTS = MORE GPU LOAD";

    private const int MaxAgents = 620, RayN = 420, StaticN = 330, MaxJobs = 420, Slots = 80, Strands = 15, MaxTags = 10;
    private static readonly Vector4 Red = Surface.Rgb(0xFF1F4B), Rose = Surface.Rgb(0xFF5C7C), White = Surface.Rgb(0xF4ECEE), Grey = Surface.Rgb(0x8C8589), Teal = Surface.Rgb(0x43E0D0);

    // the creatures: body rows, then two versions of the legs (walk cycle)
    private static readonly string[][] Art =
    {
        new[] { "...###...", ".#######.", ".#.....#.", ".#.###.#.", ".#######.", "..#...#..", ".##...##.", "...#.#...", "..##.##.." },
        new[] { "....#....", "..##.##..", ".##.#.##.", "..##.##..", "....#....", "#.......#", "##.....##", ".#.....#.", ".##...##." },
        new[] { "..#####..", ".#.....#.", ".#.###.#.", ".#.....#.", "..#####..", "..#.#.#..", ".#..#..#.", "..#.#.#..", "...#.#..." },
        new[] { "......#......", "......#......", "..#########..", ".##.......##.", ".##.#####.##.", ".##.#####.##.", ".##.......##.", "..#########..", "....#####....", "..##.###.##..", "..#..###..#..", "..#.......#..", ".##.......##.", "...#.....#...", "...##...##..." }, // the big one
    };
    private static readonly Vector2[][] Cells = Art.SelectMany(a => new[] { a[..^4].Concat(a[^4..^2]), a[..^4].Concat(a[^2..]) })
        .Select(rows => rows.SelectMany((r, y) => r.Select((c, x) => (c, x, y))).Where(q => q.c == '#').Select(q => new Vector2(q.x - rows.First().Length / 2f, q.y - rows.Count())).ToArray()).ToArray();
    // where on the disc the named agents stand (angle, radius)
    private static readonly Vector2[] TagAt = { new(2.62f, 0.95f), new(0.52f, 0.95f), new(3.30f, 0.93f), new(-0.16f, 0.93f), new(2.05f, 0.80f), new(1.09f, 0.80f), new(3.75f, 0.62f), new(-0.61f, 0.62f), new(2.75f, 0.52f), new(0.39f, 0.52f) };

    private struct Agent { public float R, A, Phase, Rank, Lit, Teal, Hop, HopV, X, Y, Size; public int Kind; public bool Pale; }
    private struct Ray { public int To; public float U, Life; }
    private struct Job { public int Agent, Slot, Router; public float T; }

    private readonly Agent[] _a = new Agent[MaxAgents];
    private readonly int[] _order = new int[MaxAgents], _tagAgent = new int[MaxTags];
    private readonly float[] _depth = new float[MaxAgents], _slot = new float[Slots], _load = new float[3];
    private readonly Ray[] _ray = new Ray[RayN];
    private readonly Job[] _job = new Job[MaxJobs];
    private readonly Vector2[] _hub = new Vector2[3];
    private int _n = MaxAgents, _jobN, _next;
    private float _cell = 1.4f, _flow, _hero;

    public SwarmScene()
    {
        for (int i = 0; i < MaxAgents; i++) _a[i] = new Agent { Phase = R01() * MathF.Tau, Rank = R01(), Kind = Rng.Next(Art.Length - 1), Pale = R01() < 0.46f };
        for (int i = 0; i < RayN; i++) _ray[i] = new Ray { U = R01(), Life = 0.8f + 1.6f * R01() };
    }

    public override void Resize(Surface s)
    {
        float area = MathF.PI * 0.43f * s.W * 0.205f * MathF.Min(s.H, s.W * 1.1f);
        _n = Math.Clamp((int)(area / 370), 170, MaxAgents);
        _cell = Math.Clamp(MathF.Sqrt(area / _n) * 0.062f, 0.7f, 2.6f);
        for (int i = 0; i < _n; i++) // sunflower spacing: even, never on a visible grid; the middle stays free for the big one
        {
            _a[i].R = MathF.Sqrt(0.018f + 0.982f * (i + 0.5f) / _n) * (1 + 0.012f * R11());
            _a[i].A = i * 2.39996f + 0.05f * R11();
        }
        for (int i = 0; i < RayN; i++) _ray[i].To = Rng.Next(_n);
        _jobN = 0;
        for (int t = 0; t < MaxTags; t++)
        {
            var at = Polar(TagAt[t].X, TagAt[t].Y);
            _tagAgent[t] = Enumerable.Range(0, _n).MinBy(i => Vector2.DistanceSquared(Polar(_a[i].A, _a[i].R), at));
        }
    }

    private static Vector2 Polar(float a, float r) => new(MathF.Cos(a) * r, MathF.Sin(a) * r);

    public override void Draw(Surface s, in Frame f)
    {
        float k = s.K, W = s.W, H = s.H, dt = f.Dt, t = (float)f.T, thin = 0.42f * MathF.Max(1, k * 0.7f);
        float g0 = Smooth(0, 0.6f, f.Age), g1 = Smooth(0.35f, 1.0f, f.Age), g2 = Smooth(0.6f, 1.6f, f.Age);
        bool card = f.VramTotalGb >= 1; // without a graphics card the CPU does the work
        _load[0] = card ? f.Vram : f.Cpu; _load[1] = f.Gpu; _load[2] = f.Ram;
        float busy = f.Phase == GenPhase.Idle ? 0 : 1;
        _flow += dt * (0.35f + (f.Phase == GenPhase.Prefill ? 2.4f : busy * 1.3f));
        _hero *= MathF.Exp(-dt * 5);

        // layout
        float cx = W * 0.5f, boxH = 35 + 2 * k, topY = H * 0.035f + 2, rowY = MathF.Max(H * 0.225f, topY + boxH + 16), hubY = rowY + boxH + H * 0.028f;
        float gap = MathF.Max(W * 0.215f, 112), dy = H * 0.625f, rx = W * 0.43f * f.Zoom, ry = MathF.Min(H, W * 1.1f) * Math.Clamp(0.205f + 0.12f * f.Pitch, 0.07f, 0.27f) * f.Zoom, barY = H * 0.905f, barW = MathF.Min(W * 0.40f, H);
        for (int r = 0; r < 3; r++) _hub[r] = new Vector2(cx + (r - 1) * gap, hubY);

        Place(f, cx, dy, rx, ry, t);
        Floor(s, cx, dy, rx, ry, k, g2);
        Tokens(f);

        // fine rays: a dim fixed fan, and live ones whose number follows the load of the router
        for (int i = 0; i < StaticN; i++)
        {
            ref var a = ref _a[(int)((i * 0.61803f % 1) * _n)];
            var h = _hub[i % 3];
            s.Line(h.X, h.Y, h.X + (a.X - h.X) * g2, h.Y + (a.Y - h.Y) * g2, Red * (0.065f * g2), Red * 0.012f, thin * 0.8f);
        }
        for (int i = 0; i < RayN; i++)
        {
            ref var q = ref _ray[i];
            int r = i % 3;
            if ((q.U += dt / q.Life * (1 + 0.8f * busy)) >= 1) { q.U = 0; q.To = Rng.Next(_n); }
            if (i / 3 >= RayN / 3 * (0.07f + 0.75f * _load[r])) continue;
            ref var a = ref _a[q.To];
            var h = _hub[r];
            float e = MathF.Sin(q.U * MathF.PI), far = 0.5f + 0.5f * a.Size;
            s.Line(h.X, h.Y, h.X + (a.X - h.X) * g2, h.Y + (a.Y - a.Size * 4 * _cell - h.Y) * g2, Red * (0.27f * e * g2), Red * (0.12f * e * far), thin);
            float u = q.U * q.U * 1.1f;
            if (u < 1) s.Dot(h.X + (a.X - h.X) * u, h.Y + (a.Y - h.Y) * u, White * (1.5f * e * g2), 1.15f * k);
            if (u > 0.85f) a.Lit = MathF.Max(a.Lit, 0.35f * e);
        }

        DrawAgents(s, f, k, g2, t);
        Collector(s, f, cx, barY, barW, k, g2);
        Cables(s, f, cx, topY + boxH, rowY, k, g0, g1, t, busy);

        // routing rail under the routers
        float rail = gap * 1.42f * g1;
        s.Line(cx - rail, hubY, cx, hubY, default, Red * 0.4f, 0.5f * k); s.Line(cx, hubY, cx + rail, hubY, Red * 0.4f, default, 0.5f * k);
        for (int i = 0; i < 22; i++)
        {
            float u = (i / 22f + _flow * 0.05f) % 1, x = cx + (u * 2 - 1) * rail;
            s.Rect(x, hubY - k, 3 * k, 2 * k, Red * (1.3f * MathF.Sin(u * MathF.PI)));
        }
        for (int r = 0; r < 3; r++) { s.Dot(_hub[r].X, hubY, White * (1.8f * g1), 2.6f * k); s.Dot(_hub[r].X, hubY, Red * ((0.10f + 0.22f * _load[r]) * g1), 15 * k); }

        Nodes(s, f, cx, topY, rowY, boxH, gap, k, g0, g1, card);
        if (g2 > 0.9f && W >= 420) Tags(s, f, k);
    }

    /// <summary>Agents jitter, hop and are projected onto a tilted disc.</summary>
    private void Place(in Frame f, float cx, float cy, float rx, float ry, float t)
    {
        float turn = f.Yaw + 0.05f * MathF.Sin(t * 0.21f), fade = MathF.Exp(-f.Dt * 2.6f), hops = (0.10f + 0.5f * f.Gpu) * f.Dt;
        for (int i = 0; i < _n; i++)
        {
            ref var a = ref _a[i];
            a.Lit *= fade; a.Teal *= fade;
            if (a.Hop <= 0 && R01() < hops) a.HopV = 26 + 20 * R01();
            a.HopV -= 150 * f.Dt; a.Hop = MathF.Max(0, a.Hop + a.HopV * f.Dt);
            if (a.Hop <= 0) a.HopV = 0;
            float w = a.A + turn, near = MathF.Sin(w) * a.R;
            a.Size = 1 + 0.36f * near;
            a.X = cx + MathF.Cos(w) * a.R * rx * (0.94f + 0.08f * near) + MathF.Sin(t * 1.7f + a.Phase) * 1.3f * _cell;
            a.Y = cy + near * ry + MathF.Sin(t * 1.3f + a.Phase * 3) * 0.7f * _cell;
            _depth[i] = near; _order[i] = i;
        }
        Array.Sort(_depth, _order, 0, _n); // far to near: nearer agents cover what is behind them
    }

    private void Floor(Surface s, float cx, float cy, float rx, float ry, float k, float grow)
    {
        for (int i = 1; i <= 6; i++) s.Ring(cx, cy, rx * i / 6f * grow, Red * (i == 6 ? 0.10f : 0.045f), 0.45f * k, ry / rx);
        for (int i = 0; i < 24; i++)
        {
            var d = Polar(i * MathF.Tau / 24, 1);
            s.Line(cx + d.X * rx * 0.17f, cy + d.Y * ry * 0.17f, cx + d.X * rx * grow, cy + d.Y * ry * grow, Red * 0.02f, Red * 0.07f, 0.45f * k);
        }
    }

    private void Tokens(in Frame f)
    {
        for (int i = 0; i < f.Tokens && _jobN < MaxJobs; i++) // staggered, so that a batch of tokens does not fall as one block
        {
            _job[_jobN++] = new Job { Agent = Rng.Next(_n), Slot = _next, Router = Rng.Next(3), T = -0.12f * i / f.Tokens };
            _next = (_next + 1) % Slots;
        }
        for (int i = 0; i < Slots; i++) _slot[i] *= MathF.Exp(-f.Dt * 0.55f);
        for (int i = 0; i < _jobN;)
        {
            ref var j = ref _job[i];
            float was = j.T;
            j.T += f.Dt;
            if (was < 0.28f && j.T >= 0.28f) { ref var a = ref _a[j.Agent]; a.Lit = 1; a.Teal = 1; a.HopV = 62; _hero = MathF.Min(1, _hero + 0.35f); }
            if (j.T < 1.15f) { i++; continue; }
            _slot[j.Slot] = 1;
            _job[i] = _job[--_jobN];
        }
    }

    private void DrawAgents(Surface s, in Frame f, float k, float grow, float t)
    {
        for (int o = 0; o < _n; o++)
        {
            ref var a = ref _a[_order[o]];
            float inn = Math.Clamp(grow * 1.6f - a.R * 0.6f, 0, 1);
            if (inn <= 0) continue;
            float red = Smooth(-0.04f, 0.04f, 0.10f + 0.55f * f.Gpu - a.Rank), z = 0.38f + 0.62f * Math.Clamp((a.Size - 0.64f) / 0.6f, 0, 1);
            var c = Vector4.Lerp(a.Pale ? White * 0.62f : Grey * 0.24f, Red * 0.95f, red);
            c = Vector4.Lerp(c, Teal * 1.5f, a.Teal) * (z * inn * (1 + 0.9f * a.Lit));
            Creature(s, a.Kind * 2 + (MathF.Sin(t * (4 + 5 * f.Gpu) + a.Phase) > 0 ? 1 : 0), a.X, a.Y - a.Hop * k * 0.55f, _cell * a.Size, c);
            if (a.Lit > 0.45f) s.Dot(a.X, a.Y - 3 * _cell, Vector4.Lerp(Red, Teal, a.Teal) * (0.35f * a.Lit), 15 * _cell);
            if (_depth[o] < 0 && (o == _n - 1 || _depth[o + 1] >= 0)) Hero(s, f, k, grow, t); // the big one stands in the centre of the disc
        }
    }

    private static void Creature(Surface s, int sprite, float x, float y, float cell, Vector4 c)
    {
        float wide = sprite < 6 ? 9.4f : 13.4f;
        s.Shade(x - wide / 2 * cell, y - (wide - 2) * cell, wide * cell, (wide - 1.6f) * cell, 0.2f);
        int sub = Math.Clamp((int)MathF.Ceiling(cell * 1.05f), 1, 8);
        float step = cell / sub;
        c *= step * step;
        foreach (var p in Cells[sprite])
            for (int j = 0; j < sub; j++)
                for (int i = 0; i < sub; i++) s.Splat(x + p.X * cell + (i + 0.5f) * step, y + p.Y * cell + (j + 0.5f) * step, c);
    }

    private void Hero(Surface s, in Frame f, float k, float grow, float t)
    {
        if (f.Data.Model.Length == 0) return;
        float x = s.W * 0.5f, y = s.H * 0.645f - MathF.Abs(MathF.Sin(t * 2.2f)) * (1.5f + 3 * f.Gpu) * k;
        s.Dot(x, y - 8 * k, Red * ((0.10f + 0.14f * _hero) * grow), 40 * k);
        Creature(s, MathF.Sin(t * 5) > 0 ? 7 : 6, x, y, 2.1f * k * grow, Red * (1.1f + 0.7f * _hero));
    }

    /// <summary>Tokens on their way: ray to the agent, then a teal line from the agent into its slot of the collector.</summary>
    private void Collector(Surface s, in Frame f, float cx, float y, float w, float k, float grow)
    {
        float x0 = cx - w / 2, h = 3.5f * k + 2, sw = w / Slots;
        for (int i = 0; i < _jobN; i++)
        {
            ref var j = ref _job[i];
            ref var a = ref _a[j.Agent];
            if (j.T < 0) continue;
            var hub = _hub[j.Router];
            float ay = a.Y - 4 * _cell;
            if (j.T < 0.5f)
            {
                float u = MathF.Min(1, j.T / 0.28f), e = 1 - Smooth(0.28f, 0.5f, j.T);
                float px = hub.X + (a.X - hub.X) * u, py = hub.Y + (ay - hub.Y) * u;
                s.Line(hub.X, hub.Y, px, py, Red * (0.5f * e), Rose * (2.2f * e), 0.6f * k);
                s.Dot(px, py, White * (2.4f * e), 2.2f * k);
            }
            if (j.T > 0.34f)
            {
                float u = (j.T - 0.34f) / 0.81f, head = u * u * 1.0f, tail = MathF.Max(0, head - 0.26f);
                float bx = x0 + (j.Slot + 0.5f) * sw, dx = bx - a.X, dY = y - a.Y;
                s.Line(a.X, a.Y, a.X + dx * head, a.Y + dY * head, Teal * 0.04f, Teal * 0.10f, 0.5f * k);
                s.Line(a.X + dx * tail, a.Y + dY * tail, a.X + dx * head, a.Y + dY * head, Teal * 0.25f, Teal * 1.7f, 0.65f * k);
                s.Dot(a.X + dx * head, a.Y + dY * head, Teal * 1.6f, 1.7f * k);
            }
        }
        s.Shade(x0, y, w, h, 0.2f);
        s.Box(x0, y, w * grow, h, Teal * 0.32f, 0.5f * MathF.Max(1, k * 0.7f));
        for (int i = 0; i < Slots; i++)
            if (_slot[i] > 0.03f) s.Rect(x0 + i * sw + 0.5f, y + 1.5f, MathF.Max(1, sw - 1), h - 2, Teal * (0.6f * _slot[i] * _slot[i]));
        s.Rect(x0 + _next * sw, y - 1.5f * k, MathF.Max(1.5f, 1.1f * k), h + 3 * k, White * (1.4f * grow));
        for (int i = 0; i <= 16; i++) s.Line(x0 + w * i / 16, y + h + 2, x0 + w * i / 16, y + h + (i % 4 == 0 ? 6 : 4) * k * 0.8f, Teal * (0.28f * grow), 0.5f);
        if (f.TotalTokens > 0 && s.W >= 420) s.Label(x0 + w + 8, y + h / 2 - 7, Fmt.Num(f.TotalTokens, 0) + " TOKENS", Teal, LabelKind.Dim);
    }

    /// <summary>Thick braided cables: strands twist around a common curve, the ones in front are brighter.</summary>
    private void Cables(Surface s, in Frame f, float cx, float y0, float y1, float k, float g0, float g1, float t, float busy)
    {
        const int Seg = 26;
        for (int r = 0; r < 3; r++)
        {
            Vector2 p0 = new(cx, y0), p3 = new(_hub[r].X, y1), p1 = new(cx + (p3.X - cx) * 0.16f, y0 + (y1 - y0) * 0.95f), p2 = new(cx + (p3.X - cx) * 0.93f, y0 + (y1 - y0) * 0.12f);
            float power = (0.13f + 0.20f * _load[r] + 0.14f * busy) * g0;
            for (int n = 0; n < Strands; n++)
            {
                float ph = n * MathF.Tau / Strands * 3, amp = (1.5f + 4.6f * ((n * 0.618f) % 1)) * k;
                Vector2 last = default; Vector4 lc = default;
                for (int i = 0; i <= Seg; i++)
                {
                    float u = i / (float)Seg * g1;
                    var p = Surface.Bezier(p0, p1, p2, p3, u);
                    var d = Surface.Bezier(p0, p1, p2, p3, u + 0.01f) - p;
                    d = d.LengthSquared() > 1e-6f ? Vector2.Normalize(d) : new Vector2(0, 1);
                    float w = u * (7 + n % 3) + ph + t * 0.6f;
                    p += new Vector2(-d.Y, d.X) * (MathF.Sin(w) * amp * (0.45f + 0.75f * MathF.Sin(u * MathF.PI)));
                    float pulse = MathF.Max(0, MathF.Sin((u * 2.2f - _flow * 0.8f + n * 0.03f) * MathF.Tau));
                    var c = Vector4.Lerp(Red, Rose, pulse * 0.5f) * (power * (0.26f + 0.25f * MathF.Cos(w) + 0.8f * pulse * pulse * pulse));
                    if (i > 0) s.Line(last.X, last.Y, p.X, p.Y, lc, c, 0.42f * MathF.Max(1, k));
                    last = p; lc = c;
                }
            }
        }
    }

    private void Nodes(Surface s, in Frame f, float cx, float topY, float rowY, float boxH, float gap, float k, float g0, float g1, bool card)
    {
        var d = f.Data;
        string name = d.Model.Length > 0 ? Short(d.Model, 34) : "";
        string state = f.Phase switch { GenPhase.Prefill => "READING PROMPT", GenPhase.Write => Fmt.Num(f.Tps, 1) + " TOK/S", _ => "IN MEMORY" };
        if (d.Params.Length > 0) state = d.Params + " " + d.Quant + "  " + state;
        Node(s, cx, topY, MathF.Max(150, MathF.Max(name.Length, state.Length) * 6.2f + 34), boxH, name, name.Length > 0 ? state : "", 1, k, g0);
        for (int r = 0; r < 3; r++)
        {
            var (n, v) = r switch
            {
                0 when card => ("VRAM", Fmt.Num(f.VramGb, 1) + "/" + Fmt.Num(f.VramTotalGb, 1) + " GB"),
                0 when f.RamTotalGb > 0 => ("CPU", Fmt.Num(f.Cpu * 100, 0) + "%"),
                1 when f.HasGpu => ("GPU", Fmt.Num(f.Gpu * 100, 0) + "%"),
                2 when f.RamTotalGb > 0 => ("RAM", Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 0) + " GB"),
                _ => ("", ""),
            };
            Node(s, cx + (r - 1) * gap, rowY, 104, boxH, n, v, _load[r], k, g1);
        }
    }

    private static void Node(Surface s, float cx, float y, float w, float h, string text, string sub, float load, float k, float grow)
    {
        if (grow <= 0.02f) return;
        w *= grow;
        float x = cx - w / 2, c = 5 * k;
        s.Shade(x, y, w, h, 0.05f);
        s.Rect(x, y, w, h, Red * 0.008f);
        s.Box(x, y, w, h, Red * 0.32f, 0.5f * k);
        foreach (var (ax, ay, sx, sy) in new[] { (x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1) })
        { s.Line(ax, ay, ax + sx * c, ay, Red * 1.1f, 0.7f * k); s.Line(ax, ay, ax, ay + sy * c, Red * 1.1f, 0.7f * k); }
        s.Rect(x + 3, y + h - 2.5f, (w - 6) * Math.Clamp(load, 0, 1), 1.5f, Red * 1.0f);
        if (text.Length == 0 || grow < 0.95f) return;
        s.Label(cx - text.Length * 3.0f - 5, y + 2, text, Rose, LabelKind.Tag);
        if (sub.Length > 0) s.Label(cx - sub.Length * 2.75f - 5, y + 17, sub, White, LabelKind.Dim);
    }

    /// <summary>Real names on some agents: servers, programs that use the GPU, installed models.</summary>
    private void Tags(Surface s, in Frame f, float k)
    {
        int n = 0, max = s.W < 800 ? 6 : MaxTags;
        var d = f.Data;
        foreach (var x in d.Servers) if (n < Math.Min(max, 3)) Tag(s, n++, x, "SERVER", true, k);
        for (int i = 0; i < Math.Max(d.Procs.Count, d.Models.Count); i++)
        {
            if (i < d.Procs.Count && d.Procs[i].VramGb >= 0.05 && n < max) Tag(s, n++, Short(d.Procs[i].Name, 18), "VRAM " + Fmt.Num(d.Procs[i].VramGb, 1) + " GB", false, k);
            if (i < d.Models.Count && !d.Models[i].Active && n < max) Tag(s, n++, Short(d.Models[i].Name, 18), Fmt.Num(d.Models[i].SizeGb, 1) + " GB ON DISK", false, k);
        }
    }

    private void Tag(Surface s, int n, string text, string sub, bool server, float k)
    {
        ref var a = ref _a[_tagAgent[n]];
        float side = a.X < s.W * 0.5f ? -1 : 1, w = MathF.Max(text.Length * 6.2f, sub.Length * 5.6f) + 12, ay = a.Y - 4 * _cell;
        float x = Math.Clamp(a.X + side * 20 * k - (side < 0 ? w : 0), 4, s.W - w - 4), y = MathF.Max(ay - 24 * k, 112);
        var c = server ? Teal : Rose;
        s.Ring(a.X, ay, 7.5f * _cell, c * 0.9f, 0.5f * k);
        s.Line(a.X, ay - 7 * _cell, side < 0 ? x + w : x, y + 14, c * 0.8f, 0.5f * k);
        s.Label(x, y, text, c, LabelKind.Card, sub);
    }
}
