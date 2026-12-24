using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>The instrument deck under the big scene: a low strip of small framed panels, each a live instrument. No mouse input.</summary>
public sealed class DeckScene : Scene
{
    public override string Legend => "1 LIT CELL = 1 TOKEN  //  GLOBES FILL WITH LOAD  //  1 DOT = 1 PAST REQUEST";

    /// <summary>Surface pixels per WPF unit. Labels have a fixed size in WPF units, so the host sets this on scaled displays.</summary>
    public float Dpi { get; init; } = 1;

    private const float Ch = 5.6f, Foot = 15;                               // label character advance, height of the bottom text line
    private const int MaxCells = 4096, Bins = 96, Lat = 9, Lon = 24, TrendN = 160;
    private static readonly Vector4 White = Surface.Rgb(0xF2F2F2), Grey = Surface.Rgb(0x9A9A9A), Coral = Surface.Rgb(0xFF6B4A), Gold = Surface.Rgb(0xFFC04A),
        Violet = Surface.Rgb(0x8B6CFF), Cyan = Surface.Rgb(0x4FD0EE), Green = Surface.Rgb(0x5CE68A);
    private static readonly Vector4[] Tint = { Coral, Violet, Cyan, Gold };
    private static readonly string[] Names = { "TOKEN CELLS", "SPECTRUM", "LATENCY", "LOAD ORBITS", "MEMORY REGISTER", "REQUESTS", "TEMP / POWER", "EXEC STREAM" };
    private static readonly int[] Keep = { 0, 1, 7, 2, 4, 5, 3, 6 };        // which instruments survive when there is room for fewer cells

    /// <summary>Drawing area of one instrument, and its entrance progress.</summary>
    private readonly record struct Cell(float X, float Y, float W, float H, float In);

    private float _u = 1, _clock = -1;                                     // seconds since the running request was first seen, -1 when unknown
    private GenPhase _was;
    // facts derived from StageData when it changes
    private StageData? _data;
    private readonly List<GenRecord> _req = new();                          // newest first, valid ones only
    private readonly float[] _dens = new float[Bins];
    private float _lo, _top = 1, _peak, _ttftMax = 1, _durMax = 1, _tokMax = 1;
    private long _lastId = -1;
    // instruments
    private readonly float[] _cell = new float[MaxCells], _heat = new float[MaxCells], _noise = new float[MaxCells];
    private int _head;
    private bool _seeded;
    private readonly float[] _tpsBar = new float[120], _gpuBar = new float[120], _bell = new float[Bins], _fill = new float[16], _spin = new float[3];
    private readonly Vector3[] _globe = new Vector3[Lat * Lon];
    private readonly float[] _trendA = new float[TrendN], _trendB = new float[TrendN];
    private int _trendI, _trendCount;
    private float _trendWait, _needle, _inner;
    private readonly List<float> _rail = new();
    private readonly List<(string Text, Vector4 C)> _log = new();
    private readonly Queue<(string Text, Vector4 C)> _todo = new();
    private float _typed, _wait, _scroll;
    private int _fact, _mark;

    public DeckScene() { for (int i = 0; i < MaxCells; i++) { _noise[i] = R01(); _cell[i] = -1; } }

    public override void Draw(Surface s, in Frame f)
    {
        _u = Dpi;
        if (!ReferenceEquals(f.Data, _data)) Refresh(f.Data);
        Follow(f);
        float u = _u, m = 4 * u, gap = 6 * u;
        bool two = s.H > 260 * u;
        int cols = Math.Clamp((int)(s.W / (112.5f * u)), 1, two ? 4 : 8), rows = two ? 2 : 1, n = cols * rows, slot = 0;
        float cw = (s.W - 2 * m - (cols - 1) * gap) / cols, ch = (s.H - 2 * m - (rows - 1) * gap) / rows;
        for (int id = 0; id < Names.Length; id++)
        {
            if (Array.IndexOf(Keep, id) >= n) continue;
            float x = m + slot % cols * (cw + gap), y = m + slot / cols * (ch + gap), g = Smooth(slot * 0.09f, slot * 0.09f + 0.8f, f.Age);
            Panel(s, f, id, slot++, x, y, cw, ch, g);
            var c = new Cell(x + 8 * u, y + 21 * u, cw - 16 * u, ch - 27 * u, g);
            if (g <= 0 || c.H < 24 * u) continue;
            switch (id)
            {
                case 0: Tokens(s, f, c); break;
                case 1: Spectrum(s, f, c); break;
                case 2: Latency(s, f, c); break;
                case 3: Orbits(s, f, c); break;
                case 4: Memory(s, f, c); break;
                case 5: Requests(s, f, c); break;
                case 6: Gauge(s, f, c); break;
                default: Exec(s, f, c); break;
            }
        }
        Rail(s, f, m);
    }

    // ---------- shared state ----------
    private void Refresh(StageData d)
    {
        _data = d;
        _req.Clear();
        foreach (var r in d.Recent) if (r.TokPerS > 0 && r.DurationS > 0 && double.IsFinite(r.TokPerS + r.DurationS + r.TtftMs)) _req.Add(r);
        _peak = d.TpsHistory.Length > 0 ? d.TpsHistory.Max() : 0;
        _top = MathF.Max(1, _peak); _lo = _top;
        _ttftMax = _durMax = _tokMax = 1e-3f;
        foreach (var r in _req)
        {
            _top = MathF.Max(_top, (float)r.TokPerS); _lo = MathF.Min(_lo, (float)r.TokPerS);
            _ttftMax = MathF.Max(_ttftMax, (float)r.TtftMs); _durMax = MathF.Max(_durMax, (float)r.DurationS); _tokMax = MathF.Max(_tokMax, r.CompletionTokens);
        }
        _lo *= 0.8f; _ttftMax *= 1.15f; _durMax *= 1.12f;
        // smoothed distribution of the time to first token
        float best = 1e-6f;
        for (int i = 0; i < Bins; i++)
        {
            float sum = 0;
            foreach (var r in _req) if (r.TtftMs > 0) { float z = ((i + 0.5f) / Bins - (float)r.TtftMs / _ttftMax) / 0.045f; sum += MathF.Exp(-0.5f * z * z); }
            best = MathF.Max(best, _dens[i] = sum);
        }
        for (int i = 0; i < Bins; i++) _dens[i] /= best;
        long id = _req.Count > 0 ? _req[0].Id : -1;
        if (_lastId >= 0 && id != _lastId && id >= 0)
        {
            Say("+" + Fmt.Num(_req[0].CompletionTokens, 0) + " tok in " + Fmt.Num(_req[0].DurationS, 1) + " s", Green);
            Say("avg " + Fmt.Num(_req[0].TokPerS, 1) + " tok/s", Green);
            if (_req[0].TtftMs > 0) Say("ttft " + Fmt.Ms(_req[0].TtftMs), Green);
        }
        _lastId = id;
    }

    /// <summary>Follows the running request: its elapsed time and the console lines it causes.</summary>
    private void Follow(in Frame f)
    {
        if (f.Phase == GenPhase.Idle) _clock = -1;
        else if (_was == GenPhase.Idle) _clock = f.Phase == GenPhase.Prefill || f.TotalTokens < 12 ? 0 : -1; // joined half way: the start is unknown
        else if (_clock >= 0) _clock += f.Dt;
        if (f.Phase != GenPhase.Idle && _was == GenPhase.Idle) { _mark = 0; Say(f.PromptTokens > 0 ? "prompt " + Fmt.Num(f.PromptTokens, 0) + " tok" : "reading prompt", Violet); }
        if (f.Phase == GenPhase.Write && f.TotalTokens / 40 > _mark) { _mark = f.TotalTokens / 40; Say("#" + Fmt.Num(f.TotalTokens, 0) + "  " + Fmt.Num(f.Tps, 1) + " tok/s", Gold); }
        _was = f.Phase;
    }

    private void Say(string text, Vector4 c) { if (_todo.Count < 6) _todo.Enqueue((text, c)); }

    private Vector4 Speed(float tps)
    {
        float x = Math.Clamp((tps - _lo) / MathF.Max(0.1f, _top - _lo), 0, 1) * 3;
        return x < 1 ? Vector4.Lerp(Violet, Coral, x) : x < 2 ? Vector4.Lerp(Coral, Gold, x - 1) : Vector4.Lerp(Gold, Cyan, x - 2);
    }

    // ---------- frame and text ----------
    private void Panel(Surface s, in Frame f, int id, int slot, float x, float y, float w, float h, float g)
    {
        if (g <= 0) return;
        float u = _u, t = 7 * u;
        s.Rect(x, y, w * g, h, White * 0.0006f);
        s.Box(x, y, w * g, h, White * 0.035f, 0.5f * u);
        for (int i = 0; i < 4; i++)                                          // corner brackets
        {
            float cx = i % 2 == 0 ? x : x + w * g, cy = i < 2 ? y : y + h, dx = i % 2 == 0 ? t : -t, dy = i < 2 ? t : -t;
            s.Line(cx, cy, cx + dx, cy, White * 0.28f, 0.5f * u); s.Line(cx, cy, cx, cy + dy, White * 0.28f, 0.5f * u);
        }
        for (float d = x + 8 * u; d < x + (w - 8 * u) * g; d += 4 * u) s.Splat(d, y + 18 * u, White * 0.10f);
        bool busy = f.Phase != GenPhase.Idle;
        s.Dot(x + w - 9 * u, y + 10 * u, (f.Phase == GenPhase.Prefill ? Violet : busy ? Gold : Grey) * ((busy ? 1.3f : 0.25f) * (0.7f + 0.3f * MathF.Sin((float)f.T * 5 + slot)) * g), 2.4f * u);
        string name = id == 6 ? (f.HasTemp ? "TEMP / " : "CPU / ") + (f.HasPower ? "POWER" : "RAM") : Names[id];
        int fit = (int)((w - 22 * u) / (Ch * u));                            // narrow cell: shorter separator, then only the first word
        string sep = name.Length + 5 > fit ? " " : " / ";
        if (name.Length + 3 > fit) name = name.Split(' ')[0];
        if (g > 0.5f) Lbl(s, x + 8 * u, y + 4 * u, "0" + (slot + 1) + sep + name, w - 22 * u);
    }

    /// <summary>Dim label cut to <paramref name="maxW"/> pixels. The stage adds 5 px on the left of every label: removed here.</summary>
    private void Lbl(Surface s, float x, float y, string t, float maxW, bool right = false)
    {
        int n = (int)(maxW / (Ch * _u) + 0.01f);
        if (n < 2 || t.Length == 0) return;
        if (t.Length > n) t = t[..(n - 1)] + "…";
        s.Label((right ? x + maxW - t.Length * Ch * _u : x) - 5 * _u, y - _u, t, White, LabelKind.Dim);
    }

    /// <summary>Bottom text line. The right part is dropped when both do not fit.</summary>
    private void Footer(Surface s, in Cell c, string left, string right = "")
    {
        if (c.In < 0.7f) return;
        float y = c.Y + c.H - 11 * _u;
        Lbl(s, c.X, y, left, c.W);
        if ((left.Length + right.Length + 1) * Ch * _u <= c.W) Lbl(s, c.X, y, right, c.W, true);
    }

    // ---------- 01 ----------
    private void Tokens(Surface s, in Frame f, in Cell c)
    {
        float u = _u, h = c.H - Foot * u;
        int nx = Math.Max(1, (int)(c.W / (7 * u))), ny = Math.Max(1, (int)(h / (7 * u)));
        while (nx * ny > MaxCells) ny--;
        int n = nx * ny;
        float px = c.W / nx, py = h / ny;
        if (!_seeded && _req.Count > 0)                                     // start with the tokens of the past requests, oldest first
        {
            _seeded = true;
            int left = n;
            foreach (var r in _req) for (int i = 0; i < r.CompletionTokens && left > 0; i++) _cell[--left] = (float)r.TokPerS;
            _head = 0;
        }
        _head %= n;
        for (int i = 0; i < f.Tokens; i++) { _cell[_head] = (float)f.Tps; _heat[_head] = 1; _head = (_head + 1) % n; }
        float cool = MathF.Exp(-f.Dt * 0.55f), t = (float)f.T, wave = t * 0.22f % 1.5f - 0.25f, scan = t * 0.9f % 1.3f - 0.15f;
        for (int i = 0; i < n; i++)
        {
            int gx = i % nx, gy = i / nx;
            float heat = _heat[i] *= cool, z = _noise[i], fx = (gx + 0.5f) / nx, fy = (gy + 0.5f) / ny, d = (fx * 0.8f + fy * 0.2f - wave) * 7;
            var col = White * 0.012f;
            if (_cell[i] >= 0)
            {
                float old = 0.02f + 0.16f * z * z;
                col = Vector4.Lerp(White * (old * 0.6f), Speed(_cell[i]), z > 0.6f || heat > 0.02f ? 1 : 0) * (z > 0.6f || heat > 0.02f ? old + 0.55f * heat : 1);
                col *= 1 + 1.1f * MathF.Exp(-d * d);
            }
            if (f.Phase == GenPhase.Prefill) { d = (fx - scan) * 6; col += Violet * (0.45f * MathF.Exp(-d * d)); }
            float hot = heat * heat; hot *= hot; hot *= hot;
            s.Rect(c.X + gx * px, c.Y + gy * py, px - 2 * u, py - 2 * u, (col + White * (1.1f * hot)) * c.In);
        }
        float hx = c.X + _head % nx * px, hy = c.Y + _head / nx * py;
        s.Box(hx - u, hy - u, px, py, White * (0.45f + 0.3f * MathF.Sin(t * 4)), 0.5f * u);
        if (f.Phase == GenPhase.Write) Footer(s, c, Fmt.Num(f.TotalTokens, 0) + " tok", Fmt.Num(f.Tps, 1) + " tok/s");
        else if (f.Phase == GenPhase.Prefill && f.PromptTokens > 0) Footer(s, c, "reading " + Fmt.Num(f.PromptTokens, 0) + " tok");
        else if (_req.Count > 0) Footer(s, c, "last " + Fmt.Num(_req[0].CompletionTokens, 0) + " tok", Fmt.Num(_req[0].TokPerS, 1) + " tok/s");
    }

    // ---------- 02 ----------
    private void Spectrum(Surface s, in Frame f, in Cell c)
    {
        float u = _u, h = c.H - Foot * u, mid = c.Y + h * 0.62f, up = h * 0.60f, down = h * 0.36f, ease = 1 - MathF.Exp(-f.Dt * 5), t = (float)f.T;
        var (tps, gpu) = (f.Data.TpsHistory, f.Data.GpuHistory);
        int n = Math.Clamp((int)(c.W / (3 * u)), 1, 120);
        float p = c.W / n, head = t * 0.11f % 1.15f, top = MathF.Max(1, _peak);
        for (int i = 0; i < n; i++)
        {
            float a = 0, b = 0;
            for (int j = i * 120 / n; j < (i + 1) * 120 / n; j++) { if (j < tps.Length) a = MathF.Max(a, tps[j]); if (j < gpu.Length) b = MathF.Max(b, gpu[j]); }
            a = _tpsBar[i] += (a / top - _tpsBar[i]) * ease; b = _gpuBar[i] += (b / 100 - _gpuBar[i]) * ease;
            float x = c.X + i * p, w = MathF.Max(1, p - 1.2f * u), d = head - (i + 0.5f) / n, lit = d is > 0 and < 0.25f ? 1 - d * 4 : 0;
            a = Math.Clamp(a, 0, 1) * up * c.In; b = Math.Clamp(b, 0, 1) * down * c.In;
            var ca = Vector4.Lerp(i > n * 0.9f ? Coral : Grey * 0.55f, Gold, lit * 0.9f) * (0.32f + 0.7f * lit);
            s.Rect(x, mid - a, w, a, ca);
            if (a > 2 * u) s.Rect(x, mid - a, w, 1.2f * u, White * (0.35f + 0.8f * lit));
            s.Rect(x, mid + 3 * u, w, b, Violet * (0.20f + 0.55f * lit));
            if (b > 2 * u) s.Rect(x, mid + 2 * u + b, w, 1.2f * u, Violet * (0.8f + lit));
        }
        for (float y = mid - 4 * u; y > c.Y; y -= 4 * u) s.Shade(c.X, y, c.W, u, 0.25f);     // cut the bars into LED segments
        for (float y = mid + 6 * u; y < mid + down; y += 4 * u) s.Shade(c.X, y, c.W, u, 0.25f);
        s.Line(c.X, mid + 1.5f * u, c.X + c.W * c.In, mid + 1.5f * u, White * 0.25f, 0.5f * u);
        if (head < 1)
        {
            float x = c.X + head * c.W;
            s.Line(x, c.Y, x, c.Y + h, White * 0.9f, 0.5f * u);
            s.Dot(x, mid + 1.5f * u, White * 1.5f, 3 * u);
        }
        Footer(s, c, _peak > 0 ? "peak " + Fmt.Num(_peak, 1) + " tok/s" : f.HasGpu ? "GPU " + Fmt.Num(f.Gpu * 100, 0) + "%" : "", "60 s");
    }

    // ---------- 03 ----------
    private void Latency(Surface s, in Frame f, in Cell c)
    {
        float u = _u, h = c.H - Foot * u, bas = c.Y + h * 0.64f, up = h * 0.62f, ease = 1 - MathF.Exp(-f.Dt * 4), t = (float)f.T;
        int n = Math.Clamp((int)(c.W / (3 * u)), 1, Bins);
        float p = c.W / n;
        bool any = _req.Count > 0 && _req[0].TtftMs > 0;
        float last = any ? (float)_req[0].TtftMs / _ttftMax : -1, live = f.Phase == GenPhase.Prefill && _clock >= 0 && any ? MathF.Min(1, _clock * 1000 / _ttftMax) : -1;
        for (int i = 0; i < n; i++)
        {
            float to = any ? _dens[i * Bins / n] : 0, fx = (i + 0.5f) / n, near = MathF.Abs(fx - last) * n;
            to = _bell[i] += (to - _bell[i]) * ease;
            float a = MathF.Max(u, to * up * c.In), sh = 0.8f + 0.2f * MathF.Sin(i * 0.5f - t * 2.4f), x = c.X + i * p, w = MathF.Max(1, p - 1.2f * u);
            var col = near < 0.8f ? Coral * 1.1f : live > fx ? Violet * 0.6f : White * (0.07f + 0.30f * to);
            s.Rect(x, bas - a, w, a, col * sh);
            s.Rect(x, bas - a, w, u, White * (0.3f + 0.5f * to));
        }
        s.Line(c.X, bas + 1.5f * u, c.X + c.W * c.In, bas + 1.5f * u, White * 0.25f, 0.5f * u);
        // one dot per request, newest in the top row
        float y0 = bas + 6 * u, sh2 = c.Y + h - y0 - 2 * u;
        for (int i = _req.Count - 1; i >= 0; i--)
        {
            if (_req[i].TtftMs <= 0) continue;
            float x = c.X + (float)_req[i].TtftMs / _ttftMax * c.W, y = y0 + sh2 * i / MathF.Max(1, _req.Count - 1), l = 1 - 0.8f * i / _req.Count;
            if (i > 0) s.Rect(x - u, y - u, 2 * u, 2 * u, White * (0.65f * l * c.In));
            else { s.Line(x, c.Y, x, y, Coral * 0.7f, 0.5f * u); s.Dot(x, y, Coral * 2.2f, 3.4f * u); }
        }
        if (live >= 0) { float x = c.X + live * c.W; s.Line(x, c.Y, x, c.Y + h, Violet * 1.8f, 0.6f * u); s.Dot(x, bas, White * 1.6f, 3.5f * u); }
        if (any) Footer(s, c, "last " + Fmt.Ms(_req[0].TtftMs), "max " + Fmt.Ms(_ttftMax / 1.15f));
        else Footer(s, c, "no requests yet");
    }

    // ---------- 04 ----------
    private void Orbits(Surface s, in Frame f, in Cell c)
    {
        float u = _u, lh = 13 * u;
        Span<(string Name, float Load, Vector4 C)> it = [("GPU", f.Gpu, Coral), ("VRAM", f.Vram, Violet), ("CPU", f.Cpu, Cyan)];
        if (!f.HasGpu) it[0] = ("RAM", f.Ram, Gold);
        if (!(f.VramTotalGb > 0)) it[1] = f.HasGpu ? ("RAM", f.Ram, Gold) : it[2];
        int n = !f.HasGpu && !(f.VramTotalGb > 0) ? 2 : 3;
        if (c.W > c.H * 1.7f || n == 2)                                      // wide cell: side by side
        {
            float w = c.W / n, r = MathF.Min(w * 0.36f, (c.H - lh) * 0.44f);
            for (int i = 0; i < n; i++) Globe(s, f, i, c.X + w * (i + 0.5f), c.Y + (c.H - lh) * 0.5f, r, it[i].Load, it[i].C, c.In, it[i].Name, c.X + w * i, w);
            return;
        }
        float r1 = MathF.Min(c.W * 0.30f, (c.H - lh) * 0.27f), r2 = MathF.Min(c.W * 0.19f, (c.H - lh) * 0.18f), y2 = c.Y + c.H - lh - r2 - 2 * u;
        Globe(s, f, 0, c.X + c.W * 0.5f, c.Y + r1 + (c.H - lh - 2 * r1 - 2 * r2) * 0.35f, r1, it[0].Load, it[0].C, c.In, "", 0, 0);
        if (c.In > 0.7f) Lbl(s, c.X, c.Y, it[0].Name, c.W);
        if (c.In > 0.7f) Lbl(s, c.X, c.Y, Fmt.Num(it[0].Load * 100, 0) + "%", c.W, true);
        for (int i = 1; i < 3; i++) Globe(s, f, i, c.X + c.W * (i * 0.5f - 0.25f), y2, r2, it[i].Load, it[i].C, c.In, it[i].Name, c.X + c.W * 0.5f * (i - 1), c.W * 0.5f);
    }

    /// <summary>Wire globe lit from the bottom up. On a sphere the area below a height is proportional to it, so the lit area is exactly the load.</summary>
    private void Globe(Surface s, in Frame f, int i, float cx, float cy, float r, float load, Vector4 col, float g, string name, float lx, float lw)
    {
        float u = _u, spin = _spin[i] += f.Dt * (0.25f + 1.6f * load), level = 2 * load - 1;
        var (sp, cp) = MathF.SinCos(0.42f);
        r *= g;
        Vector3 At(float y, float a)
        {
            float q = MathF.Sqrt(MathF.Max(0, 1 - y * y)), x = q * MathF.Sin(a), z = q * MathF.Cos(a);
            return new Vector3(cx + x * r, cy - (y * cp - z * sp) * r, (z * cp + y * sp) * 0.5f + 0.5f);
        }
        for (int j = 0; j < Lat; j++) for (int k = 0; k < Lon; k++) _globe[j * Lon + k] = At(MathF.Sin((j + 1f) / (Lat + 1) * MathF.PI - MathF.PI / 2), spin + k * MathF.Tau / Lon);
        for (int j = 0; j < Lat; j++)
        {
            float y = MathF.Sin((j + 1f) / (Lat + 1) * MathF.PI - MathF.PI / 2);
            var c = y < level ? col * 0.62f : White * 0.055f;
            for (int k = 0; k < Lon; k++)
            {
                var a = _globe[j * Lon + k]; var b = _globe[j * Lon + (k + 1) % Lon];
                s.Line(a.X, a.Y, b.X, b.Y, c * (0.12f + a.Z * a.Z), 0.42f * u);
                if (j + 1 < Lat && k % 2 == 0) { b = _globe[(j + 1) * Lon + k]; s.Line(a.X, a.Y, b.X, b.Y, c * (0.12f + a.Z * a.Z), 0.42f * u); }
                if (y < level && a.Z > 0.5f) s.Splat(a.X, a.Y, col * (1.5f * a.Z));
            }
        }
        var o = At(level, 0);
        for (int k = 1; k <= 30; k++) { var b = At(level, k * MathF.Tau / 30); s.Line(o.X, o.Y, b.X, b.Y, Vector4.Lerp(col, White, 0.5f) * (0.15f + 1.1f * b.Z), 0.5f * u); o = b; }
        // satellite on a tilted orbit, faster with load
        for (int k = 0; k < 34; k++)
        {
            var (sa, ca) = MathF.SinCos(spin * 1.7f - k * 0.075f);
            float x = cx + (ca * 0.97f - sa * 0.10f) * r * 1.3f, y = cy + (sa * 0.30f + ca * 0.24f) * r * 1.3f;
            if (k == 0) s.Dot(x, y, White * 1.8f, 2.6f * u); else s.Splat(x, y, col * (1.1f * (1 - k / 34f)));
        }
        if (name.Length == 0 || g < 0.7f) return;
        string t = name + " " + Fmt.Num(load * 100, 0) + "%";
        Lbl(s, lx + MathF.Max(0, (lw - t.Length * Ch * u) / 2), cy + r + 4 * u, t, lw);
    }

    // ---------- 05 ----------
    private void Memory(Surface s, in Frame f, in Cell c)
    {
        float u = _u, t = (float)f.T;
        var d = f.Data;
        double vt = f.VramTotalGb, rt = f.RamTotalGb;
        int extra = (vt > 0 ? 1 : 0) + (rt > 0 ? 1 : 0), split = (vt > 0 && d.SplitKnown && d.ModelVramGb >= 0.05 ? 1 : 0) + (d.SplitKnown && d.ModelRamGb >= 0.05 ? 1 : 0);
        int max = Math.Clamp((int)(c.H / (19 * u)), 1, _fill.Length), procs = 0;
        while (vt > 0 && procs < d.Procs.Count && procs < max - extra && d.Procs[procs].VramGb >= 0.01) procs++; // sorted, largest first
        int n = Math.Min(max, procs + extra + split), row = 0;
        if (n == 0) return;
        float p = MathF.Min(30 * u, c.H / n), y0 = c.Y, ease = 1 - MathF.Exp(-f.Dt * 4), at = t * 0.7f % (n + 1);
        void Row(Surface s, string name, double gb, double total, Vector4 col, in Cell c)
        {
            if (row >= n) return;
            float y = y0 + row * p, near = MathF.Max(0, 1 - MathF.Abs(at - row - 0.5f) * 1.6f), to = total > 0 ? (float)Math.Clamp(gb / total, 0, 1) : 0;
            to = _fill[row] += (to - _fill[row]) * ease;
            s.Rect(c.X - 3 * u, y, c.W + 6 * u, p - 3 * u, col * (0.035f * near));
            string v = Fmt.Num(gb, gb < 1 ? 2 : 1) + " GB";
            if (c.In > 0.7f) { Lbl(s, c.X, y, name, c.W - (v.Length + 1) * Ch * u); Lbl(s, c.X, y, v, c.W, true); }
            int k = Math.Max(1, (int)(c.W / (4 * u))), on = to > 0 ? Math.Max(1, (int)(to * k + 0.5f)) : 0; // anything loaded lights at least one segment
            float w = c.W / k, run = t * 14 % (k + 12), bh = MathF.Min(6 * u, p - 14 * u);
            for (int i = 0; i < k * c.In; i++) s.Rect(c.X + i * w, y + 13 * u, w - 1.4f * u, bh, i < on ? col * (0.30f + 0.5f * MathF.Max(0, 1 - MathF.Abs(i - run) / 6) + (i == on - 1 ? 0.7f : 0)) : White * 0.022f);
            row++;
        }
        for (int i = 0; i < procs; i++) Row(s, d.Procs[i].Name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) ? d.Procs[i].Name[..^4] : d.Procs[i].Name, d.Procs[i].VramGb, vt, Tint[i % 4], c);
        if (vt > 0) Row(s, "VRAM", f.VramGb, vt, White * 0.8f, c);
        if (rt > 0) Row(s, "RAM", f.RamGb, rt, White * 0.8f, c);
        if (!d.SplitKnown) return;
        double cards = 0;                                                    // the model can be spread over several GPUs
        foreach (var card in d.Gpus) if (double.IsFinite(card.VramTotalGb)) cards += card.VramTotalGb;
        if (vt > 0 && d.ModelVramGb >= 0.05) Row(s, "llm VRAM", d.ModelVramGb, Math.Max(vt, cards), Green, c);
        if (d.ModelRamGb >= 0.05) Row(s, "llm RAM", d.ModelRamGb, rt, Green, c);
    }

    // ---------- 06 ----------
    private void Requests(Surface s, in Frame f, in Cell c)
    {
        float u = _u, h = c.H - Foot * u, t = (float)f.T, x0 = c.X + 2 * u, y0 = c.Y + 3 * u, w = c.W - 6 * u, hh = h - 8 * u;
        float X(double dur) => x0 + Math.Clamp((float)dur / _durMax, 0, 1) * w;
        float Y(double tps) => y0 + hh * (1 - Math.Clamp(((float)tps - _lo) / MathF.Max(0.1f, _top * 1.05f - _lo), 0, 1));
        for (int i = 0; i <= 4; i++) for (float x = x0; x < x0 + w * c.In; x += 4 * u) s.Splat(x, y0 + hh * i / 4, White * 0.09f);
        for (int i = 0; i <= 5; i++) for (float y = y0; y < y0 + hh * c.In; y += 4 * u) s.Splat(x0 + w * i / 5, y, White * 0.09f);
        s.Line(x0, y0 + hh, x0 + w * c.In, y0 + hh, White * 0.3f, 0.5f * u); s.Line(x0, y0 + hh, x0, y0 + hh * (1 - c.In), White * 0.3f, 0.5f * u);
        int n = _req.Count;
        float walk = t * 3 % (n + 6);                                        // a pulse runs through the history, oldest to newest
        for (int i = n - 1; i >= 0; i--)
        {
            var r = _req[i];
            float x = X(r.DurationS), y = Y(r.TokPerS), age = 1 - i / (float)n, hit = MathF.Max(0, 1 - MathF.Abs(n - 1 - i - walk)), rad = (1.8f + 6 * MathF.Sqrt(r.CompletionTokens / _tokMax)) * u * c.In;
            var col = Speed((float)r.TokPerS);
            if (i > 0) s.Line(x, y, X(_req[i - 1].DurationS), Y(_req[i - 1].TokPerS), White * (0.02f + 0.09f * age * age + 0.35f * hit), 0.45f * u);
            s.Ring(x, y, rad, col * (0.12f + 0.45f * age + 0.8f * hit), 0.5f * u);
            s.Dot(x, y, col * (0.3f + 0.9f * age + hit), (1.6f + hit) * u);
            if (i > 0) continue;
            s.Line(x0, y, x0 + w, y, Gold * 0.22f, 0.5f * u); s.Line(x, y0, x, y0 + hh, Gold * 0.22f, 0.5f * u);
            s.Ring(x, y, rad + (2 + 5 * (t * 0.7f % 1)) * u, Gold * (0.7f * (1 - t * 0.7f % 1)), 0.5f * u);
        }
        if (_clock >= 0 && f.Phase == GenPhase.Write)                        // the running request moves right as it takes longer
        {
            float x = X(_clock), y = Y(f.AvgTps);
            s.Line(x0, y, x, y, default, White * 1.1f, 0.6f * u);
            s.Line(x, y, x, y0 + hh, White * 0.5f, default, 0.5f * u);
            s.Dot(x, y, White * 2, 3.6f * u); s.Dot(x, y, Gold * 0.35f, 10 * u);
        }
        if (n > 0) Footer(s, c, Fmt.Num(n, 0) + " requests", "max " + Fmt.Num(_durMax / 1.12f, 1) + " s");
        else Footer(s, c, "no requests yet");
        if (n == 0 || c.In < 0.7f) return;
        Lbl(s, x0 + 4 * u, y0 + u, Fmt.Num(_top * 1.05f, 0) + " tok/s", w * 0.6f);
        Lbl(s, x0, y0 + hh - 13 * u, Fmt.Num(_lo, 0) + " tok/s", w - 2 * u, true);
    }

    // ---------- 07 ----------
    private void Gauge(Surface s, in Frame f, in Cell c)
    {
        float u = _u, h = c.H - Foot * u, t = (float)f.T, ease = 1 - MathF.Exp(-f.Dt * 3);
        float a = f.HasTemp ? Math.Clamp(((float)f.TempC - 20) / 80, 0, 1) : f.Cpu, b = f.HasPower ? f.Power : f.Ram;
        _needle += (a - _needle) * ease; _inner += (b - _inner) * ease;
        if ((_trendWait -= f.Dt) <= 0) { _trendWait = 0.25f; _trendA[_trendI] = a; _trendB[_trendI] = b; _trendI = (_trendI + 1) % TrendN; _trendCount = Math.Min(TrendN, _trendCount + 1); }
        bool wide = c.W > h * 2;
        float r = MathF.Min(c.W * (wide ? 0.22f : 0.46f), h / (wide ? 1.6f : 1.9f)), cx = c.X + (wide ? r + 4 * u : c.W / 2), cy = c.Y + r + u;
        const float A0 = MathF.PI * 5 / 6, Sweep = MathF.PI * 4 / 3;
        int n = Math.Clamp((int)(r / u * 1.1f), 24, 72);
        for (int i = 0; i <= n * c.In; i++)
        {
            float x = i / (float)n, run = MathF.Max(0, 1 - MathF.Abs(x - t * 0.35f % 1.4f) * 9);
            var (sa, ca) = MathF.SinCos(A0 + Sweep * x);
            var col = x < 0.5f ? Vector4.Lerp(Green, Gold, x * 2) : Vector4.Lerp(Gold, Coral, x * 2 - 1);
            float r0 = i % 6 == 0 ? 0.84f : 0.90f;
            s.Line(cx + ca * r * r0, cy + sa * r * r0, cx + ca * r, cy + sa * r, x <= _needle ? col * (0.75f + 0.6f * run) : White * (0.06f + 0.15f * run), 0.6f * u);
            s.Line(cx + ca * r * 0.70f, cy + sa * r * 0.70f, cx + ca * r * 0.76f, cy + sa * r * 0.76f, x <= _inner ? Violet * 1.1f : White * 0.04f, 0.7f * u);
        }
        var (ns, nc) = MathF.SinCos(A0 + Sweep * _needle * c.In);
        s.Line(cx - nc * r * 0.12f, cy - ns * r * 0.12f, cx + nc * r * 0.94f, cy + ns * r * 0.94f, White * 0.5f, White * 1.6f, 0.8f * u);
        s.Dot(cx, cy, White * 1.4f, 3.5f * u); s.Ring(cx, cy, 6 * u, White * 0.35f, 0.5f * u);
        string big = Fmt.Num(f.HasTemp ? f.TempC : f.Cpu * 100, 0);
        float px = Math.Clamp(r * 0.36f, 13 * u, 30 * u);
        s.Text(big, cx - big.Length * px / 4, cy + r * 0.30f, px, White * (0.45f * c.In));
        // trend of both values since the deck was opened
        float gx = wide ? cx + r + 14 * u : c.X, gw = c.X + c.W - gx, gy = wide ? c.Y : cy + r * 0.62f + 6 * u, gh = c.Y + h - gy - 2 * u;
        if (gh > 12 * u && gw > 20 * u)
        {
            for (float x = gx; x < gx + gw; x += 4 * u) { s.Splat(x, gy + gh, White * 0.2f); s.Splat(x, gy, White * 0.07f); }
            float step = gw / (Math.Max(_trendCount, 40) - 1);               // the first seconds already use the full width
            for (int i = 1; i < _trendCount; i++)
            {
                int j = (_trendI - i + TrendN) % TrendN, k = (j - 1 + TrendN) % TrendN;
                float x1 = gx + gw - (i - 1) * step, x2 = x1 - step, l = 1 - 0.7f * i / _trendCount;
                s.Line(x1, gy + gh * (1 - _trendB[j]), x2, gy + gh * (1 - _trendB[k]), Violet * (0.9f * l), 0.5f * u);
                s.Line(x1, gy + gh * (1 - _trendA[j]), x2, gy + gh * (1 - _trendA[k]), Gold * (0.9f * l), 0.5f * u);
            }
            s.Dot(gx + gw - u, gy + gh * (1 - a), Gold * 1.6f, 2.6f * u); s.Dot(gx + gw - u, gy + gh * (1 - b), Violet * 1.6f, 2.6f * u);
        }
        Footer(s, c, f.HasTemp ? Fmt.Num(f.TempC, 0) + " °C" : "CPU " + Fmt.Num(f.Cpu * 100, 0) + "%", f.HasPower ? Fmt.Num(f.PowerW, 0) + " W" : "RAM " + Fmt.Num(f.Ram * 100, 0) + "%");
    }

    // ---------- 08 ----------
    private void Exec(Surface s, in Frame f, in Cell c)
    {
        float u = _u, p = 13 * u;
        int width = Math.Max(4, (int)(c.W / (Ch * u)) - 2), rows = Math.Max(1, (int)(c.H / p));
        bool done = _log.Count == 0 || _typed >= _log[^1].Text.Length;
        bool boot = _log.Count < rows;                                       // fill the panel quickly, then settle
        if (!done) _typed += f.Dt * (boot ? 150 : _todo.Count > 1 ? 80 : 38);
        else if ((_wait -= f.Dt) <= 0)
        {
            if (_todo.Count == 0) Say(NextFact(f), Grey);
            var (text, col) = _todo.Dequeue();
            for (; text.Length > width; col = default)                       // wrap at a space when there is one; the tail has no marker
            {
                int cut = text.LastIndexOf(' ', width);
                if (cut < width / 2) cut = width;
                _log.Add((text[..cut], col));
                text = text[cut..].TrimStart();
            }
            _log.Add((text, col));
            _wait = boot ? 0.04f : f.Phase == GenPhase.Idle ? 0.9f : 0.35f;
            _typed = 0; _scroll = 1;
            if (_log.Count > 80) _log.RemoveRange(0, 40);
        }
        _scroll *= MathF.Exp(-f.Dt * 12);
        if (_log.Count == 0 || c.In < 0.6f) return;
        int shown = Math.Min(rows, _log.Count);
        for (int i = 0; i < shown; i++)
        {
            var (text, col) = _log[^(shown - i)];
            bool last = i == shown - 1;
            float y = c.Y + i * p + (shown == rows ? _scroll * p * 0.35f : 0);
            if (last)
            {
                int n = Math.Clamp((int)_typed, 0, text.Length);
                s.Rect(c.X - 3 * u, y - u, c.W + 6 * u, p - u, White * 0.02f);
                if ((float)f.T % 1 < 0.55f || n < text.Length) s.Rect(c.X + (9 + n * Ch) * u, y + u, 5 * u, 9 * u, Green * 0.9f);
                text = text[..n];
            }
            s.Rect(c.X, y + 3 * u, 3 * u, 5 * u, col * (last ? 1.3f : 0.5f));
            Lbl(s, c.X + 8 * u, y, text, c.W - 8 * u);
        }
    }

    /// <summary>The next true sentence about this PC. RAM and CPU are always known, so the search ends.</summary>
    private string NextFact(in Frame f)
    {
        var d = f.Data;
        for (int guard = 0; guard < 12; guard++)
        {
            string t = (_fact++ % 11) switch
            {
                0 => d.Model.Length > 0 ? "model " + Short(d.Model, 60) : "",
                1 => d.Params.Length > 0 && d.Quant.Length > 0 ? "size " + d.Params + " " + d.Quant : "",
                2 => d.Provider.Length > 0 ? "server " + d.Provider : "",
                3 => f.VramTotalGb > 0 ? "vram " + Fmt.Num(f.VramGb, 1) + "/" + Fmt.Num(f.VramTotalGb, 1) + " GB" : "",
                4 => d.SplitKnown && d.ModelVramGb >= 0.05 ? "llm vram " + Fmt.Num(d.ModelVramGb, 1) + " GB" : "",
                5 => d.SplitKnown && d.ModelRamGb >= 0.05 ? "llm ram " + Fmt.Num(d.ModelRamGb, 1) + " GB" : "",
                6 => f.HasGpu ? "gpu load " + Fmt.Num(f.Gpu * 100, 0) + "%" : "",
                7 => f.RamTotalGb > 0 ? "ram " + Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 1) + " GB" : "",
                8 => _req.Count > 0 ? "last " + Fmt.Num(_req[0].TokPerS, 1) + " tok/s" : "",
                9 => d.Models.Count > 0 ? "models on disk " + Fmt.Num(d.Models.Count, 0) : "",
                _ => "cpu load " + Fmt.Num(f.Cpu * 100, 0) + "%",
            };
            if (t.Length > 0) return t;
        }
        return "cpu load " + Fmt.Num(f.Cpu * 100, 0) + "%";
    }

    /// <summary>Running lights on the top edge: every token leaves the first cell and crosses the deck.</summary>
    private void Rail(Surface s, in Frame f, float y)
    {
        if (f.Age > 0.6f) for (int i = 0; i < f.Tokens && _rail.Count < 400; i++) _rail.Add(-0.02f * i); // not the backlog of a request joined half way
        float l = 1.3f / (1 + _rail.Count / 80f);
        for (int i = _rail.Count - 1; i >= 0; i--)
        {
            float x = _rail[i] += f.Dt * 0.7f;
            if (x > 1.03f) { _rail.RemoveAt(i); continue; }
            s.Line((x - 0.012f) * s.W, y, x * s.W, y, default, Gold * l, 0.7f * _u);
            s.Dot(x * s.W, y, Vector4.Lerp(Gold, White, 0.4f) * l, 2 * _u);
        }
    }
}
