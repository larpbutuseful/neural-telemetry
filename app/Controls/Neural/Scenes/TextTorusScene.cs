using System.Numerics;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A big ring tiled with bands of text: the real names of the models, servers, programs and chips of this PC.
/// Every token lights one word, bright tiles sweep along the bands, and only the side that faces the viewer is drawn.</summary>
public sealed class TextTorusScene : Scene
{
    public override string Legend => "1 WORD LIT = 1 TOKEN  //  SWEEP SPEED = GPU  //  RED = LOADED MODEL + RECENT SPEEDS";

    private const int RowsPerBand = 3, Coarse = 72, DustN = 4200, SweepN = 9, MaxChars = 470;
    private const float R = 1, Tube = 0.50f, Pitch = 0.50f, Dist = 4.2f;
    private static readonly Vector4 Grey = Surface.Rgb(0xC9C6C8), White = Surface.Rgb(0xFFF8F6), Red = Surface.Rgb(0xFF2F3A);
    private static readonly string[] Neutral = { "TOKEN", "CONTEXT", "TENSOR", "ATTENTION", "LAYER", "EMBEDDING", "SOFTMAX", "MATRIX", "WEIGHTS", "KV CACHE" };
    private static readonly string[] Glyph = Enumerable.Range(0, 128).Select(i => ((char)i).ToString()).ToArray();

    private struct Row { public int N; public char[] Ch; public byte[] Style; public short[] Word; public float[] Hot; public int Words; public int Version; }
    private struct Sweep { public int Band; public float U, Spd, Len; }

    private readonly Sweep[] _sweep = new Sweep[SweepN];
    private readonly Vector4[] _dust = new Vector4[DustN];  // angle, radius, height, brightness
    private readonly float[] _vis = new float[Coarse + 1];
    private readonly Vector3[] _top = new Vector3[MaxChars + 1], _bot = new Vector3[MaxChars + 1];
    private readonly List<(string Text, bool Live)> _words = new();
    private Row[] _row = [];
    private float[] _slide = [], _slideV = [];
    private StageData? _seen;
    private int _bands, _version = 1, _refill;
    private float _spin, _scan, _refillT, _tube = Tube; // _tube grows during the entrance

    public TextTorusScene()
    {
        for (int i = 0; i < DustN; i++)
        {
            bool inside = i % 6 == 0;
            _dust[i] = new Vector4(R01() * MathF.Tau, inside ? 0.45f * MathF.Sqrt(R01()) : 1.35f + 1.5f * MathF.Pow(R01(), 1.6f), (inside ? 0.7f : 0.55f) * R11() * R01(), 0.15f + 1.5f * MathF.Pow(R01(), 6));
        }
        foreach (var w in Neutral) _words.Add((w, false));
    }

    /// <summary>Bigger pictures get more and thinner bands, so that a letter in front is always about as tall.</summary>
    public override void Resize(Surface s)
    {
        float unit = Zoom(s) * MathF.Min(s.W, s.H);                              // pixels per world unit
        _bands = Math.Clamp((int)MathF.Round(MathF.Tau * Tube * unit * 1.25f / (RowsPerBand * 16.5f)), 6, 20);
        _row = new Row[_bands * RowsPerBand];
        _slide = new float[_bands]; _slideV = new float[_bands];
        float rowH = MathF.Tau * Tube / _bands * 0.86f / RowsPerBand;
        for (int b = 0; b < _bands; b++)
        {
            float mid = R + Tube * MathF.Cos((b + 0.5f) * MathF.Tau / _bands);
            int n = Math.Clamp((int)(MathF.Tau * mid / (rowH * 0.52f)), 24, MaxChars);
            _slideV[b] = (b % 2 == 0 ? 1 : -1) * (0.012f + 0.03f * R01());
            for (int r = 0; r < RowsPerBand; r++)
            {
                ref var row = ref _row[b * RowsPerBand + r];
                row = new Row { N = n, Ch = new char[n], Style = new byte[n], Word = new short[n], Hot = new float[n] };
                Fill(ref row);
            }
        }
        for (int i = 0; i < SweepN; i++) _sweep[i] = NewSweep(R01());
    }

    private static float Zoom(Surface s) => MathF.Min(s.W * 0.285f, s.H * 0.47f) / MathF.Min(s.W, s.H);

    private Sweep NewSweep(float u) => new() { Band = Rng.Next(_bands), U = u, Spd = (R01() < 0.5f ? -1 : 1) * (0.05f + 0.07f * R01()), Len = 0.025f + 0.035f * R01() };

    /// <summary>Writes random words into a row, with gaps between them.</summary>
    private void Fill(ref Row row)
    {
        Array.Fill(row.Ch, ' ');
        Array.Clear(row.Style); Array.Clear(row.Hot); Array.Clear(row.Word);
        row.Words = 0; row.Version = _version;
        int last = -1;
        for (int at = 0; at < row.N - 4;)
        {
            int pick = Rng.Next(_words.Count);
            if (_words[pick].Live && R01() < 0.62f || pick == last) pick = Rng.Next(_words.Count); // red stays the exception
            last = pick;
            var (text, live) = _words[pick];
            if (at + text.Length + 1 > row.N) { if (row.N - at < 12) break; at++; continue; }
            byte style = (byte)(live ? 3 : R01() < 0.42f ? 2 : 1);               // 3 red, 2 bright, 1 dim
            row.Words++;
            for (int i = 0; i < text.Length; i++) { row.Ch[at + i] = text[i]; row.Style[at + i] = style; row.Word[at + i] = (short)row.Words; }
            at += text.Length + 2 + (R01() < 0.25f ? 2 : 0);
        }
    }

    /// <summary>The words of this PC. Neutral technical words are added only when there are too few real ones.</summary>
    private void Collect(StageData d)
    {
        var w = new List<(string, bool)>();
        void Add(string t, bool live = false)
        {
            t = Short(t.Trim(), 30);
            if (t.EndsWith('…')) t = t[..^1] + "..";
            if (t.Length > 1 && !w.Exists(x => x.Item1 == t)) w.Add((t, live));
        }
        if (d.Model.Length > 0) { Add(d.Model, true); Add(d.Params); Add(d.Quant); }
        foreach (var r in d.Recent.Take(5)) Add(Fmt.Num(r.TokPerS, 1) + " tok/s", true);
        foreach (var m in d.Models.Take(14)) Add(m.Name, m.Active);
        foreach (var x in d.Servers) Add(x);
        foreach (var p in d.Procs.Take(8)) Add(p.Name);
        foreach (var g in d.Gpus) Add(g.Name);
        Add(d.Gpu); Add(d.Cpu);
        for (int i = 0; w.Count < 8; i++) Add(Neutral[i]);
        if (w.SequenceEqual(_words)) return;
        _words.Clear(); _words.AddRange(w);
        _version++;
    }

    private static Vector3 On(float u, float v, float tube)
    {
        var (su, cu) = MathF.SinCos(u);
        var (sv, cv) = MathF.SinCos(v);
        float r = R + tube * cv;
        return new Vector3(r * su, tube * sv, r * cu);
    }

    /// <summary>How freely a point is seen from the eye: 0 when the ring itself is in the way. Marches through the distance field of the ring.</summary>
    private float Seen(Vector3 p, Vector3 dir, float start)
    {
        float t = start, near = 1;
        for (int i = 0; i < 14 && t < 2.4f; i++)
        {
            var q = p + dir * t;
            float a = MathF.Sqrt(q.X * q.X + q.Z * q.Z) - R, d = MathF.Sqrt(a * a + q.Y * q.Y) - _tube;
            if (d < 0.004f) return 0;
            near = MathF.Min(near, d / t);
            t += MathF.Max(d, 0.02f);
        }
        return Math.Clamp(near * 14, 0, 1);
    }

    public override void Draw(Surface s, in Frame f)
    {
        float dt = f.Dt, k = s.K, grow = Smooth(0, 1.6f, f.Age);
        _tube = Tube * (0.35f + 0.65f * grow);
        bool reading = f.Phase == GenPhase.Prefill;
        if (!ReferenceEquals(_seen, f.Data)) { bool first = _seen == null; _seen = f.Data; Collect(f.Data); if (first) for (int i = 0; i < _row.Length; i++) Fill(ref _row[i]); }
        if ((_refillT += dt) > 0.06f)                                            // changed words roll over the ring row by row
        {
            _refillT = 0; _refill = (_refill + 1) % _row.Length;
            if (_row[_refill].Version != _version) Fill(ref _row[_refill]);
        }
        _spin += dt * (0.045f + 0.10f * f.Gpu);
        _scan = (_scan + dt * 1.1f) % 1;
        for (int b = 0; b < _bands; b++) _slide[b] = (_slide[b] + _slideV[b] * dt * (1 + 1.5f * f.Gpu)) % MathF.Tau;

        float yaw = f.Yaw, pitch = Pitch + 0.06f * MathF.Sin((float)f.T * 0.19f) + f.Pitch;
        var cam = new Cam(s, yaw, pitch, Dist, Zoom(s) * f.Zoom, new Vector3(0, -0.04f, 0), 0.5f, 0.47f);
        var (sy, cy) = MathF.SinCos(yaw);
        var (sp, cp) = MathF.SinCos(pitch);
        var eye = new Vector3(-sy * cp, sp, cy * cp);

        Dust(s, cam, eye, k, grow, f.Gpu);
        Tokens(f, eye);
        for (int i = 0; i < SweepN; i++)
        {
            ref var w = ref _sweep[i];
            w.U += w.Spd * dt * (0.5f + 1.8f * f.Gpu) * (reading ? 2 : 1);
            if (w.U is < 0 or > 1) { w.U -= MathF.Floor(w.U); if (R01() < 0.5f) w = NewSweep(R01()); }
        }
        float light = (float)f.T * 0.35f;
        var glint = Vector3.Normalize(new Vector3(0.7f * MathF.Sin(light) - 0.3f, 0.9f, 0.9f) + eye * 0.6f);
        for (int b = 0; b < _bands; b++) Band(s, f, cam, eye, glint, b, k, grow, reading);

        if (grow > 0.9f && s.W >= 420 && f.Data.Model.Length > 0)
        {
            string state = reading ? "reading prompt" : f.Phase == GenPhase.Write ? Fmt.Num(f.Tps, 1) + " tok/s / " + Fmt.Num(f.TotalTokens, 0) + " tokens" : "in memory";
            var at = new Vector2(s.W * 0.76f, s.H * 0.5f - 0.41f * MathF.Min(s.H, s.W * 0.7f));
            if (cam.Project(On(yaw + 2.45f, 1.25f, Tube), out var p))
            {
                s.Line(p.X, p.Y, at.X + 6, at.Y + 20, White * 0.7f, 0.5f * k);
                s.Dot(p.X, p.Y, White * 1.8f, 3 * k);
            }
            s.Label(at.X, at.Y, Short(f.Data.Model), Red, LabelKind.Card, state);
        }
    }

    /// <summary>Each token lights one word on the side that faces the viewer.</summary>
    private void Tokens(in Frame f, Vector3 eye)
    {
        float fade = MathF.Exp(-f.Dt * (1.6f + 0.03f * (float)f.Tps));            // fast models: shorter flashes, same amount of light
        foreach (var row in _row) for (int i = 1; i <= row.Words; i++) row.Hot[i] *= fade;
        for (int n = 0; n < f.Tokens; n++)
            for (int attempt = 0; attempt < 12; attempt++)
            {
                int r = Rng.Next(_row.Length), i = Rng.Next(_row[r].N);
                if (_row[r].Word[i] is var w && w == 0) continue;
                float v = (r + 0.5f) * MathF.Tau / _row.Length, u = Angle(r / RowsPerBand, i, _row[r].N);
                if (attempt < 11 && Vector3.Dot(Vector3.Normalize(On(u, v, Tube) - On(u, v, 0)), eye) < 0.45f) continue;
                _row[r].Hot[w] = 1;
                break;
            }
    }

    /// <summary>Position of a character around the ring. The inner bands run the other way, so that they read upright through the hole.</summary>
    private float Angle(int band, int i, int n) => _spin + _slide[band] + (Flipped(band) ? -i : i) * MathF.Tau / n;
    private bool Flipped(int band) => (band + 0.5f) / _bands is > 0.32f and < 0.74f;

    private void Band(Surface s, in Frame f, in Cam cam, Vector3 eye, Vector3 glint, int b, float k, float grow, bool reading)
    {
        bool flip = Flipped(b);
        int n = _row[b * RowsPerBand].N;
        float step = MathF.Tau / _bands, v0 = (b + 0.07f) * step, rowV = step * 0.86f / RowsPerBand, tube = _tube;
        float vm = (b + 0.5f) * step;
        bool any = false;
        for (int j = 0; j <= Coarse; j++)                                        // lighting changes slowly: a coarse table is enough
        {
            float u = j * MathF.Tau / Coarse;
            var c = On(u, vm, 0);
            var p = On(u, vm, tube);
            var nrm = Vector3.Normalize(p - c);
            var to = eye * Dist - p;
            to = Vector3.Normalize(to);
            float face = Vector3.Dot(nrm, to);
            _vis[j] = face <= 0.03f ? 0 : MathF.Min(1, face * 2.2f) * Seen(p, to, 0.06f);
            any |= _vis[j] > 0;
        }
        if (!any) return;

        for (int r = 0; r < RowsPerBand; r++)
        {
            ref var row = ref _row[b * RowsPerBand + r];
            float va = v0 + (r + 1) * rowV, vb = v0 + r * rowV;                  // va: the edge farther along v
            float vTop = flip ? vb : va, vBot = flip ? va : vb;
            var (stT, ctT) = MathF.SinCos(vTop);
            var (stB, ctB) = MathF.SinCos(vBot);
            float rT = R + tube * ctT, rB = R + tube * ctB, yT = tube * stT, yB = tube * stB;
            float scan = reading ? MathF.Exp(-Sq(Wrap((b * RowsPerBand + r) / (float)_row.Length - _scan) * 14)) : 0;
            bool have = false;
            for (int i = 0; i < n; i++)
            {
                float u = Angle(b, i, n), g = u / MathF.Tau;
                g = (g - MathF.Floor(g)) * Coarse;
                int gi = Math.Min((int)g, Coarse - 1);
                float vis = _vis[gi] + (_vis[gi + 1] - _vis[gi]) * (g - gi);
                if (vis <= 0.02f) { have = false; continue; }
                if (!have && !Edge(cam, u, rT, yT, rB, yB, i)) continue;
                have = Edge(cam, Angle(b, i + 1, n), rT, yT, rB, yB, i + 1);
                if (!have) continue;
                Vector3 a = _top[i], a2 = _top[i + 1], d = _bot[i];
                if (MathF.Max(a.X, a2.X) < -30 || MathF.Min(a.X, a2.X) > s.W + 30 || MathF.Max(a.Y, d.Y) < -30 || MathF.Min(a.Y, d.Y) > s.H + 30) continue;
                var right = new Vector2(a2.X - a.X, a2.Y - a.Y) / Surface.GlyphW;
                var down = new Vector2(d.X - a.X, d.Y - a.Y) / Surface.GlyphH;
                float depth = Math.Clamp((a.Z - 0.66f) * 1.9f, 0.10f, 1.35f) * vis * grow;

                var (su, cu) = MathF.SinCos(u);
                float shine = MathF.Max(0, ctT * su * glint.X + stT * glint.Y + ctT * cu * glint.Z);
                shine *= shine; shine *= shine; shine *= shine; shine *= shine;  // ^16: a soft highlight that wanders over the ring
                float lit = row.Hot[row.Word[i]];
                for (int q = 0; q < SweepN; q++)
                    if (_sweep[q].Band == b)
                    {
                        float back = Wrap01((_sweep[q].U - i / (float)n) * MathF.Sign(_sweep[q].Spd));
                        if (back < _sweep[q].Len) lit = MathF.Max(lit, 1 - 0.75f * back / _sweep[q].Len);
                    }
                char ch = row.Ch[i];
                if (lit > 0.12f) Tile(s, ch, a, a2, d, _bot[i + 1], row.Style[i] == 3 ? Vector4.Lerp(White, Red, 0.75f) * (1.5f * lit * depth) : White * (1.1f * lit * depth));
                else
                {
                    // the band itself: a thin film of light, so that the ring looks solid
                    float w = MathF.Abs(right.X * down.Y - right.Y * down.X) / MathF.Max(1e-4f, down.Length()) * Surface.GlyphW;
                    s.Line((a.X + a2.X) * 0.5f, (a.Y + a2.Y) * 0.5f, d.X + (a2.X - a.X) * 0.5f, d.Y + (a2.Y - a.Y) * 0.5f, Grey * (depth * (0.007f + 0.055f * shine + 0.05f * scan)), w * 0.5f);
                    if (ch != ' ')
                    {
                        var col = row.Style[i] switch { 3 => Red * 1.15f, 2 => White * 0.8f, _ => Grey * 0.24f };
                        s.Text(Glyph[ch < 128 ? ch : '?'], new Vector2(a.X, a.Y), right, down, col * (depth * (1 + 1.2f * shine + 1.5f * scan)));
                    }
                }
                if (r == 0 || r == RowsPerBand - 1)                              // thin rims along the groove
                {
                    bool atTop = (r == 0) == flip;
                    Vector3 e0 = atTop ? a : d, e1 = atTop ? a2 : _bot[i + 1];
                    s.Line(e0.X, e0.Y, e1.X, e1.Y, Grey * (depth * (0.07f + 0.35f * shine)), 0.35f * MathF.Max(1, k * 0.7f));
                }
            }
        }
    }

    private bool Edge(in Cam cam, float u, float rT, float yT, float rB, float yB, int i)
    {
        var (su, cu) = MathF.SinCos(u);
        return cam.Project(new Vector3(rT * su, yT, rT * cu), out _top[i]) & cam.Project(new Vector3(rB * su, yB, rB * cu), out _bot[i]);
    }

    private static float Sq(float x) => x * x;
    private static float Wrap01(float x) => x - MathF.Floor(x);
    private static float Wrap(float x) => x - MathF.Round(x);

    /// <summary>One inverted character cell: a bright tile with the letter cut out, filled pixel by pixel because the canvas can only add light.
    /// Neighbours test the same shared edge, so there are no seams between them.</summary>
    private static void Tile(Surface s, char ch, Vector3 a, Vector3 a2, Vector3 d, Vector3 d2, Vector4 c)
    {
        int x0 = Math.Max(0, (int)MathF.Min(MathF.Min(a.X, a2.X), MathF.Min(d.X, d2.X))), x1 = Math.Min(s.W - 1, (int)MathF.Max(MathF.Max(a.X, a2.X), MathF.Max(d.X, d2.X)));
        int y0 = Math.Max(0, (int)MathF.Min(MathF.Min(a.Y, a2.Y), MathF.Min(d.Y, d2.Y))), y1 = Math.Min(s.H - 1, (int)MathF.Max(MathF.Max(a.Y, a2.Y), MathF.Max(d.Y, d2.Y)));
        var ink = Ink(ch);
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
            {
                float px = x + 0.5f, py = y + 0.5f, l = -Cross(a, d, px, py), r = Cross(a2, d2, px, py), u = Cross(a, a2, px, py), b = -Cross(d, d2, px, py);
                if (l < 0 || r <= 0 || u < 0 || b <= 0) continue;
                s.Splat(px, py, c * (1 - 0.96f * ink[(int)(u / (u + b) * (Surface.GlyphH - 0.01f)) * Surface.GlyphW + (int)(l / (l + r) * (Surface.GlyphW - 0.01f))]));
            }
    }

    private static float Cross(in Vector3 p, in Vector3 q, float x, float y) => (q.X - p.X) * (y - p.Y) - (q.Y - p.Y) * (x - p.X);

    // the glyph lists of the canvas as dense 8x16 masks, built on first use
    private static readonly float[]?[] Masks = new float[128][];
    private static float[] Ink(char ch)
    {
        int i = ch < 128 ? ch : '?';
        if (Masks[i] is { } m) return m;
        m = new float[Surface.GlyphW * Surface.GlyphH];
        foreach (var g in Glyphs.Of((char)i)) m[(int)g.Y * Surface.GlyphW + (int)g.X] = g.Z;
        return Masks[i] = m;
    }

    private void Dust(Surface s, in Cam cam, Vector3 eye, float k, float grow, float gpu)
    {
        for (int i = 0; i < DustN; i++)
        {
            var d = _dust[i];
            var (su, cu) = MathF.SinCos(d.X + _spin * (1.6f / d.Y));
            var w = new Vector3(d.Y * su, d.Z, d.Y * cu) * (2 - grow);
            if (!cam.Project(w, out var p)) continue;
            if (p.Z < 1.02f && Seen(w, Vector3.Normalize(eye * Dist - w), 0.01f) <= 0) continue; // behind the ring
            var c = (i % 9 == 0 ? Red * 1.6f : Grey) * (d.W * Math.Clamp((p.Z - 0.5f) * 1.2f, 0.1f, 1.4f) * (0.5f + 0.5f * gpu) * k);
            if (d.W > 1.2f) s.Dot(p.X, p.Y, c * 0.7f, 1.4f * k * p.Z); else s.Splat(p.X, p.Y, c);
        }
    }
}
