using System.Numerics;
using System.Runtime.CompilerServices;

namespace NeuralTelemetry.Controls.Neural;

/// <summary>A huge magnetic field seen from slightly above: every field line squeezes through one narrow neck around a glowing core.
/// Tokens leave the core as white comets, a prompt flows in as blue ones, and the whole field turns with the GPU load.</summary>
public sealed class OrbitScene : Scene
{
    public override string Legend => "1 WHITE COMET = 1 TOKEN  //  BLUE = PROMPT IN  //  SPEED + LIGHT = GPU  //  CORE RING = VRAM";

    private const int LineN = 190, Seg = 24, StreakN = 2500, PointN = 14000, BeltN = 4000, CoreN = 1500, MaxComets = 360, Trail = 12;
    private const float Neck = 0.36f, Wide = 0.76f, Tall = 0.80f; // hole radius, half width and half height of the largest shell
    private static readonly Vector4 Pink = Surface.Rgb(0xFF3F9C), Violet = Surface.Rgb(0xB04CFF), Hot = Surface.Rgb(0xFFD9F4), Blue = Surface.Rgb(0x6E8BFF), White = Surface.Rgb(0xFFF4FC);

    private struct Orbit { public float A, B, M, Twist, Len, Spd, L; }  // toroidal angle, poloidal angle (pi = in the neck), shell size 0..1
    private struct Comet { public float A, B, M, Twist, Spd, Left; public bool In; }

    private readonly Orbit[] _line = new Orbit[LineN], _streak = new Orbit[StreakN], _pt = new Orbit[PointN];
    private readonly Vector3[] _belt = new Vector3[BeltN], _core = new Vector3[CoreN]; // angle, radius, height
    private readonly float[] _beltL = new float[BeltN];
    private readonly Comet[] _comet = new Comet[MaxComets];
    private int _cometN;
    private float _turn, _flow, _pulse;

    public OrbitScene()
    {
        for (int i = 0; i < LineN; i++)
            _line[i] = new Orbit { A = R01() * MathF.Tau, B = -R01() * MathF.Tau, M = 1 - 0.72f * MathF.Pow(R01(), 2.2f), Twist = i % 12 == 0 ? -0.9f : Twist(), Len = 1.2f + 1.3f * R01(), Spd = 0.6f + 0.8f * R01(), L = 0.35f + 1.3f * MathF.Pow(R01(), 3) };
        for (int i = 0; i < StreakN; i++)
            _streak[i] = new Orbit { A = R01() * MathF.Tau, B = -R01() * MathF.Tau, M = 1.01f - 0.75f * MathF.Pow(R01(), 1.8f), Twist = Twist(), Len = 0.05f + 0.13f * R01(), Spd = 0.5f + 1.1f * R01(), L = 0.3f + 1.5f * MathF.Pow(R01(), 4) };
        for (int i = 0; i < PointN; i++)
            _pt[i] = new Orbit { A = R01() * MathF.Tau, B = -R01() * MathF.Tau, M = 1.02f - 0.8f * MathF.Pow(R01(), 1.9f), Twist = Twist(), Spd = 0.4f + 1.2f * R01(), L = 0.25f + 2.6f * MathF.Pow(R01(), 7) };
        for (int i = 0; i < BeltN; i++)
        {
            float off = R11() * R01();
            _belt[i] = new Vector3(R01() * MathF.Tau, Neck + 2 * Wide * (1.015f + 0.05f * off), 0.10f * R11() * R01() - 0.05f);
            _beltL[i] = 0.3f + 1.9f * MathF.Pow(R01(), 5);
        }
        for (int i = 0; i < CoreN; i++) _core[i] = new Vector3(R01() * MathF.Tau, Neck * 0.97f * MathF.Sqrt(R01()), 0.03f * R11());
    }

    // nearly the same for all lines: neighbours run side by side like combed hair
    private float Twist() => 1.45f + 0.28f * R11();

    /// <summary>A point of the field. All shells share the neck, so their lines bunch up there.</summary>
    private static Vector3 At(float a, float b, float m) => At(a, b, m, out _);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector3 At(float a, float b, float m, out float r)
    {
        var (sb, cb) = MathF.SinCos(b);
        var (sa, ca) = MathF.SinCos(a);
        r = Neck + Wide * m * (1 + cb);
        return new Vector3(r * sa, Tall * m * sb, r * ca);
    }

    // -Tau..0, without the slow float remainder
    private float Drift(float b, float speed) { b -= _flow * speed; return b < -MathF.Tau ? b + MathF.Tau : b; }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector4 Tint(float y, float r, out float neck)
    {
        neck = 1 / (1 + 70 * (r - Neck) * (r - Neck));
        return Vector4.Lerp(Vector4.Lerp(Pink, Violet, Math.Clamp(0.45f + y * 1.1f, 0, 1)), Hot, neck * 0.7f);
    }

    private static float Depth(float z) => Math.Clamp((z - 0.58f) * 1.25f, 0.10f, 1.5f);

    public override void Draw(Surface s, in Frame f)
    {
        float dt = f.Dt, k = s.K, grow = Smooth(0, 1.6f, f.Age), act = f.Phase == GenPhase.Idle ? 0 : 1, power = (0.55f + 0.75f * f.Gpu) * MathF.Min(1, k); // small pictures pack the same lines closer
        _turn += dt * (0.05f + 0.22f * f.Gpu);
        _flow = dt * (0.12f + 0.75f * f.Gpu) * (f.Phase == GenPhase.Prefill ? 1.6f : 1);
        _pulse *= MathF.Exp(-dt * 3);
        float yaw = f.Yaw + 0.12f * MathF.Sin((float)f.T * 0.21f), min = MathF.Min(s.W, s.H);
        var cam = new Cam(s, yaw, 0.44f + 0.05f * MathF.Sin((float)f.T * 0.17f) + f.Pitch, 4.4f, MathF.Min(s.W * 0.262f, s.H * 0.47f) / min * f.Zoom, new Vector3(0, -0.06f, 0), 0.5f, 0.46f);

        Lines(s, cam, k, grow, power);
        Streaks(s, cam, k, grow, power);
        Points(s, cam, k, grow, power);
        Core(s, f, cam, yaw, k, grow, power);
        Comets(s, f, cam, k, grow);
        if (grow > 0.9f && s.W >= 420) Probes(s, f, cam, yaw, k, act);
    }

    private void Lines(Surface s, in Cam cam, float k, float grow, float power)
    {
        float hw = 0.3f * MathF.Max(1, k * 0.7f);
        for (int i = 0; i < LineN; i++)
        {
            ref var o = ref _line[i];
            o.B = Drift(o.B, o.Spd * 0.5f);
            float len = o.Len * grow, m = o.M * (0.25f + 0.75f * grow);
            Vector3 q = default;
            Vector4 cq = default;
            bool has = false;
            for (int j = 0; j <= Seg; j++)
            {
                float u = j / (float)Seg, b = o.B + (u - 0.5f) * len;
                var w = At(o.A + _turn + b * o.Twist, b, m, out float r);
                if (!cam.Project(w, out var p)) { has = false; continue; }
                float edge = 4 * u * (1 - u);
                var c = Tint(w.Y, r, out float neck) * (o.L * edge * Depth(p.Z) * power * (0.55f + 0.85f * neck));
                if (has && c.X + cq.X > 0.02f) s.Line(q.X, q.Y, p.X, p.Y, cq, c, hw);
                q = p; cq = c; has = true;
            }
        }
    }

    /// <summary>Thousands of short dashes riding the same field: the fine hair between the long lines.</summary>
    private void Streaks(Surface s, in Cam cam, float k, float grow, float power)
    {
        float hw = 0.3f * MathF.Max(1, k * 0.7f);
        for (int i = 0; i < StreakN; i++)
        {
            ref var o = ref _streak[i];
            o.B = Drift(o.B, o.Spd * 0.6f);
            float a = o.A + _turn + o.B * o.Twist, b1 = o.B + o.Len;
            var w = At(a, o.B, o.M * grow, out float r);
            if (!cam.Project(w, out var p) || !cam.Project(At(a + o.Len * o.Twist, b1, o.M * grow), out var q)) continue;
            var c = Tint(w.Y, r, out float neck) * (o.L * Depth(p.Z) * power * (0.60f + 0.5f * neck));
            s.Line(p.X, p.Y, q.X, q.Y, c, c * 0.15f, hw);
        }
    }

    private void Points(Surface s, in Cam cam, float k, float grow, float power)
    {
        float lum = 0.62f * power * k, scatter = 1 - grow;
        for (int i = 0; i < PointN; i++)
        {
            ref var o = ref _pt[i];
            o.B = Drift(o.B, o.Spd * 0.6f);
            var w = At(o.A + _turn + o.B * o.Twist, o.B, o.M * (1 + scatter * o.Spd), out float r);
            if (!cam.Project(w, out var p)) continue;
            s.Splat(p.X, p.Y, Tint(w.Y, r, out float neck) * (o.L * Depth(p.Z) * lum * (1.3f + neck)));
            if (o.L > 2.55f) s.Dot(p.X, p.Y, Hot * (0.9f * Depth(p.Z) * power), 1.3f * k * p.Z);
        }
        for (int i = 0; i < BeltN; i++)
        {
            var b = _belt[i];
            var (sn, cs) = MathF.SinCos(b.X + _turn * 1.7f);
            if (cam.Project(new Vector3(b.Y * sn, b.Z, b.Y * cs) * (0.4f + 0.6f * grow), out var p))
                s.Splat(p.X, p.Y, Vector4.Lerp(Pink, Hot, 0.55f) * (_beltL[i] * Depth(p.Z) * lum * 1.5f));
        }
    }

    /// <summary>Swirling disc, the ring that shows how full the VRAM is, and the two hot points where the neck is seen edge-on.</summary>
    private void Core(Surface s, in Frame f, in Cam cam, float yaw, float k, float grow, float power)
    {
        for (int i = 0; i < CoreN; i++)
        {
            var c = _core[i];
            var (sn, cs) = MathF.SinCos(c.X + _turn * (1.2f + 0.8f * Neck / (c.Y + 0.1f)));
            if (cam.Project(new Vector3(c.Y * sn, c.Z, c.Y * cs), out var p)) s.Splat(p.X, p.Y, Vector4.Lerp(Pink, Hot, c.Y / Neck * 0.6f) * ((0.45f + 0.8f * _pulse) * power * k * grow));
        }
        const int n = 96;
        for (int ring = 0; ring < 2; ring++)
        {
            float r = Neck * (ring == 0 ? 0.93f : 1.03f);
            Vector3 q = default;
            for (int i = 0; i <= n; i++)
            {
                // the arc starts at the left of the picture and fills clockwise
                var (sn, cs) = MathF.SinCos(yaw - MathF.PI / 2 - i * MathF.Tau / n);
                if (!cam.Project(new Vector3(r * sn, 0, r * cs), out var p)) continue;
                bool full = f.VramTotalGb > 0 && i <= f.Vram * n;
                if (i > 0) s.Line(q.X, q.Y, p.X, p.Y, Hot * ((ring == 0 ? full ? 1.5f + _pulse : 0.22f : 0.30f) * grow), (ring == 0 ? 0.8f : 0.45f) * k);
                q = p;
            }
        }
        for (int side = -1; side <= 1; side += 2)
        {
            if (!cam.Project(Pinch(yaw, side), out var p)) continue;
            float e = grow * power * (1 + 0.25f * _pulse + 0.06f * MathF.Sin((float)f.T * 2.1f + side));
            s.Dot(p.X, p.Y, Hot * (1.1f * e), 9 * k);
            s.Dot(p.X, p.Y, Violet * (0.35f * e), 34 * k);
            s.Dot(p.X, p.Y, Pink * (0.10f * e), 55 * k);
        }
    }

    private static Vector3 Pinch(float yaw, int side) => new Vector3(MathF.Cos(yaw), 0, MathF.Sin(yaw)) * (side * Neck * 1.03f);

    private void Comets(Surface s, in Frame f, in Cam cam, float k, float grow)
    {
        for (int i = 0; i < f.Tokens; i++) Launch(false);
        if (f.Tokens > 0) _pulse = MathF.Min(1, _pulse + 0.25f);
        if (f.Phase == GenPhase.Prefill) for (int n = Events(80, f.Dt); n > 0; n--) Launch(true);
        for (int i = 0; i < _cometN;)
        {
            ref var c = ref _comet[i];
            float step = c.Spd * f.Dt * (0.6f + 1.5f * MathF.Min(1, MathF.Abs(MathF.Cos(c.B * 0.5f)))); // slow in the neck, fast outside
            c.B += c.In ? step : -step;
            if ((c.Left -= step) <= 0) { c = _comet[--_cometN]; continue; }
            float fade = MathF.Min(1, c.Left * 2.5f) * grow, dir = c.In ? -1 : 1;
            var col = c.In ? Blue : White;
            Vector3 q = default;
            for (int j = 0; j <= Trail; j++)
            {
                float b = c.B + dir * j * 0.035f;
                if (!cam.Project(At(c.A + _turn + b * c.Twist, b, c.M), out var p)) break;
                float e = 1 - j / (float)Trail, l = fade * Depth(p.Z);
                if (j == 0) { s.Dot(p.X, p.Y, col * (2.4f * l), 2.6f * k * p.Z); s.Dot(p.X, p.Y, (c.In ? Blue : Pink) * (0.30f * l), 7 * k * p.Z); }
                else s.Line(q.X, q.Y, p.X, p.Y, Vector4.Lerp(c.In ? Blue : Pink, col, e) * (1.7f * e * l), 0.75f * k);
                q = p;
            }
            i++;
        }
    }

    private void Launch(bool inward)
    {
        int slot = _cometN < MaxComets ? _cometN++ : Rng.Next(MaxComets);        // very fast models: a new token replaces an older comet
        _comet[slot] = new Comet { In = inward, A = R01() * MathF.Tau, B = inward ? 0.2f + 0.9f * R01() : MathF.PI - 0.05f, M = 0.45f + 0.57f * R01(), Twist = 0.5f + 1.2f * R01(), Spd = 1.1f + 0.7f * R01(), Left = inward ? 2.1f : 2.7f };
    }

    /// <summary>Measuring probes that float in the field, each wired to the core and to a card with a live value.</summary>
    private void Probes(Surface s, in Frame f, in Cam cam, float yaw, float k, float act)
    {
        var d = f.Data;
        float t = (float)f.T;
        string speed = act > 0 && f.Tps > 0 ? Fmt.Num(f.Tps, 1) + " TOK/S" : d.Recent.Count > 0 ? "LAST " + Fmt.Num(d.Recent[0].TokPerS, 1) + " TOK/S" : "";
        string speedSub = f.Phase == GenPhase.Prefill ? "reading prompt" : f.Phase == GenPhase.Write ? Fmt.Num(f.TotalTokens, 0) + " tokens" : d.Recent.Count > 0 ? Fmt.Num(d.Recent[0].CompletionTokens, 0) + " tokens" : "";
        string gpu = f.HasGpu ? "GPU " + Fmt.Num(f.Gpu * 100, 0) + "%" : "";
        string gpuSub = (f.HasPower ? Fmt.Num(f.PowerW, 0) + " W" : "") + (f.HasPower && f.HasTemp ? " / " : "") + (f.HasTemp ? Fmt.Num(f.TempC, 0) + " °C" : "");
        string ram = f.RamTotalGb > 0 ? "RAM " + Fmt.Num(f.RamGb, 1) + "/" + Fmt.Num(f.RamTotalGb, 0) + " GB" : "";
        string vram = f.VramTotalGb >= 1 ? "VRAM " + Fmt.Num(f.VramGb, 1) + "/" + Fmt.Num(f.VramTotalGb, 1) + " GB" : ram;

        Probe(s, cam, yaw, 1, new Vector2(0.75f, 0.09f), 2.1f + 0.12f * MathF.Sin(t * 0.31f), 0.95f, gpu, gpuSub, d.GpuHistory, 100, k);
        Probe(s, cam, yaw, -1, new Vector2(0.09f, 0.40f), -1.2f + 0.14f * MathF.Sin(t * 0.27f), 1.0f, speed, speedSub, d.TpsHistory, 0, k);
        Probe(s, cam, yaw, 1, new Vector2(0.73f, 0.78f), 0.72f + 0.12f * MathF.Sin(t * 0.23f + 1), 0.75f, vram, vram == ram ? "" : ram, null, 0, k);
        Probe(s, cam, yaw, -1, new Vector2(0.17f, 0.80f), -0.62f + 0.13f * MathF.Sin(t * 0.29f + 2), 0.7f, "CPU " + Fmt.Num(f.Cpu * 100, 0) + "%", "", null, 0, k);

        if (d.Model.Length > 0 && cam.Project(Vector3.Zero, out var c))
        {
            string name = Short(d.Model);
            float w = name.Length * 6.2f + 10, y = c.Y + Neck * cam.F * 0.62f;
            s.Label(c.X - w / 2, y, name, Hot);
        }
    }

    private void Probe(Surface s, in Cam cam, float yaw, int side, Vector2 at, float a, float b, string text, string sub, float[]? hist, float max, float k)
    {
        if (text.Length == 0 || !cam.Project(At(a - yaw, b, 1), out var p) || !cam.Project(Pinch(yaw, side), out var o)) return;
        var card = new Vector2(at.X * s.W, s.H * 0.5f + (at.Y - 0.5f) * MathF.Min(s.H, s.W * 0.7f)); // tall pictures: stay near the field
        s.Line(o.X, o.Y, p.X, p.Y, Hot * 0.9f, Hot * 0.45f, 0.5f * k);
        s.Line(p.X, p.Y, card.X + 8, card.Y + 14, Hot * 0.7f, 0.5f * k);
        s.Dot(p.X, p.Y, White * 2.2f, 3.4f * k);
        s.Ring(p.X, p.Y, 7 * k, Hot * 0.8f, 0.5f * k);
        s.Label(card.X, card.Y, text, Hot, sub.Length > 0 ? LabelKind.Card : LabelKind.Tag, sub);
        if (hist == null) return;
        // the last 12 s of the same value, standing on the card
        const int bars = 24;
        if (max <= 0) for (int i = hist.Length - bars; i < hist.Length; i++) max = MathF.Max(max, hist[i]);
        if (max <= 0) return;
        s.Rect(card.X, card.Y - 2, bars * 3 * k, 1, Hot * 0.4f);
        for (int i = 0; i < bars; i++)
        {
            float h = 14 * k * Math.Clamp(hist[hist.Length - bars + i] / max, 0, 1);
            s.Rect(card.X + i * 3 * k, card.Y - 2 - h, 2 * k, h, Vector4.Lerp(Pink, Hot, i / (float)bars) * 0.55f);
        }
    }
}
