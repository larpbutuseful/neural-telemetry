using System.Diagnostics;
using System.Runtime.Intrinsics;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls;

public enum GenPhase { Idle, Prefill, Write }

/// <summary>
/// "Signal field" hero: white bezier threads converging into four hubs laid out as the inference data path
/// RAM -(PCIe bridge)- VRAM - GPU - TOK/S. Every element is telemetry:
///   1 white pulse = 1 generated token (TokTick deltas) flowing into TOK/S;   GPU hub pulse rate + core = GPU util;
///   lit VRAM/RAM threads = used/total, their pulse rate = memory-controller / CPU load;   bridge pulses = PCIe RX/TX MB/s
///   (direction = RX RAM→VRAM, TX VRAM→RAM);   PREFILL (generation active, 0 tokens) = reverse flow + scan sweep;
///   terrain stipple density = GPU util, terrain drift speed = board power.
/// Rendered in software at device-pixel resolution on a private worker thread (linear-light float accumulation,
/// box-filtered anti-aliased lines, two-radius bloom on half/quarter buffers, sRGB LUT + dither), then copied into a
/// WriteableBitmap on the UI thread. Labels are a crisp vector layer redrawn only when their text changes.
/// </summary>
public sealed class SignalField : FrameworkElement, ILive
{
    // hub layout (fractions of the element): RAM, VRAM, GPU, TOK/S
    private static readonly float[] HubX = { 0.11f, 0.36f, 0.62f, 0.87f }, HubY = { 0.47f, 0.37f, 0.31f, 0.38f };
    private const int Ram = 0, Vram = 1, Gpu = 2, Tok = 3, Bridge = 4, BridgeN = 9, MaxPulses = 1400, LutN = 4096;
    private const float LutScale = 1024f; // LUT is indexed by sqrt(v): fine steps in the dark tail, no banding

    public double Fps { get; set; } = 30;
    public bool ShowLabels { get; set; } = true;
    public bool ShowRulers { get; set; } = true;
    /// <summary>Tiny hub names only (for small sizes where live labels do not fit).</summary>
    public bool ShowHubNames { get; set; }
    /// <summary>Thread count multiplier.</summary>
    public double Density { get; set; } = 1;
    /// <summary>Smoothed render cost per frame on the worker thread (ms).</summary>
    public double CostMs { get; private set; }
    public int BufferWidth => _bw;
    public int BufferHeight => _bh;
    /// <summary>Generation phase as seen by the last tick.</summary>
    public GenPhase Phase { get; private set; }

    /// <summary>IDLE / PREFILL (request active, no token yet) / WRITE. Backend state is 1 Hz, so a "GENERATING" status that
    /// outlives the last token tick by &lt;1.5 s is the tail of the finished request, not a new prefill.</summary>
    public static GenPhase PhaseOf(ITelemetryHub hub, double now, ref double lastLiveAt)
    {
        var g = hub.LiveGen;
        if (g != null) { lastLiveAt = now; return g.Tokens > 0 ? GenPhase.Write : GenPhase.Prefill; }
        var b = hub.Backend;
        return (b.ActiveRequests > 0 || b.Status == "GENERATING") && now - lastLiveAt > 1.5 ? GenPhase.Prefill : GenPhase.Idle;
    }

    // ---------- worker-owned simulation ----------
    private struct Strand { public int Hub, Rank; public float Sx, Sy, C1x, C1y, C2x, C2y, Ex, Ey, Z, Amp, Ph, Lum, Hw; }
    private struct Pulse { public int S; public float U, Spd, Lum; public sbyte Dir; public byte Kind; }
    private struct Inputs { public float Dt, RamF, VramF, Gpu, MemCtrl, Cpu, Power, Tps01, Rx, Tx; public int Tokens; public GenPhase Phase; }

    private Strand[] _strands = Array.Empty<Strand>();
    private readonly int[] _hubStart = new int[5], _hubCount = new int[5];
    private float[] _plx = Array.Empty<float>(), _ply = Array.Empty<float>();
    private int _segN = 24;
    private readonly Pulse[] _pulses = new Pulse[MaxPulses];
    private int _np;
    private readonly float[] _act = new float[4], _rate = new float[8];
    private float _tokE, _litRam, _litVram, _sway, _terr, _sweep = -1, _bridgeA;
    private uint _rng = 0x9E3779B9u;
    private Inputs _in;

    // ---------- buffers ----------
    private WriteableBitmap? _wb;
    private int _bw, _bh, _aw, _ah;
    private float _k = 1;
    private float[] _acc = Array.Empty<float>(), _h = Array.Empty<float>(), _q = Array.Empty<float>(), _tmp = Array.Empty<float>(), _row = Array.Empty<float>(), _up = Array.Empty<float>();
    private uint[] _px = Array.Empty<uint>();
    private static readonly ushort[] Lut = BuildLut();
    private static readonly byte[] Dither = BuildDither();

    // ---------- worker thread ----------
    private sealed class Worker { public readonly AutoResetEvent Go = new(false); public volatile bool Quit; }
    private Worker? _worker;
    private volatile bool _busy, _ready;
    private double _costRaw;

    // ---------- UI-side state ----------
    private readonly DrawingVisual _img = new(), _hud = new();
    private readonly VisualCollection _kids;
    private double _since = 1, _dpiX = 1, _dpiY = 1, _dip = 1, _lblSince = 1, _lastLiveAt = -10;
    private Size _drawnSize;
    private TokTick? _lastTick;
    private string _lastReq = "";
    private int _lastTok, _pendingTok;
    private readonly long[] _lblKey = { long.MinValue, long.MinValue, long.MinValue, long.MinValue, long.MinValue, long.MinValue };
    private readonly string[] _lbl = { "RAM –", "VRAM –", "GPU –", "WRITE –", "READ –", "PCIe –" };
    private bool _hudDirty = true;

    private static readonly TextCache LabelBright = new(Pal.MonoBold, 10.5, Pal.WhiteB);
    private static readonly TextCache HubName = new(Pal.MonoBold, 8.5, Pal.B(Pal.C("#B8B8B8")));
    private static readonly string[] HubNames = { "RAM", "VRAM", "GPU", "TOK" };
    private static readonly TextCache LabelDim = new(Pal.Mono, 9.5, Pal.B(Pal.C("#A8A8A8")));
    private static readonly Brush LabelBg = Pal.B(Color.FromArgb(0xB4, 0, 0, 0));
    private static readonly Pen RulerPen = Pal.P(Color.FromArgb(90, 255, 255, 255), 1), CrossPen = Pal.P(Color.FromArgb(150, 255, 255, 255), 1),
        LeaderPen = Pal.P(Color.FromArgb(70, 255, 255, 255), 1, Pal.DashKind.Dot);

    public SignalField()
    {
        _kids = new VisualCollection(this) { _img, _hud };
        _hud.CacheMode = new BitmapCache { SnapsToDevicePixels = true }; // labels change ≤5 Hz; the bitmap under them at 30 fps
        RenderOptions.SetBitmapScalingMode(_img, BitmapScalingMode.NearestNeighbor); // 1:1 device pixels
        IsHitTestVisible = false;
        Loaded += (_, _) => { var d = VisualTreeHelper.GetDpi(this); _dpiX = d.DpiScaleX; _dpiY = d.DpiScaleY; _dip = d.PixelsPerDip; _hudDirty = true; };
        Unloaded += (_, _) => StopWorker();
    }

    protected override int VisualChildrenCount => _kids.Count;
    protected override Visual GetVisualChild(int index) => _kids[index];
    protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi) { _dpiX = newDpi.DpiScaleX; _dpiY = newDpi.DpiScaleY; _dip = newDpi.PixelsPerDip; _hudDirty = true; base.OnDpiChanged(oldDpi, newDpi); }
    protected override void OnRender(DrawingContext dc) => dc.DrawRectangle(Pal.BlackB, null, new Rect(0, 0, ActualWidth, ActualHeight));

    private void StopWorker()
    {
        var w = _worker;
        if (w == null) return;
        _worker = null;
        w.Quit = true;
        w.Go.Set();
    }

    // =====================================================================
    // UI thread
    // =====================================================================
    public void Tick(double now, double dt)
    {
        var hub = Live.Hub;
        if (hub == null) return;
        Phase = PhaseOf(hub, now, ref _lastLiveAt);
        CountTokens(hub.LiveGen);

        _since += dt; _lblSince += dt;
        if (_since < 1 / Fps - 0.004 || ActualWidth < 16 || ActualHeight < 16) return;
        if (_busy) return; // worker still on the previous frame: drop this one
        double fdt = Math.Min(_since, 0.2);
        _since = 0;

        if (_ready)
        {
            _ready = false;
            Present();
            CostMs = CostMs * 0.9 + _costRaw * 0.1;
        }
        if (Ensure()) _hudDirty = true;

        var hw = hub.LatestHw;
        double vram = Ok(hw?.VramUsedGb), vramT = Math.Max(Ok(hw?.VramTotalGb), 0.1), ram = Ok(hw?.RamUsedGb), ramT = Math.Max(Ok(hw?.RamTotalGb), 1);
        double gpu = Ok(hw?.GpuUtil), tps = hub.CurrentTps, rx = Ok(hw?.PcieRxMBs), tx = Ok(hw?.PcieTxMBs);
        double plim = Ok(hw?.PowerLimitW);
        _in = new Inputs
        {
            Dt = (float)fdt, RamF = (float)(ram / ramT), VramF = (float)(vram / vramT), Gpu = (float)(gpu / 100), MemCtrl = (float)(Ok(hw?.MemCtrlUtil) / 100),
            Cpu = (float)(Ok(hw?.CpuPct) / 100), Power = plim > 0 ? (float)(Ok(hw?.PowerW) / plim) : 0, Tps01 = (float)Math.Min(tps / 80, 1),
            Rx = (float)rx, Tx = (float)tx, Tokens = Math.Min(_pendingTok, 24), Phase = Phase,
        };
        _pendingTok -= _in.Tokens;

        if (_worker == null)
        {
            var w = _worker = new Worker();
            new Thread(() => Run(w)) { IsBackground = true, Name = "SignalField", Priority = ThreadPriority.BelowNormal }.Start();
        }
        _busy = true;
        _worker.Go.Set();

        if (ShowLabels && _lblSince >= 0.2)
        {
            _lblSince = 0;
            var last = hub.Backend.Last;
            var lg = hub.LiveGen;
            // READ of the running request once its prompt is done (prompt tokens / TTFT), else the last request's
            double read = lg is { Tokens: > 0, PromptTokens: > 0, TtftMs: > 0 } ? lg.PromptTokens / (lg.TtftMs / 1000)
                : last != null && last.TokPerS < 5000 ? last.PrefillTokPerS : 0;
            Label(0, (long)Math.Round(ram * 10), () => "RAM " + Fmt.Num(ram, 1) + "/" + Fmt.Num(ramT, 0) + "G");
            Label(1, (long)Math.Round(vram * 10) * 1000 + (long)Math.Round(vramT * 10), () => "VRAM " + Fmt.Num(vram, 1) + "/" + Fmt.Num(vramT, 1) + "G");
            Label(2, (long)Math.Round(gpu), () => "GPU " + Fmt.Num(gpu, 0) + "%");
            if (Phase == GenPhase.Prefill)
            {
                int pt = hub.LiveGen?.PromptTokens ?? 0;
                Label(3, -1 - pt, () => pt > 0 ? "PREFILL " + Fmt.Num(pt, 0) + " TOK" : "PREFILL");
                Label(4, -1 - (long)Math.Round(read), () => read > 0 ? "READ ··· LAST " + Fmt.Num(read, 0) : "READ ···");
            }
            else
            {
                Label(3, (long)Math.Round(tps * 10), () => "WRITE " + Fmt.Num(tps, 1) + " TOK/S");
                Label(4, (long)Math.Round(read), () => read > 0 ? "READ " + Fmt.Num(read, 0) + " TOK/S" : "READ –");
            }
            Label(5, (long)Math.Round(rx / 10) * 1000000 + (long)Math.Round(tx / 10), () => "PCIe RX " + Fmt.Num(Math.Round(rx / 10) * 10, 0) + " // TX " + Fmt.Num(Math.Round(tx / 10) * 10, 0) + " MB/s");
        }
        if (_hudDirty || _drawnSize != RenderSize) DrawHud();
    }

    /// <summary>One pulse per real token: delta of TokTick.Tokens since the last tick of the same request.</summary>
    private void CountTokens(TokTick? g)
    {
        if (g == null || ReferenceEquals(g, _lastTick)) return;
        _lastTick = g;
        if (g.Req != _lastReq) { _lastReq = g.Req; _lastTok = 0; }
        int d = g.Tokens - _lastTok;
        _lastTok = g.Tokens;
        if (d > 0) _pendingTok = Math.Min(_pendingTok + d, 160); // backlog cap: joining mid-request or a hidden spell must not replay hundreds
    }

    private static double Ok(double? v) => v is double d && double.IsFinite(d) ? d : 0;

    private void Label(int i, long key, Func<string> text)
    {
        if (key == _lblKey[i]) return;
        _lblKey[i] = key;
        _lbl[i] = text();
        _hudDirty = true;
    }

    private unsafe void Present()
    {
        var wb = _wb;
        if (wb == null || wb.PixelWidth != _bw || wb.PixelHeight != _bh) return;
        wb.Lock();
        fixed (uint* src = _px)
        {
            byte* dst = (byte*)wb.BackBuffer;
            int stride = wb.BackBufferStride, rowBytes = _bw * 4;
            for (int y = 0; y < _bh; y++) Buffer.MemoryCopy(src + y * _bw, dst + y * stride, rowBytes, rowBytes);
        }
        wb.AddDirtyRect(new Int32Rect(0, 0, _bw, _bh));
        wb.Unlock();
    }

    /// <summary>(Re)allocates buffers for the current device-pixel size. Only called while the worker is idle.</summary>
    private bool Ensure()
    {
        double s = Math.Min(1, Math.Sqrt(2_000_000 / Math.Max(1, ActualWidth * _dpiX * ActualHeight * _dpiY))); // 4K guard
        int bw = Math.Max(16, (int)Math.Round(ActualWidth * _dpiX * s)), bh = Math.Max(16, (int)Math.Round(ActualHeight * _dpiY * s));
        if (bw == _bw && bh == _bh && _wb != null) return false;
        _bw = bw; _bh = bh;
        _aw = (bw + 3) & ~3; _ah = (bh + 3) & ~3; // accumulation buffer padded to a multiple of 4 so the pyramid halves exactly
        _k = Math.Clamp(bh / 360f, 0.4f, 2.2f);
        _acc = new float[_aw * _ah];
        _h = new float[_aw * _ah / 4];
        _q = new float[_aw * _ah / 16];
        _tmp = new float[_aw * _ah / 4];
        _row = new float[_aw];
        _up = new float[_aw];
        _px = new uint[bw * bh];
        _wb = new WriteableBitmap(bw, bh, 96 * _dpiX, 96 * _dpiY, PixelFormats.Bgr32, null);
        _np = 0;
        BuildStrands();
        _drawnSize = default;
        return true;
    }

    private void BuildStrands()
    {
        var r = new Random(7);
        int perHub = (int)Math.Clamp(_bw * 0.06 * Density, 10, 80);
        int n = perHub * 4 + BridgeN, idx = 0;
        _segN = Math.Clamp(_bw / 28, 12, 32);
        _strands = new Strand[n];
        _plx = new float[n * (_segN + 1)]; _ply = new float[n * (_segN + 1)];
        float bw = _bw, bh = _bh;
        for (int h = 0; h < 4; h++)
        {
            _hubStart[h] = idx; _hubCount[h] = perHub;
            float hx = HubX[h] * bw, hy = HubY[h] * bh;
            for (int i = 0; i < perHub; i++, idx++)
            {
                float z = (float)r.NextDouble();
                // roots spread across the whole terrain, nearer threads (z→1) root lower: cheap perspective
                float sx = Math.Clamp(hx + (float)((r.NextDouble() + r.NextDouble() - 1) * 0.5 * bw), 0.01f * bw, 0.99f * bw), sy = (0.74f + 0.17f * z + (float)r.NextDouble() * 0.03f) * bh;
                _strands[idx] = new Strand
                {
                    Hub = h, Rank = i, Sx = sx, Sy = sy, Ex = hx, Ey = hy, Z = z,
                    C1x = sx + (float)((r.NextDouble() * 2 - 1) * 0.14 * bw), C1y = (float)((0.58 + r.NextDouble() * 0.14) * bh),
                    C2x = hx + (float)((r.NextDouble() * 2 - 1) * 0.16 * bw), C2y = (float)((0.47 + r.NextDouble() * 0.12) * bh),
                    Amp = (float)((0.003 + r.NextDouble() * 0.010) * bw), Ph = (float)(r.NextDouble() * Math.Tau),
                    Lum = 0.12f + 0.88f * z * z, Hw = (0.28f + 0.5f * z) * (0.75f + 0.25f * _k),
                };
            }
        }
        // PCIe bridge: a hanging bundle between the RAM and VRAM hubs
        _hubStart[Bridge] = idx; _hubCount[Bridge] = BridgeN;
        float x0 = HubX[Ram] * bw, y0 = HubY[Ram] * bh, x1 = HubX[Vram] * bw, y1 = HubY[Vram] * bh, dx = x1 - x0;
        for (int i = 0; i < BridgeN; i++, idx++)
        {
            float sag = (0.06f + 0.022f * i) * bh, z = 0.35f + 0.65f * (float)r.NextDouble();
            _strands[idx] = new Strand
            {
                Hub = Bridge, Rank = i, Sx = x0, Sy = y0, Ex = x1, Ey = y1, Z = z,
                C1x = x0 + dx * 0.28f, C1y = y0 + sag, C2x = x1 - dx * 0.28f, C2y = y1 + sag,
                Amp = (float)((0.002 + r.NextDouble() * 0.004) * bw), Ph = (float)(r.NextDouble() * Math.Tau),
                Lum = 0.6f + 0.4f * z, Hw = (0.36f + 0.3f * z) * (0.75f + 0.25f * _k),
            };
        }
    }

    // =====================================================================
    // Worker thread
    // =====================================================================
    private void Run(Worker w)
    {
        while (true)
        {
            w.Go.WaitOne();
            if (w.Quit) return;
            long t0 = Stopwatch.GetTimestamp();
            try { Simulate(_in); Render(); }
            catch (Exception ex) { AppSettings.LogError(ex); }
            _costRaw = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            _ready = true;
            _busy = false;
        }
    }

    private uint Rnd() { uint x = _rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return _rng = x; }
    private float Rnd01() => (Rnd() >> 8) * (1f / 16777216f);

    private void Simulate(in Inputs p)
    {
        float dt = p.Dt, e = MathF.Min(1, dt * 4);
        _act[Ram] += (p.RamF - _act[Ram]) * e; _act[Vram] += (p.VramF - _act[Vram]) * e;
        _act[Gpu] += (Math.Clamp(p.Gpu, 0, 1) - _act[Gpu]) * e; _act[Tok] += (p.Tps01 - _act[Tok]) * e;
        _litRam += (Math.Clamp(p.RamF, 0, 1) - _litRam) * e; _litVram += (Math.Clamp(p.VramF, 0, 1) - _litVram) * e;
        float traffic = MathF.Min(1, MathF.Log2(1 + (p.Rx + p.Tx) / 16f) / 8f);
        _bridgeA += (traffic - _bridgeA) * e;
        _tokE *= MathF.Exp(-dt * 5);
        _sway += dt * (0.25f + 0.9f * _act[Gpu]);
        _terr += dt * (0.15f + 1.6f * Math.Clamp(p.Power, 0, 1));
        if (p.Phase == GenPhase.Prefill) _sweep = _sweep < 0 ? 0 : (_sweep + dt * 0.9f) % 1.15f; else _sweep = -1;

        // move pulses; arrivals at the TOK/S hub flash its core
        for (int i = 0; i < _np;)
        {
            ref var q = ref _pulses[i];
            q.U += q.Dir * q.Spd * dt;
            if (q.U > 1.05f || q.U < -0.05f)
            {
                if (q.Kind == 0) _tokE = MathF.Min(1.5f, _tokE + 0.07f);
                _pulses[i] = _pulses[--_np];
                continue;
            }
            i++;
        }

        // spawn: tokens are counted, everything else is a rate
        for (int i = 0; i < p.Tokens; i++) Spawn(0, Tok, _hubCount[Tok], 1, 1.05f, 0.85f + 0.4f * Rnd01());
        Rate(1, 55 * _act[Gpu], Gpu, _hubCount[Gpu], 1, 0.55f, 0.7f);
        Rate(2, 30 * p.MemCtrl, Vram, LitCount(_litVram, Vram), 1, 0.42f, 0.55f);
        Rate(3, 22 * p.Cpu, Ram, LitCount(_litRam, Ram), 1, 0.38f, 0.5f);
        Rate(4, p.Phase == GenPhase.Prefill ? 45 * MathF.Max(0.35f, p.Gpu) : 0, Tok, _hubCount[Tok], -1, 0.62f, 1.3f);
        Rate(5, p.Rx > 1 ? 5 * MathF.Log2(1 + p.Rx / 16f) : 0, Bridge, BridgeN, 1, 0.9f, 0.9f);
        Rate(6, p.Tx > 1 ? 5 * MathF.Log2(1 + p.Tx / 16f) : 0, Bridge, BridgeN, -1, 0.75f, 0.9f);

        void Rate(int slot, float perSec, int hub, int count, sbyte dir, float lum, float spd)
        {
            _rate[slot] += perSec * dt;
            if (perSec <= 0) _rate[slot] = 0;
            int n = Math.Min((int)_rate[slot], 12);
            _rate[slot] -= (int)_rate[slot];
            for (int i = 0; i < n; i++) Spawn((byte)slot, hub, count, dir, lum, spd * (0.8f + 0.4f * Rnd01()));
        }
    }

    private int LitCount(float lit, int hub) => (int)MathF.Ceiling(lit * _hubCount[hub]);

    private void Spawn(byte kind, int hub, int count, sbyte dir, float lum, float spd)
    {
        if (_np >= MaxPulses || count <= 0) return;
        int s = _hubStart[hub] + (int)(Rnd() % (uint)Math.Min(count, _hubCount[hub]));
        _pulses[_np++] = new Pulse { S = s, U = dir > 0 ? 0 : 1, Dir = dir, Spd = spd, Lum = lum, Kind = kind };
    }

    // ---------- additive field (linear light) ----------
    private void Render()
    {
        Array.Clear(_acc);
        int bw = _bw, bh = _bh;
        float k = _k, gpuA = _act[Gpu];

        Terrain(bw, bh, k, gpuA);

        // threads: evaluate each bezier once into the polyline cache (also used to place pulses), draw with AA box filter
        int N = _segN, stride = N + 1;
        float sw = 0.35f + 0.65f * gpuA;
        for (int s = 0; s < _strands.Length; s++)
        {
            ref var th = ref _strands[s];
            float sway = th.Amp * sw * MathF.Sin(_sway + th.Ph);
            float c1x = th.C1x + sway, c2x = th.C2x - sway, c2y = th.C2y + sway * 0.5f;
            int o = s * stride;
            for (int i = 0; i <= N; i++)
            {
                float u = i / (float)N, v = 1 - u, a = v * v * v, b = 3 * v * v * u, c = 3 * v * u * u, d = u * u * u;
                _plx[o + i] = a * th.Sx + b * c1x + c * c2x + d * th.Ex;
                _ply[o + i] = a * th.Sy + b * th.C1y + c * c2y + d * th.Ey;
            }
            float lum = th.Lum * StrandGain(th.Hub, th.Rank);
            if (lum < 0.004f) continue;
            for (int i = 0; i < N; i++) Seg(_plx[o + i], _ply[o + i], _plx[o + i + 1], _ply[o + i + 1], lum, th.Hw);
        }

        // pulses: bright head + short fading tail along the thread
        for (int i = 0; i < _np; i++)
        {
            ref var q = ref _pulses[i];
            float u = Math.Clamp(q.U, 0, 1), tail = q.Kind == 0 ? 0.07f : 0.05f;
            At(q.S, u, out float hx, out float hy);
            float px = hx, py = hy, depth = 0.55f + 0.45f * _strands[q.S].Z;
            for (int j = 1; j <= 4; j++)
            {
                float uu = u - q.Dir * tail * j / 4;
                if (uu < 0 || uu > 1) break;
                At(q.S, uu, out float x, out float y);
                Seg(px, py, x, y, q.Lum * depth * 1.6f * (1 - j * 0.22f), 0.45f);
                px = x; py = y;
            }
            Dot(hx, hy, q.Lum * depth * (q.Kind == 0 ? 3.2f : 2.2f), (q.Kind == 0 ? 2.3f : 1.8f) * MathF.Max(0.8f, k));
        }

        // hub cores: radius/brightness = the hub's own metric
        for (int h = 0; h < 4; h++)
        {
            float a = h == Tok ? MathF.Min(1.3f, 0.3f * _act[Tok] + _tokE) : _act[h];
            float x = HubX[h] * bw, y = HubY[h] * bh;
            Dot(x, y, 0.35f + 1.1f * a, (7 + 13 * a) * k);
            Dot(x, y, 1.6f + 2.5f * a, (2.2f + 2.8f * a) * MathF.Max(0.7f, k));
        }

        // PREFILL: a scan sweep crossing the field
        if (_sweep >= 0)
        {
            int sx = (int)(_sweep * bw), y0 = (int)(0.12f * bh), y1 = (int)(0.95f * bh);
            for (int c = 0; c < (int)(40 * k) + 2; c++)
            {
                int x = sx - c;
                if (x < 0 || x >= bw) continue;
                float w = c == 0 ? 0.55f : 0.14f * MathF.Exp(-c / (10 * k));
                for (int y = y0; y < y1; y++) _acc[y * _aw + x] += w;
            }
        }

        Composite();
    }

    private float StrandGain(int hub, int rank) => hub switch
    {
        Ram => Lit(_litRam, Ram, rank),
        Vram => Lit(_litVram, Vram, rank),
        Gpu => 0.05f + 0.42f * _act[Gpu],
        Tok => 0.05f + 0.42f * MathF.Min(1, _act[Tok] + 0.5f * _tokE),
        _ => 0.10f + 0.75f * _bridgeA,
    };

    private float Lit(float lit, int hub, int rank) => 0.02f + 0.30f * Math.Clamp(lit * _hubCount[hub] - rank, 0, 1);

    private void At(int s, float u, out float x, out float y)
    {
        float f = u * _segN;
        int i = Math.Min((int)f, _segN - 1), o = s * (_segN + 1) + i;
        f -= i;
        x = _plx[o] + (_plx[o + 1] - _plx[o]) * f;
        y = _ply[o] + (_ply[o + 1] - _ply[o]) * f;
    }

    private void Terrain(int bw, int bh, float k, float gpuA)
    {
        // contour lines: far rows (top) are dimmer and closer together
        for (int row = 0; row < 9; row++)
        {
            float z = row / 8f, y0 = (0.765f + 0.21f * z * z) * bh, lum = 0.05f + 0.13f * z;
            float step = 5 * k, px = 0, py = y0 + Wave(0, row, k);
            for (float x = step; x <= bw + step; x += step)
            {
                float y = y0 + Wave(x, row, k);
                Seg(px, py, x, y, lum, 0.32f);
                px = x; py = y;
            }
        }
        // stipple grain: jittered single-pixel dots whose density follows a drifting height field × GPU util
        int sy0 = (int)(0.60f * bh), sy1 = (int)(0.985f * bh);
        float gain = 0.25f + 0.75f * gpuA, t = _terr;
        for (int gy = sy0; gy < sy1; gy += 3)
        {
            float zy = (gy - sy0) / (float)(sy1 - sy0), lum = 0.1f + 0.36f * zy;
            for (int gx = 0; gx < bw; gx += 3)
            {
                uint hsh = (uint)(gx * 73856093 ^ gy * 19349663);
                hsh ^= hsh >> 13; hsh *= 0x5bd1e995; hsh ^= hsh >> 15;
                float dens = (0.5f + 0.5f * MathF.Sin(gx / (37f * k) + t * 0.7f) * MathF.Cos(gy / (11f * k) - t * 0.45f + gx / (61f * k))) * gain * (0.3f + 0.7f * zy);
                if ((hsh & 1023) * (1 / 1023f) >= dens * 0.6f) continue;
                Splat(gx + ((hsh >> 10) & 7) * 0.375f, gy + ((hsh >> 13) & 7) * 0.375f, lum);
            }
        }
    }

    private float Wave(float x, int row, float k) => k * (3.5f * MathF.Sin(x / (29 * k) + _terr * 0.5f + row * 1.3f) + 1.6f * MathF.Sin(x / (11 * k) - _terr + row));

    /// <summary>Anti-aliased segment: exact 1-D box coverage across the minor axis (sampled at pixel centres along the major
    /// axis, half-open so joints of a polyline are not double-counted). <paramref name="hw"/> = half width in pixels.</summary>
    private void Seg(float x0, float y0, float x1, float y1, float lum, float hw)
    {
        float dx = x1 - x0, dy = y1 - y0;
        bool steep = MathF.Abs(dy) > MathF.Abs(dx);
        if (steep) { (x0, y0) = (y0, x0); (x1, y1) = (y1, x1); (dx, dy) = (dy, dx); }
        if (dx < 0) { (x0, x1) = (x1, x0); (y0, y1) = (y1, y0); dx = -dx; dy = -dy; }
        if (dx < 1e-4f) return;
        float m = dy / dx, h = hw * MathF.Sqrt(1 + m * m);
        int majLen = steep ? _bh : _bw, minLen = steep ? _bw : _bh;
        int a0 = Math.Max(0, (int)MathF.Ceiling(x0 - 0.5f)), a1 = Math.Min(majLen, (int)MathF.Ceiling(x1 - 0.5f));
        var acc = _acc;
        int aw = _aw;
        for (int a = a0; a < a1; a++)
        {
            float c = y0 + (a + 0.5f - x0) * m, lo = c - h, hi = c + h;
            int p0 = Math.Max(0, (int)MathF.Floor(lo)), p1 = Math.Min(minLen - 1, (int)MathF.Floor(hi));
            for (int p = p0; p <= p1; p++)
            {
                float cov = MathF.Min(p + 1, hi) - MathF.Max(p, lo);
                if (cov <= 0) continue;
                if (steep) acc[a * aw + p] += lum * cov; else acc[p * aw + a] += lum * cov;
            }
        }
    }

    private void Splat(float x, float y, float w)
    {
        x -= 0.5f; y -= 0.5f;
        int ix = (int)MathF.Floor(x), iy = (int)MathF.Floor(y);
        if (ix < 0 || iy < 0 || ix >= _bw - 1 || iy >= _bh - 1) return;
        float fx = x - ix, fy = y - iy;
        int i = iy * _aw + ix;
        _acc[i] += w * (1 - fx) * (1 - fy);
        _acc[i + 1] += w * fx * (1 - fy);
        _acc[i + _aw] += w * (1 - fx) * fy;
        _acc[i + _aw + 1] += w * fx * fy;
    }

    /// <summary>Smooth radial splat, (1-d²/r²)² falloff, sampled at pixel centres.</summary>
    private void Dot(float cx, float cy, float lum, float r)
    {
        if (r <= 0.3f || lum <= 0) return;
        int x0 = Math.Max(0, (int)(cx - r)), x1 = Math.Min(_bw - 1, (int)(cx + r) + 1), y0 = Math.Max(0, (int)(cy - r)), y1 = Math.Min(_bh - 1, (int)(cy + r) + 1);
        float inv2 = 1 / (r * r);
        for (int y = y0; y <= y1; y++)
        {
            float dy = y + 0.5f - cy, dy2 = dy * dy;
            int row = y * _aw;
            for (int x = x0; x <= x1; x++)
            {
                float dx = x + 0.5f - cx, f = 1 - (dx * dx + dy2) * inv2;
                if (f > 0) _acc[row + x] += lum * f * f;
            }
        }
    }

    // ---------- bloom pyramid + tone map ----------
    private const float TightW = 0.7f, WideW = 0.45f;

    private unsafe void Composite()
    {
        int aw = _aw, ah = _ah, hw = aw / 2, hh = ah / 2, qw = hw / 2, qh = hh / 2;
        Down(_acc, aw, _h, hw, hh);
        Down(_h, hw, _q, qw, qh);
        BoxBlur(_h, _tmp, hw, hh, 1); BoxBlur(_h, _tmp, hw, hh, 1);      // tight core glow  (σ ≈ 2.3 px)
        int wr = Math.Clamp((int)MathF.Round(4 * _k), 2, 6);              // wide bloom (σ ≈ 15 px at 360 px tall)
        BoxBlur(_q, _tmp, qw, qh, wr); BoxBlur(_q, _tmp, qw, qh, wr);
        for (int i = 0; i < hw * hh; i++) _h[i] *= TightW;
        UpRows(_q, qw, qh, _h, WideW);

        // final: full-res = sharp + upsampled glow, tone-mapped via sRGB LUT with ordered dither
        int bw = _bw, bh = _bh;
        var row = _row;
        int* idx = stackalloc int[8];
        fixed (float* acc = _acc, h = _h, up = _up)
        fixed (uint* px = _px)
        fixed (ushort* lut = Lut)
        fixed (byte* dith = Dither)
        {
            for (int y = 0; y < bh; y++)
            {
                int j = y >> 1, jo = Math.Clamp(j + ((y & 1) == 0 ? -1 : 1), 0, hh - 1);
                float* r0 = h + j * hw, r1 = h + jo * hw;
                for (int i = 0; i < hw; i++) row[i] = 0.75f * r0[i] + 0.25f * r1[i];
                for (int i = 0; i < hw; i++)
                {
                    float c = row[i];
                    up[2 * i] = 0.75f * c + 0.25f * row[Math.Max(i - 1, 0)];
                    up[2 * i + 1] = 0.75f * c + 0.25f * row[Math.Min(i + 1, hw - 1)];
                }
                float* a = acc + y * aw;
                uint* o = px + y * bw;
                byte* dr = dith + ((y & 63) << 6);
                int x = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var scale = Vector256.Create(LutScale);
                    var hiIdx = Vector256.Create(LutN - 1);
                    for (; x + 8 <= bw; x += 8)
                    {
                        var v = Vector256.Load(a + x) + Vector256.Load(up + x);
                        var li = Vector256.Max(Vector256.Min(Vector256.ConvertToInt32(Vector256.Sqrt(v) * scale), hiIdx), Vector256<int>.Zero);
                        li.Store(idx);
                        for (int n = 0; n < 8; n++)
                        {
                            uint g = (uint)(lut[idx[n]] + dr[(x + n) & 63]) >> 4;
                            o[x + n] = 0xFF000000u | g * 0x010101u;
                        }
                    }
                }
                for (; x < bw; x++)
                {
                    int li = (int)(MathF.Sqrt(a[x] + up[x]) * LutScale);
                    if (li >= LutN) li = LutN - 1;
                    uint g = (uint)(lut[li] + dr[x & 63]) >> 4;
                    o[x] = 0xFF000000u | g * 0x010101u;
                }
            }
        }
    }

    private static void Down(float[] src, int sw, float[] dst, int dw, int dh)
    {
        for (int y = 0; y < dh; y++)
        {
            int a = 2 * y * sw, b = a + sw, o = y * dw;
            for (int x = 0; x < dw; x++, a += 2, b += 2) dst[o + x] = 0.25f * (src[a] + src[a + 1] + src[b] + src[b + 1]);
        }
    }

    /// <summary>dst (2sw × 2sh) += w · bilinear 2× upsample of src.</summary>
    private void UpRows(float[] src, int sw, int sh, float[] dst, float w)
    {
        int dw = sw * 2;
        var row = _row;
        for (int y = 0; y < sh * 2; y++)
        {
            int j = y >> 1, jo = Math.Clamp(j + ((y & 1) == 0 ? -1 : 1), 0, sh - 1);
            for (int i = 0; i < sw; i++) row[i] = 0.75f * src[j * sw + i] + 0.25f * src[jo * sw + i];
            int o = y * dw;
            for (int i = 0; i < sw; i++)
            {
                float c = row[i], l = row[Math.Max(i - 1, 0)], r = row[Math.Min(i + 1, sw - 1)];
                dst[o + 2 * i] += w * (0.75f * c + 0.25f * l);
                dst[o + 2 * i + 1] += w * (0.75f * c + 0.25f * r);
            }
        }
    }

    private static void BoxBlur(float[] buf, float[] tmp, int w, int h, int r)
    {
        float inv = 1f / (2 * r + 1);
        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            float s = 0;
            for (int k = -r; k <= r; k++) s += buf[row + Math.Clamp(k, 0, w - 1)];
            for (int x = 0; x < w; x++)
            {
                tmp[row + x] = s * inv;
                s += buf[row + Math.Min(x + r + 1, w - 1)] - buf[row + Math.Max(x - r, 0)];
            }
        }
        for (int x = 0; x < w; x++)
        {
            float s = 0;
            for (int k = -r; k <= r; k++) s += tmp[Math.Clamp(k, 0, h - 1) * w + x];
            for (int y = 0; y < h; y++)
            {
                buf[y * w + x] = s * inv;
                s += tmp[Math.Min(y + r + 1, h - 1) * w + x] - tmp[Math.Max(y - r, 0) * w + x];
            }
        }
    }

    /// <summary>sqrt-indexed: exposure shoulder (1-e^-v) then sRGB encode, as 12.4 fixed point for dithered quantisation.</summary>
    private static ushort[] BuildLut()
    {
        var lut = new ushort[LutN];
        for (int i = 0; i < LutN; i++)
        {
            double v = (i / (double)LutScale) * (i / (double)LutScale), l = 1 - Math.Exp(-v * 1.35);
            double s = l <= 0.0031308 ? 12.92 * l : 1.055 * Math.Pow(l, 1 / 2.4) - 0.055;
            lut[i] = (ushort)Math.Clamp(Math.Round(s * 255 * 16), 0, 255 * 16);
        }
        return lut;
    }

    /// <summary>64×64 ordered (Bayer) dither in 1/16 LSB steps: breaks up 8-bit banding in the bloom tails.</summary>
    private static byte[] BuildDither()
    {
        var d = new byte[64 * 64];
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
            {
                int v = 0, xy = x ^ y;
                for (int b = 0; b < 6; b++) v |= (((xy >> b) & 1) << (2 * (5 - b) + 1)) | (((y >> b) & 1) << (2 * (5 - b)));
                d[y * 64 + x] = (byte)(v * 16 / 4096); // 0..15
            }
        return d;
    }

    // =====================================================================
    // vector layer: bitmap placement, rulers, crosshairs, live hub labels
    // =====================================================================
    private void DrawHud()
    {
        _hudDirty = false;
        double w = ActualWidth, h = ActualHeight;
        if (_drawnSize != RenderSize)
        {
            _drawnSize = RenderSize;
            using var d = _img.RenderOpen();
            if (_wb != null) d.DrawImage(_wb, new Rect(0, 0, w, h));
        }
        using var dc = _hud.RenderOpen();
        if (ShowRulers)
        {
            int i = 0;
            for (double y = 6; y < h - 4; y += 6, i++)
            {
                double yy = Math.Round(y) + 0.5, len = i % 5 == 0 ? 6 : 2.5;
                dc.DrawLine(RulerPen, new Point(0, yy), new Point(len, yy));
                dc.DrawLine(RulerPen, new Point(w - len, yy), new Point(w, yy));
            }
        }
        if (ShowHubNames && !ShowLabels)
            for (int i = 0; i < 4; i++)
            {
                var ft = HubName.Get(HubNames[i], _dip);
                double hx = HubX[i] * w, hy = HubY[i] * h;
                dc.DrawText(ft, new Point(Math.Round(Math.Clamp(hx - ft.Width / 2, 2, w - ft.Width - 2)), Math.Round(hy - 7 - ft.Height)));
            }
        if (!ShowLabels) return;
        double off = 11;
        for (int i = 0; i < 4; i++)
        {
            double hx = Math.Round(HubX[i] * w) + 0.5, hy = Math.Round(HubY[i] * h) + 0.5;
            dc.DrawLine(CrossPen, new Point(hx - off - 7, hy), new Point(hx - off, hy));
            dc.DrawLine(CrossPen, new Point(hx + off, hy), new Point(hx + off + 7, hy));
            dc.DrawLine(CrossPen, new Point(hx, hy + off), new Point(hx, hy + off + 7));
            var ft = LabelBright.Get(_lbl[i], _dip);
            double top = hy - off - 6 - ft.Height;
            if (i == Tok)
            {
                var sub = LabelDim.Get(_lbl[4], _dip);
                top -= sub.Height;
                Text(dc, sub, hx, top + ft.Height, w);
            }
            Text(dc, ft, hx, top, w);
        }
        // bridge label under the lowest bridge thread's midpoint (buffer px → DIP)
        if (_strands.Length > 0 && _bh > 0)
        {
            ref var b = ref _strands[_hubStart[Bridge] + BridgeN - 1];
            double sx = w / _bw, sy = h / _bh;
            double mx = (0.125 * (b.Sx + 3 * b.C1x + 3 * b.C2x + b.Ex)) * sx, my = (0.125 * (b.Sy + 3 * b.C1y + 3 * b.C2y + b.Ey)) * sy;
            var ft = LabelDim.Get(_lbl[5], _dip);
            dc.DrawLine(LeaderPen, new Point(Math.Round(mx) + 0.5, my + 3), new Point(Math.Round(mx) + 0.5, my + 12));
            Text(dc, ft, mx, my + 13, w);
        }
    }

    private static void Text(DrawingContext dc, FormattedText ft, double cx, double top, double w)
    {
        double lx = Math.Round(Math.Clamp(cx - ft.Width / 2, 10, w - ft.Width - 10)), ty = Math.Round(top);
        dc.DrawRectangle(LabelBg, null, new Rect(lx - 3, ty, ft.Width + 6, ft.Height));
        dc.DrawText(ft, new Point(lx, ty));
    }
}
