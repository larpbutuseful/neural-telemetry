using System.Numerics;
using NeuralTelemetry.Core;

namespace NeuralTelemetry.Controls.Neural;

public sealed record ModelItem(string Name, double SizeGb, bool Active, string Provider);
public sealed record ProcItem(string Name, double VramGb);

/// <summary>Slow-changing facts, rebuilt once per second on the UI thread and never modified afterwards. Lists can be empty.</summary>
public sealed record StageData(
    string Model, string Params, string Quant, string Provider,          // loaded model, "" when none is in memory
    double ModelVramGb, double ModelRamGb, bool SplitKnown,              // split is meaningful only when SplitKnown
    IReadOnlyList<ModelItem> Models, IReadOnlyList<string> Servers, IReadOnlyList<ProcItem> Procs, IReadOnlyList<GpuInfo> Gpus,
    IReadOnlyList<GenRecord> Recent,                                     // newest first
    float[] TpsHistory, float[] GpuHistory,                              // last 60 s, 120 points, oldest first (tok/s and 0..100 %)
    string Cpu, string Gpu)
{
    public IReadOnlyList<MachineInfo> Machines { get; init; } = [];        // every PC on the user's network, this one first
    public static readonly StageData Empty = new("", "", "", "", 0, 0, false, [], [], [], [], [], new float[120], new float[120], "", "");
}

/// <summary>Live values for one frame. Loads are 0..1 and already smoothed. A sensor that does not exist reads 0 and its Has… flag is false.</summary>
public struct Frame
{
    public double T;                    // seconds since the stage started
    public float Dt, Age;               // seconds since the last frame / since this scene was shown (use Age for the entrance)
    public float Gpu, Vram, Ram, MemCtrl, Cpu, Power, Pcie;
    public double VramGb, VramTotalGb, RamGb, RamTotalGb, TempC, PowerW, RxMBs, TxMBs, Tps, AvgTps;
    public bool HasGpu, HasTemp, HasPower, HasPcie;
    /// <summary>Tokens generated since the last frame: one visible event each.</summary>
    public int Tokens;
    public int TotalTokens, PromptTokens; // of the running request
    public GenPhase Phase;
    /// <summary>Camera offsets from dragging, and zoom from the wheel (1 = default).</summary>
    public float Yaw, Pitch, Zoom;
    public StageData Data;
}

/// <summary>One full-area animation. It can be created on any thread; afterwards only its stage's worker thread uses it.</summary>
public abstract class Scene
{
    /// <summary>Legend shown under the picture: what the moving parts measure.</summary>
    public abstract string Legend { get; }
    /// <summary>Called before the first frame and whenever the surface size changes.</summary>
    public virtual void Resize(Surface s) { }
    public abstract void Draw(Surface s, in Frame f);

    // ---------- helpers ----------
    protected Random Rng { get; } = new(7);
    protected float R01() => (float)Rng.NextDouble();
    protected float R11() => (float)(Rng.NextDouble() * 2 - 1);
    protected Vector3 RandDir()
    {
        float z = R11(), a = R01() * MathF.Tau, r = MathF.Sqrt(1 - z * z);
        return new Vector3(r * MathF.Cos(a), z, r * MathF.Sin(a));
    }
    protected static float Smooth(float a, float b, float x) { x = Math.Clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); }
    /// <summary>Turns a rate per second into a whole number of events for this frame.</summary>
    protected int Events(float perSec, float dt) { float n = perSec * dt; return (int)n + (R01() < n - (int)n ? 1 : 0); }
    protected static string Short(string model, int max = 26)
    {
        if (model.EndsWith(":latest", StringComparison.Ordinal)) model = model[..^7];
        return model.Length <= max ? model : model[..(max - 1)] + "…";
    }
}
