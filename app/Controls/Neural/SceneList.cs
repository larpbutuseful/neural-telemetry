namespace NeuralTelemetry.Controls.Neural;

/// <summary>The scenes the user can choose, in order. To add one, write a <see cref="Scene"/> and list it here.</summary>
public static class SceneList
{
    /// <summary>The original monochrome view, drawn by <see cref="SignalField"/>.</summary>
    public const string Signal = "SIGNAL";

    public static readonly (string Name, Func<Scene>? Create)[] All =
    {
        ("BRAIN", () => new BrainScene()), ("LAYERS", () => new LayersScene()), ("NERVES", () => new NerveScene()), ("PIPELINE", () => new ColumnsScene()),
        ("WIRES", () => new WiresScene()), ("ORBIT", () => new OrbitScene()), ("TORUS", () => new TextTorusScene()), ("TERRAIN", () => new TerrainScene()),
        ("FIELD", () => new FieldScene()), ("SWARM", () => new SwarmScene()), ("CITY", () => new CityScene()), ("WHEEL", () => new WheelScene()),
        ("SPHERES", () => new SpheresScene()), ("CLUSTER", () => new ClusterScene()), (Signal, null),
    };

    public static int IndexOf(string name) => Math.Max(0, Array.FindIndex(All, s => s.Name == name));
}
