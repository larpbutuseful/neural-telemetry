using System.IO;
using System.Text.Json;
using System.Windows;
using NeuralTelemetry.Controls;
using NeuralTelemetry.Core;

namespace NeuralTelemetry;

public partial class App : Application
{
    public static ITelemetryHub Hub { get; private set; } = null!;
    public static AppSettings Settings { get; private set; } = new();

    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        // A monitor should never die on a UI glitch: log it and keep running.
        DispatcherUnhandledException += (_, ex) => { AppSettings.LogError(ex.Exception); ex.Handled = true; };
        string? demo = e.Args.FirstOrDefault(a => a.StartsWith("--demo", StringComparison.OrdinalIgnoreCase)); // --demo or --demo=lab
        bool widget = e.Args.Any(a => a.Equals("--widget", StringComparison.OrdinalIgnoreCase));

        Settings = AppSettings.Load();
        Live.Smooth = Settings.Smooth;
        Live.ShowFill = Settings.ShowFill;
        Live.MaxFps = Settings.MaxFps;

        Hub = demo != null ? new DemoHub(demo.Split('=').ElementAtOrDefault(1) ?? "") : new TelemetryHub(Settings.Gpu);
        Live.Hub = Hub;
        Hub.Start();

        if (widget) ShowWidget();
        else
        {
            ShowMain();
            if (Settings.WidgetAtStartup) ShowWidget();
        }
    }

    public static void ShowMain()
    {
        var w = Current.Windows.OfType<MainWindow>().FirstOrDefault() ?? new MainWindow();
        if (!w.IsVisible) w.Show();
        if (w.WindowState == WindowState.Minimized) w.WindowState = WindowState.Normal;
        w.Activate();
    }

    public static void ShowWidget()
    {
        var w = Current.Windows.OfType<WidgetWindow>().FirstOrDefault() ?? new WidgetWindow();
        if (!w.IsVisible) w.Show();
        w.Activate();
    }

    public static void ToggleWidget()
    {
        var w = Current.Windows.OfType<WidgetWindow>().FirstOrDefault();
        if (w != null) w.Close(); else ShowWidget();
    }

    protected override void OnExit(ExitEventArgs e)
    {
        Settings.Save();
        try { Hub?.Dispose(); } catch { /* shutting down */ }
        base.OnExit(e);
    }
}

/// <summary>User preferences, persisted to %APPDATA%\NeuralTelemetry\settings.json.</summary>
public sealed class AppSettings
{
    public int ChartWindow { get; set; } = 60;
    public int MaxFps { get; set; } = 60;   // 0 = monitor refresh rate
    public bool Smooth { get; set; } = true;
    public bool ShowFill { get; set; } = true;
    public string Scene { get; set; } = "BRAIN";   // animation on the dashboard and on the NEURAL page
    public bool AutoScene { get; set; }            // change it every 20 seconds
    public string Gpu { get; set; } = "";   // name of the monitored GPU, "" = automatic
    public bool AlwaysOnTop { get; set; }
    public bool WidgetAtStartup { get; set; }
    public double WidgetOpacity { get; set; } = 0.94;
    public double? WidgetLeft { get; set; }
    public double? WidgetTop { get; set; }

    private static string PathFile => System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "NeuralTelemetry", "settings.json");

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(PathFile)) return JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(PathFile)) ?? new();
        }
        catch { /* corrupt file → defaults */ }
        return new();
    }

    public static void LogError(Exception ex)
    {
        try
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(PathFile)!);
            File.AppendAllText(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(PathFile)!, "error.log"), $"{DateTime.Now:O} {ex}{Environment.NewLine}");
        }
        catch { /* best effort */ }
    }

    public void Save()
    {
        try
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(PathFile)!);
            File.WriteAllText(PathFile, JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch { /* best effort */ }
    }
}
