using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Text.Json;

namespace NeuralTelemetry.Core;

/// <summary>
/// WebSocket client for the backend. Reconnects every 1 s; launches the backend whenever
/// nothing answers, and stops the one it launched on exit. Events are raised on a thread-pool thread.
/// </summary>
public sealed class BackendClient : IDisposable
{
    // same variables the backend reads; it inherits them when launched from here
    public static readonly int MonitorPort = Port("NEURAL_MONITOR_PORT", 8790), ProxyPort = Port("NEURAL_PROXY_PORT", 11435);
    private static readonly string BaseUrl = $"http://127.0.0.1:{MonitorPort}";
    private static readonly Uri WsUri = new($"ws://127.0.0.1:{MonitorPort}/ws");

    private const int RelaunchMs = 20_000;
    private long _lastLaunch = -RelaunchMs;
    private static readonly HttpClient Http = new(new SocketsHttpHandler { UseProxy = false }) { Timeout = Timeout.InfiniteTimeSpan };

    private readonly CancellationTokenSource _cts = new();
    private Task? _run;
    private ClientWebSocket? _ws;
    private byte[] _buf = new byte[256 * 1024];
    private volatile bool _connected;

    public event Action<BackendState>? StateReceived;
    public event Action<TokTick>? TokReceived;
    public event Action<GenRecord>? GenEndReceived;
    public event Action<bool>? ConnectionChanged;

    public bool Connected => _connected;
    public string Problem { get; private set; } = "";
    private Process? _launched; // null if the backend was already up

    private static int Port(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out int p) ? p : fallback;

    public void Start() => _run ??= Task.Run(() => RunAsync(_cts.Token));

    private async Task RunAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            bool ready = false;
            try { ready = await EnsureBackendAsync(ct); } catch (Exception ex) when (!ct.IsCancellationRequested) { SetProblem("CANNOT START THE BACKEND: " + ex.Message); }
            catch (Exception) { return; }
            if (ready)
            try
            {
                using var ws = new ClientWebSocket();
                _ws = ws;
                using (var connectCts = CancellationTokenSource.CreateLinkedTokenSource(ct))
                {
                    connectCts.CancelAfter(3000);
                    await ws.ConnectAsync(WsUri, connectCts.Token);
                }
                SetConnected(true);
                await ReceiveLoopAsync(ws, ct);
            }
            catch (Exception) { }
            finally { _ws = null; SetConnected(false); }
            try { await Task.Delay(1000, ct); } catch (OperationCanceledException) { return; }
        }
    }

    private async Task ReceiveLoopAsync(ClientWebSocket ws, CancellationToken ct)
    {
        while (ws.State == WebSocketState.Open)
        {
            int len = 0;
            ValueWebSocketReceiveResult r;
            do
            {
                if (len == _buf.Length) Array.Resize(ref _buf, _buf.Length * 2);
                r = await ws.ReceiveAsync(_buf.AsMemory(len), ct);
                if (r.MessageType == WebSocketMessageType.Close) return;
                len += r.Count;
            } while (!r.EndOfMessage);
            Dispatch(_buf.AsMemory(0, len));
        }
    }

    private void Dispatch(ReadOnlyMemory<byte> msg)
    {
        try
        {
            using var doc = JsonDocument.Parse(msg);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;
            switch (root.TryGetProperty("type", out var t) ? t.GetString() : null)
            {
                case "state": Raise(StateReceived, root.Deserialize<BackendState>(Json.Options)); break;
                case "tok": Raise(TokReceived, root.Deserialize<TokTick>(Json.Options)); break;
                case "gen_end": Raise(GenEndReceived, root.Deserialize<GenRecord>(Json.Options)); break;
            }
        }
        catch (Exception) { } // malformed or schema-mismatched message: skip it, keep the socket
    }

    private static void Raise<T>(Action<T>? handler, T? value) where T : class
    {
        if (value == null || handler == null) return;
        try { handler(value); } catch (Exception) { }
    }

    private void SetConnected(bool c)
    {
        if (_connected == c) return;
        _connected = c;
        if (c) Problem = "";
        try { ConnectionChanged?.Invoke(c); } catch (Exception) { }
    }

    private void SetProblem(string text)
    {
        Problem = text;
        try { ConnectionChanged?.Invoke(_connected); } catch (Exception) { }
    }

    private enum Answer { None, Ours, Other }

    private static async Task<Answer> ProbeAsync(CancellationToken ct)
    {
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(2000);
            string body = await Http.GetStringAsync(BaseUrl + "/api/monitor/status", cts.Token);
            using var doc = JsonDocument.Parse(body);
            return doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty("providers", out _) ? Answer.Ours : Answer.Other;
        }
        catch (HttpRequestException ex) when (ex.StatusCode != null) { return Answer.Other; }
        catch (JsonException) { return Answer.Other; }
        catch (Exception) when (!ct.IsCancellationRequested) { return Answer.None; }
    }

    /// <summary>True when our backend answers. Starts it if needed, also when it stopped while the app was open.</summary>
    private async Task<bool> EnsureBackendAsync(CancellationToken ct)
    {
        switch (await ProbeAsync(ct))
        {
            case Answer.Ours: return true;
            case Answer.Other:
                SetProblem($"PORT {MonitorPort} IS USED BY ANOTHER PROGRAM OR AN OLDER VERSION: CLOSE IT, OR SET NEURAL_MONITOR_PORT");
                return false;
        }
        if (_launched is { HasExited: false } || Environment.TickCount64 - _lastLaunch < RelaunchMs) return false;
        _lastLaunch = Environment.TickCount64;
        if (FindBackend() is not { } psi) { SetProblem("BACKEND NOT FOUND: REINSTALL THE APP"); return false; }
        psi.CreateNoWindow = true;
        psi.UseShellExecute = false;
        psi.Environment["NEURAL_PARENT_PID"] = Environment.ProcessId.ToString(); // it exits by itself if this app is killed
        _launched?.Dispose();
        _launched = Process.Start(psi);
        var sw = Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < 30_000)
        {
            if (await ProbeAsync(ct) == Answer.Ours) return true;
            if (_launched is { HasExited: true })
            {
                SetProblem($"BACKEND STOPPED: PORT {MonitorPort} OR {ProxyPort} MAY BE IN USE, OR PYTHON PACKAGES ARE MISSING (SEE README)");
                return false;
            }
            await Task.Delay(200, ct);
        }
        return false;
    }

    /// <summary>The bundled executable in a release, backend/server.py in a source checkout.</summary>
    private static ProcessStartInfo? FindBackend()
    {
        string exe = Path.Combine(AppContext.BaseDirectory, "NeuralTelemetryServer.exe");
        if (File.Exists(exe)) return new ProcessStartInfo(exe);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        {
            string script = Path.Combine(dir.FullName, "backend", "server.py");
            if (File.Exists(script)) return new ProcessStartInfo("python.exe", $"\"{script}\"");
        }
        return null;
    }

    private static readonly TimeSpan ActionTimeout = TimeSpan.FromMinutes(5); // loading a large model or a long answer

    /// <summary>POSTs JSON to BaseUrl+path. On failure message is the response's "error"/"detail" field (or the exception text).</summary>
    public static async Task<(bool ok, string message)> PostActionAsync(string path, object payload)
    {
        try
        {
            using var cts = new CancellationTokenSource(ActionTimeout);
            using var resp = await Http.PostAsync(BaseUrl + path, JsonContent.Create(payload, payload.GetType(), options: Json.Options), cts.Token);
            string body = await resp.Content.ReadAsStringAsync();
            string? err = null;
            bool okField = true;
            try
            {
                using var doc = JsonDocument.Parse(body);
                var root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    if (root.TryGetProperty("ok", out var ok) && ok.ValueKind == JsonValueKind.False) okField = false;
                    if (root.TryGetProperty("error", out var e) || root.TryGetProperty("detail", out e))
                        err = e.ValueKind == JsonValueKind.String ? e.GetString() : e.GetRawText();
                }
            }
            catch (JsonException) { }
            if (resp.IsSuccessStatusCode && okField) return (true, body); // UI parses e.g. the benchmark result JSON
            return (false, err ?? $"HTTP {(int)resp.StatusCode} {resp.ReasonPhrase}");
        }
        catch (OperationCanceledException) { return (false, "No answer after 5 minutes"); }
        catch (Exception ex) { return (false, ex.Message); }
    }

    public void Dispose()
    {
        if (_cts.IsCancellationRequested) return;
        var ws = _ws;
        try { ws?.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, CancellationToken.None).Wait(300); } catch (Exception) { }
        _cts.Cancel();
        try { ws?.Abort(); } catch (Exception) { }
        try { _run?.Wait(2000); } catch (Exception) { }
        _cts.Dispose();
        try { if (_launched is { HasExited: false }) _launched.Kill(entireProcessTree: true); } catch (Exception) { }
    }
}
