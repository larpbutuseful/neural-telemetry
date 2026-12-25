# Neural Telemetry

A live HUD for the AI models running on your own Windows PCs. It finds your LLM servers, models and hardware by itself, measures every token, tells you what fits, and shows it all as a living neural network.

> **Beta.** Tested on one PC so far: see [Known limits](#known-limits). Bug reports are welcome.

![Dashboard](docs/dashboard.png)

![Neural page](docs/neural.png)

*Screenshots use demo mode, so the figures are simulated.*

**Contents:** [What it does](#what-it-does) · [Quick start](#quick-start) · [The pages](#the-pages) · [Measure your traffic](#measure-your-traffic) · [Several PCs](#several-pcs) · [If something is wrong](#if-something-is-wrong) · [Privacy](#privacy-and-security) · [Known limits](#known-limits) · [Build from source](#build-from-source)

## What it does

- **Finds any engine.** Ollama, LM Studio, llama.cpp, vLLM, SGLang, TabbyAPI, KoboldCpp, Jan, LocalAI, Lemonade, text-generation-webui and dozens more, on any port, plus engines nobody has heard of yet if they speak the OpenAI or Ollama API. Name, model, quantisation and context are read from what is running, not from a fixed list.
- **Finds your models.** Everything the servers offer, plus models on disk (GGUF, safetensors, EXL2/EXL3, AWQ, GPTQ, ONNX, OpenVINO and others), read from the files themselves, even while their apps are closed.
- **Shows your network.** Several PCs? Turn on MY NETWORK and each one shows the others live: GPUs, load, engine, model and speed.
- **Knows your PC.** Every GPU (NVIDIA, AMD, Intel, or none), CPU, RAM modules and speed, board, NPU and disks, in a live 3D view that lights up with the real load.
- **Shows it thinking.** Fifteen animated scenes (brain, layers, nerves, city, cluster and more) and eight live panels. Every token is a visible event, and every figure on screen is measured.
- **Keeps you informed.** An assistant line says in plain words what is happening and what changed: a model loaded, an engine gone, memory running out.
- **Gives advice.** The best installed model for your VRAM, what is slowing you down, what other programs take, and which model sizes your PC can run.
- **Answers questions.** Ask "why is it slow?" and the model you have loaded answers from the live data. Without a model, the assistant answers the common questions by itself. Nothing leaves your PC.
- **Measures real use.** Tokens per second, time to first token and prompt reading speed, with a history for each model.
- **One address for every model.** The proxy sends each request to the server that has the model.

![3D view of a PC with four GPUs](docs/machine.png)

| Models | Advisor |
|---|---|
| ![Models](docs/models.png) | ![Advisor](docs/advisor.png) |

## Quick start

You need 64-bit Windows 10 or 11. You do not need Python, .NET, an account or an internet connection.

1. **Download.** Open the [Releases page](../../releases) and download the file that ends in `win-x64.zip`.
2. **Extract.** Right-click the zip, choose *Extract All*, and pick a folder you will keep, for example `C:\NeuralTelemetry`. Do not run the program from inside the zip: its two `.exe` files must stay in the same folder.
3. **Start.** Double-click `NeuralTelemetry.exe`. The program is not code-signed, so Windows may show "Windows protected your PC" the first time: choose *More info*, then *Run anyway*.
4. **Wait a few seconds.** The program looks for your engines, models and hardware. The line at the top tells you what it found.
5. **Start a model.** Open Ollama, LM Studio or any other engine as you normally do. It appears at the top of the window by itself, usually within 15 seconds. With Ollama you can also press LOAD on the MODELS page.
6. **See it work.** Press BENCHMARK on the dashboard. The speed, the gauges and the brain come alive.

To see your own chats measured too, continue with [Measure your traffic](#measure-your-traffic).

**No model yet?** Try the demo. Open the folder, click the address bar of the Explorer window, type `cmd` and press Enter. Then type one of these:

| Command | What it shows |
|---|---|
| `NeuralTelemetry.exe --demo` | A gaming PC running a model |
| `NeuralTelemetry.exe --demo=cluster` | Five PCs working together |
| `NeuralTelemetry.exe --demo=lab` | A workstation with four GPUs |
| `NeuralTelemetry.exe --demo=amd` | A PC with an AMD card |
| `NeuralTelemetry.exe --demo=laptop` | A laptop without a dedicated GPU |
| `NeuralTelemetry.exe --widget` | Only the small widget, with your real data |

**Update:** close the program, then extract the new zip over the old folder. Your settings and history are kept.

**Uninstall:** delete the folder. To remove your settings and history too, delete `%APPDATA%\NeuralTelemetry` and `%LOCALAPPDATA%\NeuralTelemetry`.

## The pages

| Page | What it is for |
|---|---|
| DASHBOARD | Everything at a glance: speed, video memory, RAM, GPU, the model in memory, a log of what happens, and charts |
| MODELS | Every model on this PC, with its size and whether it fits in video memory. LOAD and UNLOAD work with Ollama |
| HISTORY | Every measured request: speed, tokens and time to the first token |
| GPU.PROC | Which programs are using your video memory |
| SYSTEM | Your PC in 3D, its GPUs, and your other PCs |
| ADVISOR | Advice for this PC, and a box to ask questions in your own words |
| SETTINGS | Preferences, MY NETWORK, and your own servers and folders |
| NEURAL | The animated scenes at full size. Drag to turn them, or switch on AUTO to change scene every 20 seconds |

The two small buttons at the top right open the widget and keep the window above the others.

## Measure your traffic

Point your client at the proxy instead of your LLM server:

| Client type | Address |
|---|---|
| OpenAI-compatible | `http://127.0.0.1:11435/v1` |
| Ollama | `http://127.0.0.1:11435` |

Step by step:

1. Keep Neural Telemetry open.
2. In the settings of your chat app, editor or script, find the field called *Base URL*, *API base*, *Endpoint* or *Ollama URL*.
3. Replace the address of your engine with the one above. Leave the model name as it is. If the app insists on an API key, write anything.
4. Send a message. The tokens appear on the dashboard while the model writes.

To test it without any app, paste this in PowerShell, with the name of one of your models:

```powershell
$body = @{ model = "YOUR-MODEL"; messages = @(@{ role = "user"; content = "Say hello" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:11435/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

Or in Python, with the `openai` package:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="none")
print(client.chat.completions.create(model="YOUR-MODEL", messages=[{"role": "user", "content": "Say hello"}]).choices[0].message.content)
```

Chat, completions, Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`) requests are measured. Requests sent straight to a server still work, but they do not appear in the tokens-per-second figures. The proxy runs only while the app is open.

## What each GPU reports

| | NVIDIA | AMD / Intel |
|---|---|---|
| VRAM and load | yes | yes |
| Memory used by each program | yes | yes |
| Temperature, power, clocks, PCIe | yes | no |

With several GPUs, the dashboard follows the one with the most memory. You can choose another on the SYSTEM page.

## Several PCs

1. Install the program on each PC, and connect the PCs to the same network.
2. On the first PC, open SETTINGS and turn on MY NETWORK. A code appears next to the switch.
3. If Windows asks about the firewall, allow the program on **private** networks.
4. On each other PC, open SETTINGS, turn on MY NETWORK, replace the code with the one of the first PC and press USE CODE.
5. The PCs find each other within a few seconds. Look at MACHINES on the SYSTEM page, or at the CLUSTER scene on the NEURAL page.

Keep the program open on every PC you want to see.

PCs without the program can appear too. While MY NETWORK is on, the app looks for LLM servers on the PCs yours has recently talked to; those show their engine and models, but not their hardware. Machines that lend hardware to an engine here (llama.cpp RPC workers, exo nodes) are listed as workers, even with MY NETWORK off.

On networks without broadcast, such as Tailscale, write the address of the other PC in the list below, for example `pc://100.64.0.5`.

How it is protected:

- It is off by default, and nothing listens on the network until you turn it on. It then uses UDP port 8792 and accepts only private IPv4 addresses.
- Every message is signed with a key made from the code. Anything else is dropped without an answer, and recorded messages cannot be reused.
- Messages are only displayed: they cannot make a PC do anything.
- Messages are signed, not encrypted. Someone who can read the traffic of your network can see host names, hardware, loads, and engine and model names. Prompts, answers, file paths, API keys and the code are never sent.

## Your own servers and folders

Servers on this PC are found automatically. For the rest, open SETTINGS, MY SERVERS AND FOLDERS, EDIT LIST, and write one per line:

```
http://192.168.1.20:8000
pc://192.168.1.21
http://127.0.0.1:8000  key=YOUR-API-KEY
D:\Models
```

The file is `%LOCALAPPDATA%\NeuralTelemetry\custom.txt`. Keys are stored there as plain text, and the proxy adds them to requests for that server, so any program on your PC can use that server through the proxy.

A homemade server is recognised if it answers `GET /v1/models`, or if it is a FastAPI app with a `/v1/chat/completions` route. To find it, the app sends a `GET /v1/models` request to the usual ports of LLM servers, to the ports opened by Python, Node, Docker, WSL and SSH, and to those of any program that has loaded a CUDA, ROCm, GGML or OpenVINO library.

The name shown is the one the engine gives itself, for example in `/props` (`build_info`), `/openapi.json` (`info.title`) or `/health` (`service` or `engine`). If it gives none, the name of its program is used. Image tools, chat front ends and proxies that only repeat other servers are left out. An engine that publishes live figures as JSON on `/metrics` (`engine`, `live` and `requests`) is measured without the proxy.

## Settings

Everything works without configuration. These environment variables cover the unusual cases:

| Variable | Purpose |
|---|---|
| `NEURAL_PROVIDERS` | More server addresses, separated by commas, for example `http://192.168.1.5:11434` |
| `NEURAL_MODEL_DIRS` | More folders to search for models, separated by `;` |
| `NEURAL_PROXY_PORT`, `NEURAL_MONITOR_PORT` | Ports, by default `11435` and `8790` |
| `NEURAL_NETWORK_PORT` | UDP port of MY NETWORK, by default `8792` |
| `NEURAL_ALLOWED_HOSTS` | More host names allowed to connect, for example `host.docker.internal` for Docker |
| `NEURAL_DB` | Path of the history database |
| `NEURAL_GPU_SOURCE` | `windows` or `none`, to test other GPU modes |

## If something is wrong

| What you see | What to do |
|---|---|
| "Windows protected your PC" | Choose *More info*, then *Run anyway*. The program is not code-signed |
| `BACKEND NOT FOUND` | `NeuralTelemetryServer.exe` is missing. Extract the whole zip again. If it disappears, your antivirus may have moved it to quarantine |
| `PORT 8790 IS USED BY ANOTHER PROGRAM` | Another copy or an older version is open. Close it, or see [Use other ports](#use-other-ports) |
| My engine does not appear | Check that its server is switched on: in LM Studio, for example, it is off by default. Then wait a minute. If it still does not appear, write its address in SETTINGS, MY SERVERS AND FOLDERS |
| My engine wants an API key | Write its address and key in the same list, as shown in [Your own servers and folders](#your-own-servers-and-folders) |
| My models do not appear | Write their folder in the same list |
| The speed stays at 0 while a model writes | Your app is talking straight to the engine. Follow [Measure your traffic](#measure-your-traffic) |
| Temperature and power show "–" | They are read only from NVIDIA cards |
| My other PC does not appear | Check that both PCs show the same code, that the program is open on both, and that Windows calls your network *Private* (Settings, Network & internet, then your connection). Otherwise write `pc://` and the address of the other PC in the list |
| The animations are heavy | In SETTINGS choose 30 for the frame rate, or choose the SIGNAL scene |

Still stuck? Open an [issue](../../issues) and say which engine you use, what you see and what you expected. If it helps, add `%LOCALAPPDATA%\NeuralTelemetry\server.log`, after checking that it holds nothing private.

### Use other ports

Paste this in PowerShell, in the folder of the program. It changes the ports only for this start:

```powershell
$env:NEURAL_MONITOR_PORT = "8791"; $env:NEURAL_PROXY_PORT = "11436"; .\NeuralTelemetry.exe
```

Your apps must then use port `11436` instead of `11435`.

## Privacy and security

- There is no telemetry, account or update check. The app contacts only local LLM servers and the addresses you add. If you turn on MY NETWORK, it also contacts the PCs on your private network, as described in [Several PCs](#several-pcs).
- The history stores model names, times and token counts. It never stores prompts or answers. It is in `%LOCALAPPDATA%\NeuralTelemetry\telemetry.db`.
- The code of MY NETWORK is stored as plain text in `%LOCALAPPDATA%\NeuralTelemetry\network.json`.
- The proxy and monitor ports listen on `127.0.0.1` only, and requests from web pages on other sites are refused.
- Programs already running on your PC can use the proxy, as they can use your LLM server.

## Known limits

- Tested with real Ollama, LM Studio and llama.cpp servers and one homemade engine. A real Transformers server was detected, but no model was run on it. The other engines are covered by replies rebuilt from their source code or documentation (`backend/tests/engines`): reports are welcome.
- MY NETWORK is tested with several copies on one PC, not yet between two physical PCs. A real llama.cpp RPC worker was tested on one PC only. exo clusters are untested with real ones.
- MY NETWORK works on IPv4 only. If Windows treats your network as "Public", its firewall can block the other PCs.
- EXL2/EXL3, AWQ, GPTQ, ONNX and OpenVINO models on disk are tested with made-up files only. Models inside WSL are not seen.
- The animated scenes use up to about one CPU core while they are visible. SETTINGS can lower the frame rate, and the SIGNAL scene is the lightest.
- Tested on one PC with an NVIDIA card and an AMD integrated GPU. Several dedicated GPUs, NPUs and Intel GPUs are untested.
- Load and unload work only with Ollama. Other servers are read-only.
- The VRAM/RAM split of a model is known only for Ollama.
- An engine that states neither its name nor its quantisation is shown as "Custom server", without a quantisation.
- Custom servers do not report which model is in memory. If one lists a single model, that model is shown as active.
- The memory of models on another PC is not visible.
- The proxy accepts connections only from this PC. WSL needs mirrored networking to reach it.
- The LLM figure in SYS.RAM does not include servers that run as `python.exe`.
- HTTPS servers need a certificate from a public authority: self-signed ones are refused.
- FIT is an estimate from the file size. A long context needs more memory.
- The time to first token is known only for streamed replies. It shows "–" when the answer arrives all at once.
- Live speed counts stream chunks, which can hold more than one token. The final figure uses the server's own count when it reports one.

## Build from source

You need Python 3.11 or newer and the .NET 9 SDK or newer.

```powershell
pip install -r backend/requirements-dev.txt
dotnet run --project app
```

Run the tests with `python -m pytest backend/tests`. Run `./build.ps1` to create the release zip. Pushing a tag such as `v1.0.0` publishes a release; a tag with a suffix, such as `v1.0.0-beta.1`, publishes a pre-release.

| Path | Content |
|---|---|
| `app/` | WPF interface and hardware sampling (C#) |
| `app/Controls/Neural/` | Animated scenes: add one by writing a `Scene` and listing it in `SceneList.cs` |
| `backend/providers.py` | Server detection |
| `backend/library.py`, `backend/modelfile.py` | Model files and fit estimate |
| `backend/machines.py` | MY NETWORK and other PCs |
| `backend/advisor.py`, `backend/assistant.py` | Hardware inventory, advice, events and built-in answers |
| `backend/server.py` | Proxy, measurements and history |

Most servers need no code. If one is not recognised, add its replies as a file in `backend/tests/engines`, then a row in the `ENGINES` table of `providers.py`.

## License

[MIT](LICENSE). Product names belong to their owners. This project is not affiliated with them.
