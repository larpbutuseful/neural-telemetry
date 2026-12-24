# Neural Telemetry

A live HUD for the AI models running on your own Windows PCs. It finds your LLM servers, models and hardware by itself, measures every token, tells you what fits, and shows it all as a living neural network.

> **Beta.** Tested on one PC so far: see [Known limits](#known-limits). Bug reports are welcome.

![Dashboard](docs/dashboard.png)

![Neural page](docs/neural.png)

*Screenshots use demo mode, so the figures are simulated.*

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

## Install

Download the zip from the [Releases page](../../releases), extract it and run `NeuralTelemetry.exe`. You need 64-bit Windows 10 or 11. Python and .NET are not required.

The program is not code-signed, so Windows SmartScreen may warn you the first time.

To look around without any model, run `NeuralTelemetry.exe --demo`. You can also simulate other PCs: `--demo=cluster` (five PCs), `--demo=lab` (four GPUs), `--demo=amd` or `--demo=laptop` (no dedicated GPU). Use `--widget` to open only the small widget.

## Measure your traffic

Point your client at the proxy instead of your LLM server:

| Client type | Address |
|---|---|
| OpenAI-compatible | `http://127.0.0.1:11435/v1` |
| Ollama | `http://127.0.0.1:11435` |

Chat, completions, Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`) requests are measured. Requests sent straight to a server still work, but they do not appear in the tokens-per-second figures. The proxy runs only while the app is open.

## What each GPU reports

| | NVIDIA | AMD / Intel |
|---|---|---|
| VRAM and load | yes | yes |
| Memory used by each program | yes | yes |
| Temperature, power, clocks, PCIe | yes | no |

With several GPUs, the dashboard follows the one with the most memory. You can choose another on the SYSTEM page.

## Several PCs

Install the program on each PC, then open SETTINGS and turn on MY NETWORK on one of them. It shows a code: enter the same code on the others. The PCs find each other within a few seconds and appear on the SYSTEM page and in the CLUSTER scene. Windows may ask once to allow the program on private networks.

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

## Privacy and security

- There is no telemetry, account or update check. The app contacts only local LLM servers and the addresses you add. If you turn on MY NETWORK, it also contacts the PCs on your private network, as described in [Several PCs](#several-pcs).
- The history stores model names, times and token counts. It never stores prompts or answers. It is in `%LOCALAPPDATA%\NeuralTelemetry\telemetry.db`.
- The code of MY NETWORK is stored as plain text in `%LOCALAPPDATA%\NeuralTelemetry\network.json`.
- The proxy and monitor ports listen on `127.0.0.1` only, and requests from web pages on other sites are refused.
- Programs already running on your PC can use the proxy, as they can use your LLM server.

## Known limits

- Tested with real Ollama and llama.cpp servers and one homemade engine. The other engines are covered by replies rebuilt from their source code or documentation (`backend/tests/engines`): reports are welcome.
- MY NETWORK is tested with several copies on one PC, not yet between two physical PCs. llama.cpp RPC workers and exo clusters are untested with real ones.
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
