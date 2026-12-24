# Neural Telemetry

A live HUD for the AI models running on your own Windows PC. It finds your LLM servers, models and hardware by itself, measures every token, and tells you what fits.

> **Beta.** Tested on one PC so far: see [Known limits](#known-limits). Bug reports are welcome.

![Dashboard](docs/dashboard.png)

*Screenshots use demo mode, so the figures are simulated.*

## What it does

- **Finds your servers.** Ollama, LM Studio, llama.cpp, vLLM, SGLang, KoboldCpp, Jan, GPT4All, LocalAI, llamafile, and any other engine with an OpenAI-compatible API, on any port. The engine's name and the model's quantisation are read from what is running, not from a fixed list.
- **Finds your models.** Everything the servers offer, plus models on disk (GGUF, and safetensors in the Hugging Face cache), even while their apps are closed.
- **Knows your PC.** Every GPU (NVIDIA, AMD, Intel, or none), CPU, RAM modules and speed, board, NPU and disks, in a live 3D view that lights up with the real load.
- **Gives advice.** The best installed model for your VRAM, what is slowing you down, what other programs take, and which model sizes your PC can run.
- **Answers questions.** Ask "why is it slow?" and the model you have loaded answers from the live data. Nothing leaves your PC.
- **Measures real use.** Tokens per second, time to first token and prompt reading speed, with a history for each model.
- **One address for every model.** The proxy sends each request to the server that has the model.

![3D view of a PC with four GPUs](docs/machine.png)

| Models | Advisor |
|---|---|
| ![Models](docs/models.png) | ![Advisor](docs/advisor.png) |

## Install

Download the zip from the [Releases page](../../releases), extract it and run `NeuralTelemetry.exe`. You need 64-bit Windows 10 or 11. Python and .NET are not required.

The program is not code-signed, so Windows SmartScreen may warn you the first time.

To look around without any model, run `NeuralTelemetry.exe --demo`. You can also simulate other PCs: `--demo=lab` (four GPUs), `--demo=amd` or `--demo=laptop` (no dedicated GPU). Use `--widget` to open only the small widget.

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

## Your own servers and folders

Servers on this PC are found automatically. For the rest, open SETTINGS, MY SERVERS AND FOLDERS, EDIT LIST, and write one per line:

```
http://192.168.1.20:8000
http://127.0.0.1:8000  key=YOUR-API-KEY
D:\Models
```

The file is `%LOCALAPPDATA%\NeuralTelemetry\custom.txt`. Keys are stored there as plain text, and the proxy adds them to requests for that server, so any program on your PC can use that server through the proxy.

A homemade server is recognised if it answers `GET /v1/models`, or if it is a FastAPI app with a `/v1/chat/completions` route. To find it, the app sends a `GET /v1/models` request to the usual ports of LLM servers, to the ports opened by Python, Node, Docker, WSL and SSH, and to those of any program that has loaded a CUDA, ROCm, GGML or OpenVINO library.

The name shown is the one the engine gives itself in `/props` (`build_info`), `/health` (`service` or `engine`) or `/openapi.json` (`info.title`). If it gives none, the name of its program is used. An engine that publishes live figures as JSON on `/metrics` (`engine`, `live` and `requests`) is measured without the proxy.

## Settings

Everything works without configuration. These environment variables cover the unusual cases:

| Variable | Purpose |
|---|---|
| `NEURAL_PROVIDERS` | More server addresses, separated by commas, for example `http://192.168.1.5:11434` |
| `NEURAL_MODEL_DIRS` | More folders to search for GGUF files, separated by `;` |
| `NEURAL_PROXY_PORT`, `NEURAL_MONITOR_PORT` | Ports, by default `11435` and `8790` |
| `NEURAL_ALLOWED_HOSTS` | More host names allowed to connect, for example `host.docker.internal` for Docker |
| `NEURAL_DB` | Path of the history database |
| `NEURAL_GPU_SOURCE` | `windows` or `none`, to test other GPU modes |

## Privacy and security

- There is no telemetry, account or update check. The app contacts only local LLM servers and the addresses you add.
- The history stores model names, times and token counts. It never stores prompts or answers. It is in `%LOCALAPPDATA%\NeuralTelemetry\telemetry.db`.
- Both ports listen on `127.0.0.1` only, and requests from web pages on other sites are refused.
- Programs already running on your PC can use the proxy, as they can use your LLM server.

## Known limits

- Tested with real Ollama and llama.cpp servers. The other servers are covered by simulated replies in the tests: reports are welcome.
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
| `backend/providers.py` | Server detection |
| `backend/library.py` | Model files and fit estimate |
| `backend/advisor.py` | Hardware inventory and advice |
| `backend/server.py` | Proxy, measurements and history |

Most servers need no code. If one has its own API, extend `identify()` and `refresh()`, and add a fake reply to `FAKES` in the tests.

## License

[MIT](LICENSE). Product names belong to their owners. This project is not affiliated with them.
