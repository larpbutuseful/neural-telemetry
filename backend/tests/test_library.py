"""Model files of every known format, built as tiny synthetic files: found, read and matched with what servers list."""
import json
import os
import random
import struct
import sys
from types import SimpleNamespace

import pytest

import library
import modelfile
from providers import model_entry

GB, MB = 1024 ** 3, 1024 ** 2
CHAT = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 8192}


def gguf(kv, tensors=((1000, 2000),), kind=12, data=64, version=3):
    """A GGUF file: header and a few bytes of data."""
    def s(x):
        return struct.pack("<Q", len(x.encode())) + x.encode()

    def value(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 8 if isinstance(v[0], str) else 5, len(v)) + b"".join(s(x) if isinstance(x, str) else struct.pack("<i", x) for x in v)
        return struct.pack("<I?", 7, v) if isinstance(v, bool) else struct.pack("<II", 4, v)
    head = struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(kv)) + b"".join(s(k) + value(v) for k, v in kv.items())
    for i, shape in enumerate(tensors):
        head += s(f"t{i}") + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, 0)
    return head + b"\0" * (-len(head) % 32 + data)


def llm(arch="llama", **kv):
    return {"general.architecture": arch, "general.file_type": 15, "tokenizer.ggml.tokens": ["a", "bb"], "tokenizer.ggml.token_type": [1, 2],
            f"{arch}.context_length": 4096, "tokenizer.chat_template": "{{ x }}", **kv}


def tensors(rows, meta=None, cut=0):
    """A safetensors file from {name: (dtype, shape, bytes)}."""
    head, pos = {"__metadata__": meta} if meta else {}, 0
    for name, (dtype, shape, size) in rows.items():
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + size]}
        pos += size
    raw = json.dumps(head).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * (pos - cut)


FLOATS = {"model.layers.0.w.weight": ("BF16", [3000, 1000], 100)}


@pytest.fixture
def put(tmp_path):
    def write(path, data=b"", size=0):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(json.dumps(data).encode() if isinstance(data, dict) else data)
        if size:
            os.truncate(f, size)
        return f
    return write


def walk(root, **kw):
    return {m["name"]: m for m in library._walk("Test", root, set(), **kw)}


def facts(m):
    return m["format"], m["quant"], m["params"], m["task"], m["context_max"]


# ------------------------------------------------------------ GGUF

def test_gguf_tells_the_truth_whatever_its_name(tmp_path, put):
    put("wrong-70B-Q8_0.gguf", gguf(llm(**{"llama.expert_count": 8})))
    m = walk(tmp_path)["wrong-70B-Q8_0"]
    assert facts(m) == ("GGUF", "Q4_K_M", "2M", "chat", 4096) and m["family"] == "llama" and m["experts"] == 8


def test_gguf_quantisation_without_a_known_file_type(tmp_path, put):
    put("a.gguf", gguf(llm(**{"general.file_type": 9999}), kind=40))
    put("b.gguf", gguf({"general.architecture": "new"}, kind=250))
    out = walk(tmp_path)
    assert out["a"]["quant"] == "NVFP4" and facts(out["b"]) == ("GGUF", "", "2M", "", 0)
    assert modelfile.FTYPES[18] == "Q6_K" and modelfile.FTYPES[32] == "BF16" and modelfile.FTYPES[39] == "NVFP4" and modelfile.GGML_TYPES[30] == "BF16"


@pytest.mark.parametrize("arch, extra, task", [
    ("bert", {}, "embedding"), ("qwen3", {"qwen3.pooling_type": 3}, "embedding"), ("qwen3", {"qwen3.pooling_type": 4}, "rerank"),
    ("flux", {}, "image"), ("qwen3tts", {}, "audio"), ("gemma3", {"gemma3.vision.block_count": 27}, "vision")])
def test_gguf_tasks(tmp_path, put, arch, extra, task):
    put("m.gguf", gguf(llm(arch, **extra)))
    assert walk(tmp_path)["m"]["task"] == task


def test_gguf_shards_count_as_one_and_must_all_be_there(tmp_path, put):
    for i in (1, 2):
        put(f"big-0000{i}-of-00002.gguf", gguf(llm(**{"split.count": 2}) if i == 1 else {"split.count": 2}))
        put(f"part-0000{i}-of-00003.gguf", gguf(llm()))
    out = walk(tmp_path)
    assert list(out) == ["big"] and out["big"]["params"] == "4M"


def test_projector_makes_its_neighbour_a_vision_model(tmp_path, put):
    projector = gguf({"general.architecture": "clip", "clip.has_vision_encoder": True})
    put("one/chat.gguf", gguf(llm()))
    put("one/mmproj-model.gguf", projector)
    put("many/a.gguf", gguf(llm()))
    put("many/b.gguf", gguf(llm("qwen3")))
    put("many/mmproj-b.gguf", projector)
    out = walk(tmp_path)
    assert {n: m["task"] for n, m in out.items()} == {"chat": "vision", "a": "chat", "b": "chat"}


def test_files_that_are_no_model_are_left_out(tmp_path, put):
    put("lora.gguf", gguf({"general.architecture": "llama", "general.type": "adapter"}))
    put("vocab.gguf", gguf(llm(), tensors=()))
    put("draft.gguf", gguf(llm("gemma4-assistant")))
    put("zeros.gguf", b"\0" * 5000)
    whole = gguf(llm())
    put("cut-in-header.gguf", whole[:60])
    put("cut-in-data.gguf", whole[:-64])
    put("empty.gguf", b"")
    put("x.gguf.part", whole)
    put("adapter/adapter_config.json", {"r": 8})
    put("adapter/adapter_model.safetensors", tensors(FLOATS))
    put("lora.safetensors", tensors({"unet.lora_down.weight": ("F16", [2000, 1000], 10)}))
    put("sorter/config.json", {"architectures": ["BertForSequenceClassification"], "model_type": "bert", "id2label": {"0": "good", "1": "bad"}})
    put("sorter/model.safetensors", tensors(FLOATS))
    assert walk(tmp_path) == {}


def test_generic_file_name_takes_the_name_of_its_folder(tmp_path, put):
    put("org/repo-7B/model.gguf", gguf(llm()))
    assert list(walk(tmp_path)) == ["org/repo-7B"]


def test_hostile_headers_do_not_crash_or_hang(tmp_path, put):
    huge = 2 ** 64 - 1
    put("kv.gguf", struct.pack("<4sIQQ", b"GGUF", 3, huge, huge) + b"\xff" * 5000)
    put("array.gguf", struct.pack("<4sIQQQ1sIIQ", b"GGUF", 3, 1, 1, 1, b"k", 9, 8, huge) + b"\0" * 5000)
    put("numbers.gguf", struct.pack("<4sIQQQ1sIIQ", b"GGUF", 3, 1, 1, 1, b"k", 9, 5, huge) + b"\0" * 5000)
    put("shape.gguf", gguf(llm(), tensors=((huge, huge, huge),)))
    put("future.gguf", gguf(llm(), version=9))
    for i, body in enumerate((b"[" * 100_000, b"{}", b'{"a": 1}', b'{"a": {"dtype": "", "shape": ["x"], "data_offsets": [0, 1]}}', b'{"a": {"dtype": "F16", "shape": [1e999, "x"], "data_offsets": ["", 1]}}')):
        put(f"st{i}/config.json", {**CHAT, "text_config": 5, "quantization_config": {"bits": "4", "quant_method": 7}, "max_position_embeddings": "many"})
        put(f"st{i}/model.safetensors", struct.pack("<Q", len(body)) + body)
        put(f"cfg{i}/config.json", body)
    put("long/model.safetensors", struct.pack("<Q", huge))
    put("short/model.safetensors", b"abc")
    out = walk(tmp_path)
    assert out["shape"]["params"] == "" and out["future"]["format"] == "GGUF" and out["future"]["params"] == ""
    rng, good = random.Random(1), gguf(llm())
    for i in range(300):  # damaged copies
        bad = bytearray(good)
        for _ in range(3):
            bad[rng.randrange(len(bad) - 64)] = rng.randrange(256)
        modelfile.read(modelfile.gguf, str(f := put(f"fuzz/{i}.bin", bytes(bad))), f.stat())


# ------------------------------------------------------------ folders

@pytest.mark.parametrize("quant, rows, meta, expected", [
    ({}, FLOATS, None, ("SAFETENSORS", "BF16", "3M")),
    ({}, FLOATS, {"format": "mlx"}, ("MLX", "BF16", "3M")),
    ({"quantization": {"group_size": 64, "bits": 4}}, {"a.weight": ("U32", [1, 1], MB), "a.scales": ("F16", [5000, 1000], 10)}, None, ("MLX", "4BIT", "2M")),
    ({"quantization_config": {"quant_method": "exl3", "bits": 4.5}}, FLOATS, None, ("EXL3", "4.5BPW", "")),
    ({"quantization_config": {"quant_method": "exl2", "bits": 6.0}}, FLOATS, None, ("EXL2", "6BPW", "")),
    ({"quantization_config": {"quant_method": "awq", "bits": 4}}, {"a.qweight": ("I32", [1, 1], MB)}, None, ("SAFETENSORS", "AWQ 4BIT", "2M")),
    ({"quantization_config": {"quant_method": "gptq", "bits": 8}}, {"a.qweight": ("I32", [1, 1], 2 * MB)}, None, ("SAFETENSORS", "GPTQ 8BIT", "2M")),
    ({"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}, {"a.weight": ("U8", [MB, 1], MB)}, None, ("SAFETENSORS", "BNB 4BIT", "2M")),
    ({"quantization_config": {"quant_method": "fp8"}}, {"a.weight": ("F8_E4M3", [3000, 1000], 10)}, None, ("SAFETENSORS", "FP8", "3M")),
    ({"quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}}, {"a.weight_packed": ("U8", [1, 1], MB)}, None, ("SAFETENSORS", "NVFP4", "2M")),
    ({"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g": {"weights": {"num_bits": 8, "type": "float"}}}}}, FLOATS, None, ("SAFETENSORS", "FP8", "3M")),
    ({"quantization_config": {"quant_method": "mxfp4"}}, {"a.blocks": ("U8", [1, 1], MB)}, None, ("SAFETENSORS", "MXFP4", "2M")),
    ({}, {"a.weight": ("I32", [1, 1], MB)}, None, ("SAFETENSORS", "", "")),  # integers of a width nobody tells
])
def test_safetensors_folder(tmp_path, put, quant, rows, meta, expected):
    put("org/model/config.json", {**CHAT, **quant})
    put("org/model/model.safetensors", tensors(rows, meta))
    m = walk(tmp_path)["org/model"]
    assert facts(m) == (*expected, "chat", 8192)


def test_modelopt_keeps_the_quantisation_in_a_file_of_its_own(tmp_path, put):
    put("m/config.json", CHAT)
    put("m/hf_quant_config.json", {"quantization": {"quant_algo": "NVFP4"}})
    put("m/model.safetensors", tensors(FLOATS))
    assert walk(tmp_path)["m"]["quant"] == "NVFP4"


@pytest.mark.parametrize("cfg, beside, task, context", [
    ({"architectures": ["Gemma3ForConditionalGeneration"], "model_type": "gemma3", "vision_config": {}, "text_config": {"max_position_embeddings": 131072}}, "", "chat", 131072),
    ({"architectures": ["Gemma3ForConditionalGeneration"], "model_type": "gemma3", "vision_config": {"a": 1}, "text_config": {"max_position_embeddings": 131072}}, "", "vision", 131072),
    ({"architectures": ["XLMRobertaForSequenceClassification"], "model_type": "xlm-roberta", "id2label": {"0": "LABEL_0"}}, "", "rerank", 0),
    ({"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}, "", "audio", 0),
    ({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}, "modules.json", "embedding", 0),
    ({"architectures": ["SomethingNew"], "model_type": "new"}, "", "", 0)])
def test_tasks_from_the_config(tmp_path, put, cfg, beside, task, context):
    put("m/config.json", {k: v for k, v in cfg.items() if v != {}})
    put("m/model.safetensors", tensors(FLOATS))
    if beside:
        put(f"m/{beside}", b"[]")
    m = walk(tmp_path)["m"]
    assert (m["task"], m["context_max"]) == (task, context)


def test_unfinished_and_doubled_safetensors(tmp_path, put):
    for d in ("shards", "cut", "twice"):
        put(f"{d}/config.json", CHAT)
    put("shards/model-00001-of-00002.safetensors", tensors(FLOATS))
    put("cut/model.safetensors", tensors(FLOATS, cut=1))
    for n in ("model-00001-of-00002", "model-00002-of-00002", "consolidated"):
        put(f"twice/{n}.safetensors", tensors(FLOATS))
    out = walk(tmp_path)
    assert list(out) == ["twice"] and out["twice"]["params"] == "6M"


def test_other_folder_formats(tmp_path, put):
    put("pub/onnx-chat/v3/genai_config.json", {"model": {"type": "phi3", "context_length": 131072, "decoder": {}}})
    put("pub/onnx-chat/v3/model.onnx", b"x" * 10)
    put("pub/onnx-chat/v3/model.onnx.data", size=20 * MB)
    put("ov/config.json", CHAT)
    put("ov/openvino_model.xml", b"<net><rt_info><nncf><weight_compression><awq value='x'/><mode value=\"int4_asym\" /></weight_compression></nncf></rt_info></net>")
    put("ov/openvino_model.bin", size=30 * MB)
    put("emb/config.json", {"architectures": ["BertModel"], "model_type": "bert"})
    put("emb/onnx/model.onnx", size=20 * MB)
    put("emb/onnx/model_quantized.onnx", size=10 * MB)
    put("old/config.json", {**CHAT, "torch_dtype": "float16"})
    put("old/pytorch_model.bin", size=20 * MB)
    put("pipe/model_index.json", {"_class_name": "FluxPipeline"})
    put("pipe/transformer/diffusion_pytorch_model.safetensors", tensors(FLOATS))
    put("pipe/vae/diffusion_pytorch_model.safetensors", tensors(FLOATS))
    out = walk(tmp_path)
    assert set(out) == {"pub/onnx-chat", "ov", "emb", "old", "pipe"}
    assert facts(out["pub/onnx-chat"]) == ("ONNX", "", "", "chat", 131072) and out["pub/onnx-chat"]["size_gb"] == 0.02
    assert facts(out["ov"]) == ("OPENVINO", "INT4_ASYM", "", "chat", 8192)
    assert (out["emb"]["format"], out["emb"]["task"], out["emb"]["size_gb"]) == ("ONNX", "embedding", 0.02)
    assert (out["old"]["format"], out["old"]["quant"]) == ("PYTORCH", "F16")
    assert (out["pipe"]["task"], out["pipe"]["quant"]) == ("image", "BF16")


def test_image_programs_and_whisper(tmp_path, put):
    unet = tensors({"model.diffusion_model.x": ("F16", [2000, 1000], 10)})
    for d in ("checkpoints", "vae", "loras", "text_encoders"):
        put(f"models/{d}/{d}.safetensors", unet)
    put("models/text_encoders/t5.gguf", gguf(llm("t5")))
    put("ggml-small.bin", struct.pack("<4s11i", b"lmgg", 51865, 1500, 768, 12, 12, 448, 768, 12, 12, 80, 8))
    out = walk(tmp_path)
    assert {n: m["task"] for n, m in out.items()} == {"checkpoints": "image", "ggml-small": "audio"} and out["ggml-small"]["quant"] == "Q5_0"


def test_unknown_formats_are_listed_with_care(tmp_path, put, monkeypatch):
    monkeypatch.setattr(modelfile, "BIG", 10 * MB)  # so that the test needs no large files
    put("Nova-9B-NVFP4.newfmt", size=11 * MB)
    put("weights-1-2.split", size=6 * MB)
    put("weights-2-2.split", size=6 * MB)
    put("small.newfmt", size=MB)
    put("film.mkv", size=11 * MB)
    put("mystery.bin", size=11 * MB)
    put("beside/config.json", CHAT)
    put("beside/net.other", size=2 * MB)
    out = walk(tmp_path)
    assert set(out) == {"Nova-9B-NVFP4", tmp_path.name, "beside"}
    assert facts(out["Nova-9B-NVFP4"]) == ("NEWFMT", "NVFP4", "9B", "", 0) and out["beside"]["format"] == "OTHER"
    assert set(walk(tmp_path, unknown={"split"})) == {tmp_path.name, "beside"}


# ------------------------------------------------------------ stores and places

def test_hugging_face_cache_lists_the_complete_revision(tmp_path, put, monkeypatch):
    for rev, n in (("a" * 40, 100), ("b" * 40, 20 * MB)):
        put(f"models--org--Big-7B/snapshots/{rev}/config.json", CHAT)
        put(f"models--org--Big-7B/snapshots/{rev}/model.safetensors", tensors({"w": ("F16", [1, 1], n)}))
    put("datasets--org--data/snapshots/x/model.gguf", gguf(llm()))
    monkeypatch.setattr(library, "model_dirs", lambda: [("Hugging Face", tmp_path)])
    monkeypatch.setattr(library, "process_model_dirs", lambda: [])
    assert [(m["name"], m["size_gb"]) for m in library.scan_disk()] == [("org/Big-7B", 0.02)]


def digest(n):
    return "sha256:" + f"{n:064x}"


def test_ollama_store(tmp_path, put):
    def layer(n, kind="image.model", size=GB):
        return {"mediaType": f"application/vnd.ollama.{kind}", "digest": digest(n), "size": size}

    def blob(n, data):
        put(f"blobs/sha256-{n:064x}", data)
    blob(1, gguf(llm(**{"general.file_type": 39})))
    blob(2, {"model_format": "gguf", "file_type": "unknown", "model_type": "25.2B"})
    blob(3, {"layers": [layer(1)], "config": {"digest": digest(2)}})
    blob(5, {"model_format": "safetensors", "file_type": "int4", "model_type": "4B", "context_length": 9000, "capabilities": ["completion", "vision"]})
    v2 = "manifests-v2/ollama.com/library"
    put(f"{v2}/a/7b", {"layers": [layer(1), layer(4, "image.projector", 5)], "config": {"digest": digest(2)}})
    put(f"{v2}/list/latest", {"manifests": [{"digest": digest(99)}, {"digest": digest(3)}]})
    put(f"{v2}/loop/latest", {"manifests": [{"digest": digest(6)}]})
    blob(6, {"manifests": [{"digest": digest(6)}]})
    put(f"{v2}/st/latest", {"layers": [{"mediaType": "application/vnd.ollama.image.tensor", "size": GB}], "config": {"digest": digest(5)}})
    put(f"{v2}/gone/latest", {"layers": [layer(98)]})
    put(f"{v2}/cloud/latest", {"layers": []})
    put(f"{v2}/odd/latest", {"layers": 5, "config": 7})
    put(f"{v2}/escape/latest", {"layers": [{**layer(1), "digest": "sha256:../../x"}]})
    put("manifests/registry.ollama.ai/library/a/7b", {"layers": [layer(1)]})
    put("manifests/hf.co/org/repo/Q4", {"layers": [layer(1)]})
    out = walk(tmp_path)  # recognised by its shape, wherever it is
    assert set(out) == {"a:7b", "list:latest", "st:latest", "escape:latest", "hf.co/org/repo:Q4"}
    assert facts(out["a:7b"]) == ("GGUF", "NVFP4", "2M", "vision", 4096)
    assert facts(out["st:latest"]) == ("SAFETENSORS", "INT4", "4B", "vision", 9000)


def test_docker_store(tmp_path, put):
    put("models.json", {"models": [{"id": digest(1), "tags": ["docker.io/ai/tiny:latest"]}, {"id": "../x", "tags": ["x"]}, 5]})
    put(f"manifests/sha256/{1:064x}", {"config": {"digest": digest(2)}, "layers": [{"mediaType": "application/vnd.docker.ai.gguf.v3", "digest": digest(3), "size": GB}]})
    put(f"blobs/sha256/{2:064x}", {"config": {"format": "gguf", "quantization": "Q4_K_M"}})
    put(f"blobs/sha256/{3:064x}", gguf(llm()))
    assert {n: facts(m) for n, m in walk(tmp_path).items()} == {"ai/tiny:latest": ("GGUF", "Q4_K_M", "2M", "chat", 4096)}


@pytest.fixture
def home(tmp_path, monkeypatch):
    for k in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME", "OLLAMA_MODELS", "LLAMA_CACHE", "MODELSCOPE_CACHE", "LOCALAI_MODELS_PATH", "NEURAL_MODEL_DIRS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (("USERPROFILE", ""), ("HOME", ""), ("APPDATA", "Roaming"), ("LOCALAPPDATA", "Local")):
        monkeypatch.setenv(k, str(tmp_path / v))
    monkeypatch.setattr(library, "custom_lines", lambda: [])
    monkeypatch.setattr(library, "_learned", {})
    return tmp_path


def test_places_follow_the_programs_settings(home, put, monkeypatch):
    elsewhere = str(home / "elsewhere")
    put(".lmstudio/settings.json", {"downloadsFolder": elsewhere, "x": 1})
    put("Roaming/Jan/settings.json", {"data_folder": "./relative"})
    put("Roaming/Comfy Desktop/settings.json", {"modelsDirs": [elsewhere, 5]})
    put("Roaming/nomic.ai/GPT4All.ini", f"[General]\nmodelPath={elsewhere}\n".encode())
    put(".config/lemonade/config.json", b"broken")
    monkeypatch.setenv("NEURAL_MODEL_DIRS", str(home / "mine"))
    dirs = library.model_dirs()
    assert {s for s, d in dirs if str(d) == elsewhere} == {"LM Studio", "ComfyUI", "GPT4All"} and ("mine", home / "mine") in dirs
    put("elsewhere/pub/repo/m.gguf", gguf(llm()))
    monkeypatch.setattr(library, "process_model_dirs", lambda: [])
    assert [(m["name"], m["provider"]) for m in library.scan_disk()] == [("m", "LM Studio")]  # once, though three programs share it


def test_a_drive_or_the_home_folder_is_never_searched(home, put):
    put("m.gguf", gguf(llm()))
    assert walk(home) == {} and library._too_broad(os.path.abspath(os.sep)) and library._too_broad(str(home.parent)) and not library._too_broad(str(home / "models"))


def test_links_cannot_loop(tmp_path, put):
    put("a/m.gguf", gguf(llm()))
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(tmp_path), str(tmp_path / "a" / "back"))
    else:
        (tmp_path / "a" / "back").symlink_to(tmp_path)
    assert len(list(library._walk("Test", tmp_path, set()))) == 1


def test_a_rescan_reads_only_what_changed(tmp_path, put, monkeypatch):
    f = put("m.gguf", gguf(llm()))
    reads = []
    real = modelfile.gguf
    def gguf_counted(path, size):
        reads.append(path)
        return real(path, size)
    monkeypatch.setattr(modelfile, "gguf", gguf_counted)
    for _ in range(3):
        modelfile.new_scan()
        assert walk(tmp_path)["m"]["quant"] == "Q4_K_M"
    f.write_bytes(gguf(llm(**{"general.file_type": 7}), data=99))
    assert walk(tmp_path)["m"]["quant"] == "Q8_0" and len(reads) == 2


# ------------------------------------------------------------ running programs

def test_folders_learned_from_command_lines(home, put, monkeypatch):
    for f in ("eng/one/Nova.newfmt", "eq/two/m.gguf", "pos/three/m.gguf", "rel/four/m.gguf", "comfy/main.py", "comfy/models/checkpoints/x", "home.gguf", "other/m.gguf", "pkg/x.py", "dir/five/x"):
        put(f)

    def run(name, *args, user="me", cwd=home):
        return SimpleNamespace(info={"name": name, "cmdline": [name, *map(str, args)], "username": user}, cwd=lambda: str(cwd))
    programs = [
        run("nova.exe", "--serve", "--model", home / "eng/one/Nova.newfmt", "--kv", "x"), run("llama-server.exe", f"--model={home / 'eq/two/m.gguf'}"),
        run("koboldcpp.exe", home / "pos/three/m.gguf"), run("llama-server.exe", "-m", "four/m.gguf", cwd=home / "rel"), run("python.exe", "main.py", cwd=home / "comfy"),
        run("engine.exe", "--models-dir", home / "dir/five"),
        run("a.exe", "--model", home / "home.gguf"), run("b.exe", "--model-dir", home), run("c.exe", "--model-dir", os.path.abspath(os.sep)), run("d.exe", "-m", home / "other/m.gguf", user="you"),
        run("python.exe", "-m", "pkg"), run("e.exe", "--model", "gpt:7b"), run("f.exe", "--model", r"\\server\share\m.gguf"), run("g.exe", "--model"), run("h.exe")]
    monkeypatch.setattr(library.psutil, "Process", lambda: SimpleNamespace(username=lambda: "me"))
    monkeypatch.setattr(library.psutil, "process_iter", lambda attrs: programs)
    want = {home / p for p in ("eng/one", "eq/two", "pos/three", "rel/four", "comfy/models", "dir/five")}
    assert set(library.process_model_dirs()) == want
    assert library._learned[os.path.realpath(home / "eng/one")] == ("Nova", {"newfmt"})
    programs.clear()  # stopped programs: their files are still there
    assert set(library.process_model_dirs()) == want
    (home / "eng/one/Nova.newfmt").unlink()
    (home / "eng/one").rmdir()
    assert set(library.process_model_dirs()) == want - {home / "eng/one"}
    programs += [run("x.exe", "--model-dir", put(f"many/{i}/x").parent) for i in range(library.MAX_LEARNED + 5)]
    assert len(library.process_model_dirs()) == library.MAX_LEARNED


# ------------------------------------------------------------ served models and their files

def served(name, provider="LM Studio", size=0.0, **kw):
    return {**model_entry(name, provider, size * GB), **kw}


FILE = dict(size=5 * GB, params="7.2B", family="llama", fmt="GGUF", task="chat", context_max=8192)


def on_disk(name, provider="LM Studio", quant="", **kw):
    a = {**FILE, **kw}
    return model_entry(name, provider, a["size"], quant, a["params"], a["family"], False, a["fmt"], a["task"], a["context_max"])


@pytest.mark.parametrize("name, file", [
    ("org/nova-7b", "Nova-7B-Q4_K_M"), ("nova-7b@q4_k_m", "Nova-7B.Q4_K_M"), ("NOVA-7B-Q4_K_M.gguf", "nova-7b-q4_k_m"), ("org/Nova-7B-GGUF:Q4_K_M", "Nova-7B-UD-Q4_K_M"),
    ("nova-7b", "Nova-7B-Instruct-Q4_K_M"), ("nova_7b", "pub/Nova-7B-GGUF"), ("C:\\models\\Nova-7B-Q4_K_M-00001-of-00002.gguf", "Nova-7B-Q4_K_M")])
def test_a_served_model_and_its_file_are_one(name, file):
    out = library.merge([served(name)], [on_disk(file)], set())
    assert len(out) == 1 and out[0]["name"] == name and out[0]["provider"] == "LM Studio"
    assert (out[0]["size_gb"], out[0]["family"], out[0]["format"], out[0]["task"], out[0]["context_max"]) == (5, "llama", "GGUF", "chat", 8192)


@pytest.mark.parametrize("one, file", [
    (served("nova2.5-7b"), on_disk("Nova2-57B")), (served("nova-7b"), on_disk("Nova-70B-Q4_K_M")), (served("nova"), on_disk("Nova-Coder-7B")),
    (served("nova-7b-q8_0"), on_disk("Nova-7B-Q4_K_M")), (served("nova-7b", quant="F16"), on_disk("pub/Nova-7B", quant="BF16")),
    (served("orgA/nova-7b"), on_disk("orgB/Nova-7B")), (served("nova-7b", size=9), on_disk("Nova-7B-Q4_K_M")), (served("nova:7b", "Ollama"), on_disk("Nova-7B")),
    (served("nova-7b", "vLLM"), on_disk("Nova-7B-Instruct", "Hugging Face")), (served("nova-7b", remote=True), on_disk("nova-7b"))])
def test_no_wrong_match(one, file):
    out = library.merge([one], [file], set())
    assert len(out) == 2 and out[0]["family"] == ""


def test_match_chooses_by_quantisation_and_never_guesses():
    disk = [on_disk("Nova-7B-Q4_K_M"), on_disk("Nova-7B-Q8_0", size=8 * GB)]
    assert library.merge([served("nova-7b", quant="Q8_0")], disk, set())[0]["size_gb"] == 8
    out = library.merge([served("nova-7b")], disk, set())
    assert out[0]["size_gb"] == 0 and len(out) == 3


def test_alias_is_matched_through_its_file():
    out = library.merge([served("my-model", "Nova", file="Nova-7B-NVFP4.newfmt")], [on_disk("Nova-7B-NVFP4", "Nova", fmt="NEWFMT")], {"Nova"})
    assert [(m["name"], m["format"]) for m in out] == [("my-model", "NEWFMT")]


def test_which_files_stay_listed():
    disk = [on_disk("a", "LM Studio"), on_disk("b", "llama.cpp"), on_disk("c:7b", "Ollama"), on_disk("d", "LM Studio", fmt="NEWFMT")]
    names = [(m["name"], m["provider"]) for m in library.merge([], disk, {"LM Studio", "llama.cpp"})]
    # LM Studio lists all it can run; llama.cpp only what it has loaded
    assert names == [("b", "llama.cpp (file)"), ("c:7b", "Ollama (offline)"), ("d", "LM Studio (file)")]


def test_ollama_says_unknown_for_newer_types():
    out = library.merge([served("a:7b", "Ollama", 5, quant="unknown")], [on_disk("a:7b", "Ollama", quant="NVFP4")], {"Ollama"})
    assert [m["quant"] for m in out] == ["NVFP4"]
