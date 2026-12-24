"""Reads what model files say about themselves. Only headers and configs: weights are never loaded.

Facts are a dict with some of: fmt, quant, params (a number), family, task, context_max, experts, name, file, size.
"part" means that the file is no model of its own: "projector", "add-on" or "incomplete"."""
import json
import os
import re
import struct
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

Facts = Dict[str, Any]
Files = Dict[str, os.stat_result]  # one folder: {file name: stat}

MB = 1024 ** 2
GGUF_READS = (8 * MB, 64 * MB)  # most headers fit in the first; a large vocabulary makes them longer
JSON_MAX = 32 * MB
BIG = 500 * MB  # a file of unknown format this large in a model folder is taken to be a model
SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
ONLINE_ONLY = 0x1000 | 0x400000  # OneDrive placeholder: reading it would start a download

# enum llama_ftype in llama.h and enum ggml_type in ggml.h, by number
FTYPES = dict(enumerate(
    "F32 F16 Q4_0 Q4_1 - - - Q8_0 Q5_0 Q5_1 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K IQ2_XXS IQ2_XS Q2_K_S IQ3_XS IQ3_XXS IQ1_S "
    "IQ4_NL IQ3_S IQ3_M IQ2_S IQ2_M IQ4_XS IQ1_M BF16 - - - TQ1_0 TQ2_0 MXFP4 NVFP4 Q1_0 Q2_0 FP8".split()))
GGML_TYPES = dict(enumerate(
    "F32 F16 Q4_0 Q4_1 - - Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 F64 "
    "IQ1_M BF16 - - - TQ1_0 TQ2_0 - - - MXFP4 NVFP4 Q1_0 Q2_0 FP8".split()))
DTYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "BF16": "BF16", "F16": "F16", "F32": "F32", "F64": "F64",
          **dict.fromkeys(("F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ"), "FP8")}

IMAGE_ARCHS = {"flux", "sd1", "sdxl", "sd3", "aura", "hidream", "cosmos", "ltxv", "hyvid", "wan", "lumina2", "qwen_image"}
AUDIO = re.compile(r"whisper|wav2vec|hubert|wavlm|tts|asr|audio|speech|parakeet|wavtokenizer|kokoro|moshi|zonos|voca|vits|bark|musicgen|encodec", re.I)
EMBEDDING = re.compile(r"bert|roberta|mpnet|minilm|electra|embed|t5encoder|^clip|siglip|^bge|^gte|^e5", re.I)
DRAFT = re.compile(r"assistant$|^eagle|^dflash|draft", re.I)  # helpers of a larger model
# Tasks that no model server offers: classifying, detecting, segmenting.
OTHER_TASKS = re.compile(r"For(Token|Image|Audio|Video|MultipleChoice|QuestionAnswering|NextSentence|ObjectDetection|DepthEstimation)|Segmentation|Detection$")
IMAGE_TENSORS = ("model.diffusion_model.", "diffusion_model.", "double_blocks.", "joint_blocks.", "transformer_blocks.", "input_blocks.", "single_blocks.")
LORA_TENSOR = re.compile(r"lora_|\.lora\.|hada_w|lokr_")
# Tensors that describe a quantisation: they are not parameters of the model.
SIDE_TENSOR = re.compile(r"\.(scales|biases|\w*scale|\w*zero_point|qzeros|g_idx|SCB|absmax|\w*quant_map|quant_state\S*|position_ids)$")
# Folder names of ComfyUI and similar programs. The first group holds only parts of image models.
PART_DIRS = {"lora", "loras", "vae", "vae_approx", "text_encoder", "text_encoders", "clip", "clip_vision", "controlnet", "t2i_adapter", "ipadapter",
             "style_models", "hypernetworks", "upscale_models", "latent_upscale_models", "model_patches", "photomaker", "gligen", "audio_encoders", "esrgan"}
IMAGE_DIRS = {"checkpoints", "diffusion_models", "unet", "stable-diffusion"}
# Extensions of large files that are not models, or that do not say what they are.
NOT_WEIGHTS = set(
    "json txt md yaml yml xml html py js jinja csv tsv jsonl parquet arrow db sqlite sqlite3 log bak old lock index idx zip 7z rar tar gz tgz xz bz2 zst "
    "iso img vhd vhdx vmdk qcow2 msi exe dll lib so pdb pak ucas utoc whl nupkg cab mp4 mkv mov avi webm mp3 wav flac ogg png jpg jpeg webp gif tif tiff psd "
    "exr pdf bin dat data cache tmp temp part partial crdownload incomplete download downloading aria2 opdownload blend fbx dmp etl gguf safetensors".split())

Parser = Callable[[str, int], Facts]
_cache: Dict[Tuple[str, str], Tuple[int, int, Facts]] = {}
_previous: Dict[Tuple[str, str], Tuple[int, int, Facts]] = {}


def new_scan() -> None:
    """Forgets the files that the scan before this one did not see."""
    global _cache, _previous
    _previous, _cache = _cache, {}


def read(parser: Parser, path: str, st: os.stat_result) -> Facts:
    """Facts of one file, read again only when its size or date changes. {}: it could not be read or understood."""
    key = (parser.__name__, path)
    hit = _cache.get(key) or _previous.get(key)
    if not hit or hit[:2] != (st.st_size, st.st_mtime_ns):
        if getattr(st, "st_file_attributes", 0) & ONLINE_ONLY:
            return {}
        try:
            facts = parser(path, st.st_size)
        except OSError:
            return {}  # in use or moved: try again at the next scan
        except (ValueError, TypeError, LookupError, AttributeError, OverflowError, RecursionError, struct.error):
            facts = {}  # not what the format promises
        hit = (st.st_size, st.st_mtime_ns, facts)
    _cache[key] = hit
    return hit[2]


def number(v: Any, top: float = 1e9) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v <= top else 0


def text(v: Any) -> str:
    return re.sub(r"[^\w .+/-]", "", v[:200])[:48].strip() if isinstance(v, str) else ""


def child(d: Any, *keys: str) -> Dict[str, Any]:
    """The first of these keys that holds an object."""
    return next((d[k] for k in keys if isinstance(d.get(k), dict)), {}) if isinstance(d, dict) else {}


# ------------------------------------------------------------ GGUF and GGML

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_header(buf: bytes, kv: Dict[str, Any], elements: Dict[int, int]) -> int:
    """Fills kv and elements ({tensor type: weights}). Returns the least size the whole file must have.
    struct.error: the buffer ends before the header does. Every step moves forward, so the buffer limits the work."""
    u32, u64 = struct.Struct("<I").unpack_from, struct.Struct("<Q").unpack_from
    pos = 24

    def string() -> str:
        nonlocal pos
        start = pos + 8
        pos = start + u64(buf, pos)[0]
        if pos > len(buf):
            raise struct.error("short")
        return buf[start:min(pos, start + 200)].decode("utf-8", "replace")

    n_tensors, n_kv = struct.unpack_from("<QQ", buf, 8)
    for _ in range(n_kv):
        key, kind = string(), u32(buf, pos)[0]
        pos += 4
        value: Any = None
        if kind == 8:
            value = string()
        elif kind == 9:
            item, count = u32(buf, pos)[0], u64(buf, pos + 4)[0]
            pos += 12
            if item == 8:  # the vocabulary is only stepped over
                for _ in range(count):
                    pos += 8 + u64(buf, pos)[0]
            else:
                pos += count * struct.calcsize(_SCALARS[item])
        else:
            value = struct.unpack_from(_SCALARS[kind], buf, pos)[0]
            pos += struct.calcsize(_SCALARS[kind])
        if not key.startswith("tokenizer.") or key == "tokenizer.chat_template":
            kv[key] = value
    last = 0
    for _ in range(n_tensors):
        string()
        dims = u32(buf, pos)[0]
        if dims > 8:
            raise ValueError("not a tensor")
        *shape, kind, offset = struct.unpack_from(f"<{dims}QIQ", buf, pos + 4)
        pos += 16 + 8 * dims
        count = 1
        for d in shape:
            count *= d
        elements[kind] = elements.get(kind, 0) + count
        last = max(last, offset)
    align = number(kv.get("general.alignment"), 65536) or 32
    return pos + -pos % align + last + 1 if n_tensors else pos


def gguf(path: str, size: int) -> Facts:
    kv: Dict[str, Any] = {}
    elements: Dict[int, int] = {}
    with open(path, "rb") as f:
        buf = f.read(GGUF_READS[0])
        if buf[:4] != b"GGUF":
            return {"part": "incomplete"}  # many downloads start as a file of zeros
        if len(buf) >= 8 and struct.unpack_from("<I", buf, 4)[0] not in (2, 3):
            return {"fmt": "GGUF"}  # big-endian, or newer than this program
        for more in (GGUF_READS[1], 0):
            try:
                if _gguf_header(buf, kv, elements) > size:
                    return {"part": "incomplete"}
                break
            except (struct.error, OverflowError):
                elements.clear()
                if len(buf) >= size:
                    return {"part": "incomplete"}
                buf += f.read(more)
    arch, kind = text(kv.get("general.architecture")), kv.get("general.type")
    if arch in ("clip", "mmproj", "clip-vision") or kind == "mmproj":
        return {"part": "projector", "task": "audio" if kv.get("clip.has_audio_encoder") and not kv.get("clip.has_vision_encoder") else "vision"}
    vocabulary_only = not elements and len(buf) >= size and number(kv.get("split.count")) < 2
    if kind in ("adapter", "imatrix") or DRAFT.search(arch) or vocabulary_only:
        return {"part": "add-on"}
    pooling = kv.get(f"{arch}.pooling_type")
    task = ("rerank" if pooling == 4 else "embedding" if pooling in (1, 2, 3) else "image" if arch in IMAGE_ARCHS else "audio" if AUDIO.search(arch)
            else "embedding" if EMBEDDING.search(arch) else "vision" if kv.get(f"{arch}.vision.block_count") else "chat" if kv.get("tokenizer.chat_template") else "")
    quant = FTYPES.get(kv.get("general.file_type"), "-")
    if quant == "-" and elements:  # the type most of the weights have
        quant = GGML_TYPES.get(max(elements, key=lambda t: elements[t]), "-")
    return {"fmt": "GGUF", "family": arch, "name": text(kv.get("general.name")), "quant": quant.strip("-"), "params": number(sum(elements.values()), 1e14),
            "context_max": number(kv.get(f"{arch}.context_length")), "experts": number(kv.get(f"{arch}.expert_count")), "task": task}


def ggml(path: str, size: int) -> Facts:
    """The older format, still used by whisper.cpp."""
    with open(path, "rb") as f:
        head = f.read(48)
    if head[:4] != b"lmgg":
        return {}
    h = struct.unpack("<11i", head[4:])
    # whisper: n_vocab, n_audio_ctx ... ftype
    return {"fmt": "GGML", "family": "whisper", "task": "audio", "quant": FTYPES.get(h[10] % 1000, "-").strip("-")} if h[0] > 51000 and h[1] == 1500 else {}


# ------------------------------------------------------------ safetensors

def safetensors(path: str, size: int) -> Facts:
    """How many weights of each type the file holds. "packed" counts the bytes of integer tensors: how many weights those are depends on the quantisation."""
    with open(path, "rb") as f:
        head = f.read(8)
        n = struct.unpack("<Q", head)[0] if len(head) == 8 else size
        if 8 + n > size:
            return {"part": "incomplete"}
        if n > JSON_MAX:
            return {}
        tensors = json.loads(f.read(n))
    meta = tensors.pop("__metadata__", None)
    dtypes: Counter = Counter()
    packed = end = 0
    task = ""
    for name, t in tensors.items():
        first, last = t["data_offsets"]
        end = max(end, last)
        if LORA_TENSOR.search(name):
            return {"part": "add-on"}
        if name.startswith(IMAGE_TENSORS):
            task = "image"
        if SIDE_TENSOR.search(name):
            continue
        if t["dtype"][0] in "IU":
            packed += last - first
            continue
        count = 1
        for d in t["shape"][:8]:
            count *= number(d, 1e14)
        dtypes[t["dtype"]] += count
    if 8 + n + end > size:
        return {"part": "incomplete"}
    return {"dtypes": dict(dtypes), "packed": packed, "mlx": isinstance(meta, dict) and meta.get("format") == "mlx", "task": task}


# ------------------------------------------------------------ configs

def json_file(path: str, size: int) -> Facts:
    if size > JSON_MAX:
        return {}
    with open(path, "rb") as f:
        data = json.loads(f.read(JSON_MAX))
    return data if isinstance(data, dict) else {}


def _inner(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The language model inside a multimodal config."""
    return child(cfg, "text_config", "llm_config", "language_config") or child(child(cfg, "thinker_config"), "text_config")


def quantisation(cfg: Dict[str, Any]) -> Tuple[str, str, float]:
    """(file format when it has its own, name, bits per weight) from the config of a safetensors model."""
    q = child(cfg, "quantization_config", "compression_config") or child(_inner(cfg), "quantization_config") or child(cfg, "quantization")
    method = text(q.get("quant_algo") or q.get("quant_method")).lower()
    bits = next((float(q[k]) for k in ("bits", "w_bit", "nbits", "weight_bits") if number(q.get(k), 64)), 4.0 if q.get("load_in_4bit") else 8.0 if q.get("load_in_8bit") else 0.0)
    if method in ("exl2", "exl3"):
        return method.upper(), f"{bits:g}BPW" if bits else "", bits
    fmt = "MLX" if not method and bits and "group_size" in q else ""
    known = next((x for x in ("nvfp4", "mxfp4", "fp8") if x in f"{method} {q.get('format')} {q.get('mode')}".lower()), "")
    if known:
        return fmt, known.upper(), 8.0 if known == "fp8" else 4.0
    if method == "compressed-tensors":
        w = child(next(iter(child(q, "config_groups").values()), {}), "weights")
        bits = float(number(w.get("num_bits"), 64))
        return "", f"{'FP' if w.get('type') == 'float' else 'INT'}{bits:g}" if bits else "", bits
    label = {"bitsandbytes": "BNB"}.get(method, method.upper())
    return fmt, label if not bits or re.search(r"\d", label) else f"{label} {bits:g}BIT".strip(), bits


def config(cfg: Dict[str, Any], files: Iterable[str] = ()) -> Facts:
    """What a Hugging Face config.json says. {}: it does not describe a model. files: the names beside it."""
    archs = cfg.get("architectures")
    arch, kind = text(archs[0]) if isinstance(archs, list) and archs else "", text(cfg.get("model_type"))
    if not arch and not kind:
        return {}
    if "ForSequenceClassification" in arch:
        labels = cfg.get("id2label")
        if (len(labels) if isinstance(labels, dict) else number(cfg.get("num_labels"))) != 1:
            return {"part": "add-on"}  # sorts text into classes
        task = "rerank"
    elif OTHER_TASKS.search(arch):
        return {"part": "add-on"}
    elif AUDIO.search(f"{kind} {arch}"):
        task = "audio"
    elif {"modules.json", "config_sentence_transformers.json"} & set(files) or (EMBEDDING.search(kind or arch) and "CausalLM" not in arch):
        task = "embedding"
    elif child(cfg, "vision_config", "vit_config") or child(child(cfg, "thinker_config"), "vision_config"):
        task = "vision"
    elif child(cfg, "audio_config"):
        task = "audio"
    else:
        task = "chat" if re.search(r"CausalLM|LMHead|ForConditionalGeneration", arch) or "AutoModelForCausalLM" in child(cfg, "auto_map") else ""

    def first(*keys: str) -> int:
        return next((n for c in (cfg, _inner(cfg)) for k in keys if (n := number(c.get(k)))), 0)
    return {"family": kind or arch, "task": task, "experts": first("num_experts", "num_local_experts", "n_routed_experts"),
            "context_max": 0 if task == "audio" else first("max_position_embeddings", "n_positions", "max_seq_len", "max_sequence_length", "seq_length", "n_ctx")}


def openvino(path: str, size: int) -> Facts:
    """The weight compression is noted at the end of the .xml."""
    with open(path, "rb") as f:
        f.seek(max(size - 65536, 0))
        m = re.search(rb'<weight_compression>.*?<mode value="(\w+)"', f.read(65536), re.S)
    return {"quant": m[1].decode().upper()} if m else {}


# ------------------------------------------------------------ folders

def _groups(files: Files, ext: str) -> Dict[str, List[str]]:
    """{name without shard number: its files}. With shards missing it is still being downloaded, and left out."""
    out: Dict[str, List[str]] = {}
    want: Dict[str, int] = {}
    for n in sorted(files):
        if n.lower().endswith(ext):
            stem = n[:-len(ext)]
            m = SHARD.search(stem)
            stem = SHARD.sub("", stem)
            out.setdefault(stem, []).append(n)
            want[stem] = int(m[2]) if m else 1
    return {k: v for k, v in out.items() if len(v) >= want[k]}


def _size(files: Files, names: Iterable[str]) -> int:
    return sum(files[n].st_size for n in names)


def _weights(folder: str, files: Files, names: List[str], fmt: str = "", quant: str = "", bits: float = 0) -> Facts:
    """Facts of one safetensors model, added up over its shards."""
    parts = [read(safetensors, os.path.join(folder, n), files[n]) for n in names]
    broken = next((p for p in parts if p.get("part")), None)
    if broken:
        return broken
    dtypes: Counter = Counter()
    for p in parts:
        dtypes.update(p.get("dtypes") or {})
    packed, floats = sum(p.get("packed") or 0 for p in parts), sum(dtypes.values())
    exl = fmt.startswith("EXL")
    if not quant and not exl and dtypes and floats >= packed:
        quant = DTYPES.get(max(dtypes, key=lambda d: dtypes[d]), "")
    # EXL files hold more than the weights, and integers of unknown width cannot be counted
    params = 0 if exl or (packed > floats * 0.02 and not bits) else floats + (int(packed * 8 / bits) if bits else 0)
    return {"fmt": fmt or ("MLX" if any(p.get("mlx") for p in parts) else "SAFETENSORS"), "quant": quant, "params": number(params, 1e14),
            "size": _size(files, names), "task": next((p["task"] for p in parts if p.get("task")), "")}


def folder_model(folder: str, files: Files, dirs: List[str], listing: Callable[[str], Tuple[Files, List[str]]]) -> Facts:
    """Facts of a folder that is one model as a whole. {}: it is not. "part": it is, but must not be listed."""
    def load(name: str) -> Facts:
        return read(json_file, os.path.join(folder, name), files[name]) if name in files else {}

    if "model_index.json" in files:  # a Diffusers pipeline: its parts are in subfolders
        size, quant = 0, ""
        for d in dirs:
            sub, _ = listing(d)
            names = [n for g in (_groups(sub, ".safetensors") or _groups(sub, ".bin")).values() for n in g]
            size += _size(sub, names)
            if os.path.basename(d) in ("transformer", "unet") and names:
                quant = _weights(d, sub, names).get("quant", "")
        pipe = text(load("model_index.json").get("_class_name"))
        return {"fmt": "SAFETENSORS", "family": pipe, "quant": quant, "task": "audio" if AUDIO.search(pipe) else "image", "size": size} if size else {"part": "incomplete"}

    cfg = load("config.json")
    about = config(cfg, files)
    if "genai_config.json" in files:  # ONNX Runtime GenAI
        m = child(load("genai_config.json"), "model")
        kind = text(m.get("type"))
        size = sum(s.st_size for n, s in files.items() if re.search(r"\.onnx$|[._]data$|\.bin$", n, re.I))
        task = "audio" if AUDIO.search(kind) or child(m, "speech") else "vision" if child(m, "vision") else "chat"
        return {"fmt": "ONNX", "family": kind, "context_max": number(m.get("context_length")), "task": task, "size": size} if size else {"part": "incomplete"}
    ir = [n[:-4] for n in files if n.startswith("openvino_") and n.endswith(".xml") and n[:-4] + ".bin" in files]
    if ir:
        main = max(ir, key=lambda n: files[n + ".bin"].st_size) + ".xml"
        return {**about, "part": "", "fmt": "OPENVINO", "size": _size(files, (n + ".bin" for n in ir)), **read(openvino, os.path.join(folder, main), files[main])}
    if not about or about.get("part"):
        return about

    if any(n.lower().endswith(".safetensors") for n in files):
        groups = _groups(files, ".safetensors")
        if "model" in groups:
            groups = {"model": groups["model"]}
        elif len(groups) > 1:
            groups.pop("consolidated", None)  # the same weights again, in Mistral's own layout
        names = [n for g in groups.values() for n in g]
        if not child(cfg, "quantization_config") and "hf_quant_config.json" in files:  # NVIDIA ModelOpt
            cfg = {**cfg, "quantization_config": child(load("hf_quant_config.json"), "quantization")}
        facts = _weights(folder, files, names, *quantisation(cfg)) if names else {"part": "incomplete"}
        return facts if facts.get("part") else {**facts, **about, "task": facts["task"] or about["task"]}
    if any(n.lower().endswith(".gguf") for n in files):
        return {}  # each file is a model
    names = _groups(files, ".bin").get("pytorch_model") or []
    if names:
        dtype = next((d for c in (cfg, _inner(cfg)) for d in (c.get("dtype"), c.get("torch_dtype")) if isinstance(d, str)), "")
        return {**about, "fmt": "PYTORCH", "size": _size(files, names), "quant": quantisation(cfg)[1] or DTYPES.get(dtype, "")}
    sub = next((d for d in dirs if os.path.basename(d) == "onnx"), "")
    onnx = listing(sub)[0] if sub else files
    # shortcut: the .onnx files are taken to be variants of one model, so a separate encoder and decoder count as the larger of the two; read their graphs if that matters
    variants = [sum(s.st_size for f, s in onnx.items() if f.startswith(n)) for n in onnx if n.endswith(".onnx")]
    if variants:
        return {**about, "fmt": "ONNX", "size": max(variants)}
    others: Counter = Counter()
    for n, s in files.items():
        if extension(n) not in NOT_WEIGHTS:
            others[extension(n)] += s.st_size
    ext, size = max(others.items(), key=lambda x: x[1], default=("", 0))
    return {**about, "fmt": ext.upper(), "size": size} if ext and size >= BIG / 10 else {}


def extension(name: str) -> str:
    m = re.search(r"\.([a-z][a-z0-9_]{1,11})$", name.lower())
    return m[1] if m else ""


def loose_models(folder: str, files: Files, places: set, unknown: Optional[set] = None) -> List[Facts]:
    """Files that are a model each. places: names of the folders above, in lower case. unknown: accept only these unknown extensions (None: any)."""
    if places & PART_DIRS:
        return []
    out: List[Facts] = []
    projector = ""
    for stem, names in _groups(files, ".gguf").items():
        parts = [read(gguf, os.path.join(folder, n), files[n]) for n in names]
        part = next((p for p in parts if p.get("part")), None)
        if part:
            projector = projector or part.get("task", "")
        elif "mmproj" not in stem.lower():  # one that could not be read
            out.append({"fmt": "GGUF", **parts[0], "file": stem, "size": _size(files, names), "params": sum(p.get("params") or 0 for p in parts)})
    # a projector belongs to the model beside it; among different models it is not known to which
    if projector and len({m.get("family") for m in out}) == 1:
        for m in out:
            m["task"] = projector if m.get("task") in ("chat", "", None) else m["task"]
    if "adapter_config.json" not in files:
        for stem, names in _groups(files, ".safetensors").items():
            facts = _weights(folder, files, names)
            if not facts.get("part") and (facts["task"] or facts["size"] >= BIG):
                out.append({**facts, "file": stem})
    big: Dict[Tuple[str, str], int] = {}
    for n, s in files.items():
        ext = extension(n)
        stem = n[:-len(ext) - 1]
        facts = read(ggml, os.path.join(folder, n), s) if ext in ("bin", "ggml") else {}
        if facts:
            out.append({**facts, "file": stem, "size": s.st_size})
        elif ext and ext not in NOT_WEIGHTS and (unknown is None or ext in unknown):
            stem = re.sub(r"[-_.](part-?)?\d{1,5}[-_](of[-_])?\d{1,5}$", "", stem)
            big[stem, ext] = big.get((stem, ext), 0) + s.st_size
    out += [{"fmt": ext.upper(), "file": stem, "size": size} for (stem, ext), size in big.items() if size >= BIG]
    if places & IMAGE_DIRS:
        for m in out:
            m["task"] = "image"
    return out
