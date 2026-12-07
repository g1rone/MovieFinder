import hashlib
import json
import math
import shutil
from pathlib import Path


MODEL = "Qwen/Qwen3-Embedding-4B"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
PREFIX = "Instruct: Retrieve a movie whose plot, characters or other details match the user's recollection.\nQuery: "
TARGET = 500000
CONFIG = {"name": "cross_trained_30_0.5", "base": {"name": "query_lora_rrf", "method": "rrf", "depth": 1000, "booster": "new", "encoder": "lora"}, "cross": "trained", "cross_depth": 30, "weight": 0.5}


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def signature(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "bytes": stat.st_size, "mtime": stat.st_mtime_ns}


def key(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def stage_path(cache, name, config):
    return cache / name / key({"version": "movie_search_v4_1", "config": config})


def checkpoint(directory, groups_count, batch, kind):
    steps = math.ceil(groups_count / batch)
    path = directory / ("epoch_2_step_" + str(steps))
    marker = path / "complete.json"
    if not marker.is_file():
        return None
    if load_json(marker) != {"epoch": 2, "step": steps, "kind": kind}:
        return None
    return path


def discover(root, group_file=None):
    """Find exactly the completed v11 artifacts. Never creates an index or trains."""
    root = Path(root).resolve()
    corpus = root / "data" / "corpus_v7.jsonl"
    cache = root / ".cache" / "final_optimization"
    v11 = cache / "v11_full_search"
    frozen = root / "results" / "v11_full_search" / "frozen_config.json"
    if not frozen.is_file():
        raise FileNotFoundError(frozen)
    if load_json(frozen) != CONFIG:
        raise ValueError("local frozen config differs from the measured 85.5% configuration; inspect " + str(frozen))
    sig = signature(corpus)
    config = {"model": MODEL, "model_files": MODEL, "corpus": sig, "length": 512, "overlap": 64}
    dense = None
    for folder in ["v7_ranking", "v10_expansion", "v11_full_search"]:
        path = stage_path(cache / folder, "full_embeddings", config) / "chunks"
        if (path / "complete.json").is_file():
            dense = path
            break
    if dense is None:
        raise FileNotFoundError("no completed Qwen 4B index matching current corpus signature; do not rebuild. Check original corpus path/mtime.")
    bm25_dir = stage_path(cache / "v10_expansion", "bm25", {"corpus": sig, "rule": "project_bm25_v1"})
    if not (bm25_dir / "complete.json").is_file():
        raise FileNotFoundError("completed v10 BM25 missing: " + str(bm25_dir))
    if group_file is None:
        files = sorted((v11 / "groups").glob("*/groups.json"))
    else:
        files = [Path(group_file)]
    pairs = []
    for path in files:
        settings_path = path.parent / "run_settings.json"
        if not settings_path.is_file():
            continue
        group_settings = load_json(settings_path)["config"]
        if group_settings.get("negatives") != 4 or group_settings.get("rule") != "max_chunk_v1":
            continue
        mine_settings_path = Path(group_settings["mine"]) / "run_settings.json"
        if not mine_settings_path.is_file():
            continue
        mine_settings = load_json(mine_settings_path)["config"]
        if mine_settings.get("corpus") != sig or mine_settings.get("vectors") != signature(dense / "vectors.npy"):
            continue
        count = len(load_json(path))
        group_sig = signature(path)
        lora_config = {"groups": group_sig, "model": MODEL, "batch": 2, "epochs": 2, "lr": 5e-6, "rule": "query_only_v1"}
        cross_config = {"groups": group_sig, "model": CROSS_MODEL, "batch": 4, "epochs": 2, "lr": 2e-5, "rule": "group_ce_full_v1"}
        adapter = checkpoint(stage_path(v11, "query_lora", lora_config), count, 2, "query_lora")
        cross = checkpoint(stage_path(v11, "cross", cross_config), count, 4, "cross")
        if adapter is not None and cross is not None:
            pairs.append((path, adapter, cross))
    if len(pairs) != 1:
        raise RuntimeError("expected one matching completed checkpoint pair; found " + str(pairs) + ". Set group_file explicitly if multiple valid runs exist.")
    groups, adapter, cross = pairs[0]
    result = {"corpus": corpus, "dense": dense, "bm25": bm25_dir / "index.sqlite3", "adapter": adapter, "cross": cross, "groups": groups, "base_model": MODEL}
    validate(result)
    return result


def validate(assets):
    corpus = Path(assets["corpus"])
    dense = Path(assets["dense"])
    adapter = Path(assets["adapter"])
    cross = Path(assets["cross"])
    paths = [corpus, dense / "complete.json", dense / "settings.json", dense / "vectors.npy", dense / "ids.jsonl", Path(assets["bm25"]), adapter / "adapter_config.json", adapter / "complete.json", cross / "config.json", cross / "complete.json"]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not ((adapter / "adapter_model.safetensors").is_file() or (adapter / "adapter_model.bin").is_file()):
        raise FileNotFoundError("LoRA weights missing: " + str(adapter))
    if not (list(cross.glob("*.safetensors")) or list(cross.glob("pytorch_model*.bin"))):
        raise FileNotFoundError("cross-encoder weights missing: " + str(cross))
    done = load_json(dense / "complete.json")
    settings = load_json(dense / "settings.json")
    if done["movies"] != TARGET or settings["model"] != MODEL or settings["bytes"] != corpus.stat().st_size:
        raise ValueError("dense index does not match the expected 500k Qwen 4B corpus")
    for path, kind in [(adapter, "query_lora"), (cross, "cross")]:
        marker = load_json(path / "complete.json")
        if marker["epoch"] != 2 or marker["kind"] != kind:
            raise ValueError("unexpected checkpoint: " + str(path))
    return assets


def load_assets(root, group_file=None):
    root = Path(root).resolve()
    manifest = root / "data" / "movie_search_assets.json"
    if manifest.is_file():
        value = load_json(manifest)
        if value["config"] != CONFIG:
            raise ValueError("unexpected portable search config")
        assets = {}
        for name, path in value["paths"].items():
            if name == "base_model" and path == MODEL:
                assets[name] = MODEL
            else:
                assets[name] = root / path
        return validate(assets)
    return discover(root, group_file=group_file)


def export_assets(root, assets, destination, include_base=False):
    """Copy inference files only. Run explicitly, not on normal notebook execution."""
    root = Path(root).resolve()
    dest = Path(destination).resolve()
    if dest == root or root in dest.parents and dest.name in ["data", "src", ".cache", "results"]:
        raise ValueError("choose a separate handoff directory")
    validate(assets)
    relative = {"corpus": "data/corpus_v7.jsonl", "dense": "search_assets/dense", "bm25": "search_assets/bm25/index.sqlite3", "adapter": "search_assets/query_lora", "cross": "search_assets/cross", "base_model": MODEL}
    files = [(Path(assets["corpus"]), dest / relative["corpus"]), (Path(assets["bm25"]), dest / relative["bm25"])]
    for name in ["vectors.npy", "ids.jsonl", "settings.json", "complete.json"]:
        files.append((Path(assets["dense"]) / name, dest / relative["dense"] / name))
    for label in ["adapter", "cross"]:
        source = Path(assets[label])
        for path in source.rglob("*"):
            if path.is_file() and path.name not in ["optimizer.pt", "scheduler.pt", "training_args.bin", "rng_state.pth"]:
                files.append((path, dest / relative[label] / path.relative_to(source)))
    if "groups" in assets:
        # For audit only, no training occurs. Can be omitted from deployment.
        pass
    if include_base:
        from huggingface_hub import snapshot_download
        source = Path(assets["base_model"])
        if not source.is_dir():
            source = Path(snapshot_download(MODEL, local_files_only=True))
        relative["base_model"] = "search_assets/qwen4b"
        for path in source.rglob("*"):
            if path.is_file():
                files.append((path, dest / relative["base_model"] / path.relative_to(source)))
    needed = sum(source.stat().st_size for source, target in files)
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest).free < needed:
        raise OSError("not enough free disk for export; need about " + str(round(needed / 1024**3, 1)) + " GiB")
    from tqdm.auto import tqdm
    for source, target in tqdm(files, desc="copy inference assets"):
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() == target.resolve():
            raise ValueError("source and destination overlap")
        temp = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(source, temp)
        temp.replace(target)
    save_json(dest / "data" / "movie_search_assets.json", {"config": CONFIG, "paths": relative})
    print("exported GiB:", round(needed / 1024**3, 2))
    return dest
