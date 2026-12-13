"""Frozen S7 model registry and CPU inference shared by Streamlit sessions."""

import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


MODELS = ("C6", "S5.3-A", "E7")
MAX_CHARS = 5_000
CPU_THREADS = min(2, os.cpu_count() or 1)


def frozen_registry(root):
    manifest_bytes = (root / "outputs/s7/frozen_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)["configuration"]
    configs = ("artifacts/final/ensemble_config.json", "artifacts/final/refinement/ensemble_config.json")
    for name in configs:
        if sha256((root / name).read_bytes()).hexdigest() != manifest["frozen_sources"][name]:
            raise ValueError(f"The frozen S7 configuration differs from {name}.")

    source = manifest["models"]
    if (source["C6"]["ml"]["model_id"], source["S5.3-A"]["dl"]["model_id"],
            source["E7"]["dl"]["model_id"]) != ("C6", "S5.2-128-lr1e-5", "S5.3-128-lr1e-5-alpha050"):
        raise ValueError("The model IDs do not match the S7 evaluation.")
    if source["C6"]["ml"]["sha256"] != source["E7"]["ml"]["sha256"]:
        raise ValueError("C6 and E7 must use the same calibrated C6 bundle.")
    if (source["S5.3-A"]["dl"]["sha256"]["model.safetensors"]
            == source["E7"]["dl"]["sha256"]["model.safetensors"]):
        raise ValueError("DistilBERT and E7 require distinct checkpoints.")

    shared_ml = {**source["C6"]["ml"], "artifact": "artifacts/final/ml"}
    registry = {}
    for name, mode, weight in zip(MODELS, ("ml", "dl", "ensemble"), (0, 1, 0.5), strict=True):
        model = source[name]
        weights = np.asarray(model["dl_weights"], dtype=float)
        cutoffs = np.asarray(model["thresholds"], dtype=float)
        if model["mode"] != mode or weights.shape != (6,) or not np.all(weights == weight):
            raise ValueError(f"{name} has unexpected S7 blending weights.")
        if cutoffs.shape != (6,) or not np.all((0 <= cutoffs) & (cutoffs <= 1)):
            raise ValueError(f"{name} has invalid S7 decision thresholds.")
        config = {
            "deployment_model": mode,
            "deployment_weights": weights.tolist(),
            "deployment_thresholds": cutoffs.tolist(),
            "blending_method": "probability",
            "labels": manifest["label_order"],
        }
        if mode in ("ml", "ensemble"):
            config["ml"] = shared_ml
        if mode in ("dl", "ensemble"):
            dl = model["dl"]
            config["dl"] = {**dl, "artifact": (Path(model["bundle_root"]) / dl["artifact"]).as_posix()}
            if dl["max_length"] != 128:
                raise ValueError(f"{name} must use the frozen 128-token configuration.")
        registry[name] = config
    return registry, sha256(manifest_bytes).hexdigest()


def new_model_pool():
    return {"lock": Lock(), "ml": None, "dl": None, "dl_source": None}


def analyze_comment(text, config, root, pool):
    """Run one request with the shared C6 model and at most one resident checkpoint."""
    if not isinstance(text, str):
        raise TypeError("Enter a text comment.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Enter up to {MAX_CHARS:,} characters.")
    start_import = perf_counter()
    from scenarios.predict_comment import clean_comment, load_models, predict_with_models

    import_ms = (perf_counter() - start_import) * 1000
    clean = clean_comment(text)
    mode = config["deployment_model"]
    with pool["lock"], threadpool_limits(limits=CPU_THREADS):
        start_loading = perf_counter()
        loaded = False
        if mode in ("ml", "ensemble") and pool["ml"] is None:
            _, pool["ml"], _ = load_models(root, {**config, "deployment_model": "ml"})
            loaded = True
        if mode in ("dl", "ensemble"):
            source = config["dl"]["model_id"]
            if pool["dl_source"] != source:
                import torch

                torch.set_num_threads(CPU_THREADS)
                pool["dl"] = None
                pool["dl_source"] = None
                gc.collect()
                _, _, pool["dl"] = load_models(root, {**config, "deployment_model": "dl"})
                pool["dl_source"] = source
                loaded = True
        loading_ms = import_ms + (perf_counter() - start_loading) * 1000 if loaded else 0.0
        ml = pool["ml"] if mode in ("ml", "ensemble") else None
        dl = pool["dl"] if mode in ("dl", "ensemble") else None
        token_count, token_limit = None, None
        if dl is not None:
            token_limit = config["dl"]["max_length"]
            encoded = dl[0](clean, truncation=False, return_token_type_ids=False, verbose=False)
            token_count = len(encoded["input_ids"])
        started = perf_counter()
        results = predict_with_models(text, (config, ml, dl))
        inference_ms = (perf_counter() - started) * 1000
    return {
        "labels": results,
        "thresholds": dict(zip(config["labels"], config["deployment_thresholds"], strict=True)),
        "loading_ms": loading_ms,
        "inference_ms": inference_ms,
        "token_count": token_count,
        "token_limit": token_limit,
    }
