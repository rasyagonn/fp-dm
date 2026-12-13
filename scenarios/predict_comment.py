"""CPU inference for the saved Jigsaw model bundle."""

from functools import lru_cache
from hashlib import file_digest
from html import unescape
import json
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.preprocessing import normalize


def blend_probabilities(ml, dl, weight, method="probability"):
    if method == "probability":
        return (1 - weight) * ml + weight * dl
    if method == "logit":
        eps = 1e-6
        ml_logit = logit(np.clip(np.asarray(ml, dtype=float), eps, 1 - eps))
        dl_logit = logit(np.clip(np.asarray(dl, dtype=float), eps, 1 - eps))
        return expit((1 - weight) * ml_logit + weight * dl_logit)
    raise ValueError(f"Unknown blending method {method!r}.")


def clean_comment(text):
    if not isinstance(text, str):
        raise TypeError("Comment must be a string.")
    cleaned = re.sub(r"\s+", " ", unescape(text)).strip()
    if not cleaned:
        raise ValueError("Comment is empty after preprocessing.")
    return cleaned


def combine_ml_features(blocks, weights):
    for block, weight in zip(blocks, weights, strict=True):
        if weight != 1.0:
            block.data *= weight
    return blocks[0] if len(blocks) == 1 else normalize(hstack(blocks, format="csr"), copy=False)


def ml_probabilities(bundle, texts):
    blocks = [bundle["vectorizers"][kind].transform(texts) for kind in bundle["block_weights"]]
    margins = bundle["model"].decision_function(
        combine_ml_features(blocks, bundle["block_weights"].values())
    )
    return np.column_stack([
        calibrator.predict_proba(margins[:, i, None])[:, 1]
        for i, calibrator in enumerate(bundle["calibrators"])
    ])


def load_ml(directory):
    return joblib.load(Path(directory) / "model.joblib")


def load_dl(directory):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True
    ).to("cpu").eval()
    return tokenizer, model


def dl_probabilities(bundle, texts, max_length):
    import torch

    tokenizer, model = bundle
    encoded = tokenizer(
        texts, truncation=True, max_length=max_length, padding=True,
        return_attention_mask=True, return_token_type_ids=False, return_tensors="pt",
    )
    with torch.inference_mode():
        return torch.sigmoid(model(**encoded).logits).cpu().numpy()


@lru_cache(maxsize=1)
def load_inference(directory=None):
    """Call once at application startup to load the configured models."""
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parents[1] / "artifacts/final"
    config = json.loads((directory / "ensemble_config.json").read_text(encoding="utf-8"))
    return load_models(directory, config)


def load_models(directory, config):
    directory = Path(directory)
    mode = config["deployment_model"]
    if mode not in ("ml", "dl", "ensemble"):
        raise ValueError(f"Unknown deployment mode {mode!r}.")
    if config.get("blending_method", "probability") not in ("probability", "logit"):
        raise ValueError("Unsupported blending method.")
    labels = config["labels"]
    if len(labels) != 6 or len(set(labels)) != 6:
        raise ValueError("Deployment needs six unique labels.")
    for field in ("deployment_weights", "deployment_thresholds"):
        values = np.asarray(config[field], dtype=float)
        if values.shape != (len(labels),) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError(f"{field} needs one finite value in [0, 1] per label.")
    ml, dl = None, None
    if mode in ("ml", "ensemble"):
        ml_dir = verify_artifacts(directory, config["ml"])
        ml = load_ml(ml_dir)
        if (ml["labels"] != labels or ml["configuration"] != config["ml"]["model_id"]
                or list(ml["vectorizers"]) != config["ml"]["feature_order"]
                or list(ml["block_weights"]) != config["ml"]["feature_order"]
                or ml["block_weights"] != config["ml"]["block_weights"]
                or len(ml["calibrators"]) != len(labels)
                or ml["calibration"] != config["ml"]["calibration"]):
            raise ValueError("C6 bundle does not match the deployment configuration.")
    if mode in ("dl", "ensemble"):
        if config["dl"]["max_length"] != 128:
            raise ValueError("Final DistilBERT uses a maximum of 128 tokens.")
        dl_dir = verify_artifacts(directory, config["dl"])
        dl = load_dl(dl_dir)
        if [dl[1].config.id2label[i] for i in range(len(labels))] != labels:
            raise ValueError("DistilBERT label order does not match the deployment configuration.")
    return config, ml, dl


def verify_artifacts(directory, metadata):
    artifact_dir = directory / metadata["artifact"]
    for name, expected in metadata["sha256"].items():
        with (artifact_dir / name).open("rb") as artifact:
            if file_digest(artifact, "sha256").hexdigest() != expected:
                raise ValueError(f"Artifact hash differs for {artifact_dir / name}.")
    return artifact_dir


def predict_with_models(text, runtime):
    config, ml, dl = runtime
    texts = [clean_comment(text)]
    mode = config["deployment_model"]
    if mode == "ml":
        probabilities = ml_probabilities(ml, texts)[0]
    elif mode == "dl":
        probabilities = dl_probabilities(dl, texts, config["dl"]["max_length"])[0]
    else:
        weight = np.asarray(config["deployment_weights"], dtype=float)
        probabilities = blend_probabilities(
            ml_probabilities(ml, texts), dl_probabilities(dl, texts, config["dl"]["max_length"]),
            weight, config.get("blending_method", "probability"),
        )[0]
    thresholds = np.asarray(config["deployment_thresholds"], dtype=float)
    return {
        label: {"probability": float(score), "prediction": int(score >= threshold)}
        for label, score, threshold in zip(config["labels"], probabilities, thresholds, strict=True)
    }


def predict_comment(text):
    """Return probability and binary decision for each toxicity label."""
    return predict_with_models(text, load_inference())
