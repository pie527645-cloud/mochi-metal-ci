#!/usr/bin/env python3
"""Generate verified Hugging Face NVFP4 model manifests for Mochi iOS."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "Mochi-iOS-ManifestGen/1.0"

MODELS = [
    {
        "out": "qwen4-heretic.manifest.json",
        "family": "qwen4-heretic",
        "name": "Qwen4-35B-A3B-Heretic (NVFP4)",
        "folder": "Qwen4-35B-A3B-Heretic-NVFP4",
        "repo": "yanauto/Qwen4-35B-A3B-Heretic-NVFP4",
        "attribution": [
            "Qwen4-35B-A3B is by Alibaba Qwen (huggingface.co/Qwen/Qwen4-35B-A3B).",
            "Heretic alignment and ModelOpt NVFP4 quantization by yanauto (huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4).",
        ],
    },
    {
        "out": "qwen4-stock.manifest.json",
        "family": "qwen4-stock",
        "name": "Qwen4-35B-A3B Stock (NVFP4)",
        "folder": "Qwen4-35B-A3B-NVFP4",
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "attribution": [
            "Qwen4-35B-A3B is by Alibaba Qwen (huggingface.co/Qwen/Qwen4-35B-A3B).",
            "NVFP4 quantization by RadixArk with NVIDIA Model Optimizer (huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4).",
        ],
    },
]

INCLUDE_ROOT_FILES = {
    "config.json",
    "configuration.json",
    "generation_config.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tiktoken.model",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
}

INCLUDE_COMPAT_FILES = {
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
}


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_json(url: str) -> Any:
    return json.loads(fetch_bytes(url).decode("utf-8"))


def build_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    repo = spec["repo"]
    commits = fetch_json(f"https://huggingface.co/api/models/{repo}/commits/main")
    revision = commits[0]["id"]
    if len(revision) != 40:
        raise RuntimeError(f"Expected 40-char commit SHA for {repo}, got {revision!r}")

    root_tree = fetch_json(f"https://huggingface.co/api/models/{repo}/tree/{revision}")
    compat_tree = fetch_json(f"https://huggingface.co/api/models/{repo}/tree/{revision}/tokenizer-compat")

    selected: list[dict[str, Any]] = []
    for item in root_tree:
        if item.get("type") != "file":
            continue
        path = item["path"]
        if path in INCLUDE_ROOT_FILES or path.endswith(".safetensors"):
            selected.append(item)

    for item in compat_tree:
        if item.get("type") != "file":
            continue
        if item["path"] in INCLUDE_COMPAT_FILES:
            selected.append(item)

    selected.sort(key=lambda x: x["path"])

    manifest_files: list[dict[str, Any]] = []
    total_bytes = 0
    for item in selected:
        path = item["path"]
        lfs = item.get("lfs")
        if isinstance(lfs, dict) and lfs.get("oid") and lfs.get("size"):
            sha256 = str(lfs["oid"]).lower()
            size = int(lfs["size"])
        else:
            raw = fetch_bytes(f"https://huggingface.co/{repo}/resolve/{revision}/{path}")
            sha256 = hashlib.sha256(raw).hexdigest()
            size = len(raw)

        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise RuntimeError(f"Invalid SHA-256 for {repo}/{path}: {sha256!r}")
        if size <= 0:
            raise RuntimeError(f"Invalid size for {repo}/{path}: {size}")

        manifest_files.append({"path": path, "size": size, "sha256": sha256})
        total_bytes += size

    paths_set = {f["path"] for f in manifest_files}
    copies = []
    if "tokenizer-compat/tokenizer.json" in paths_set and "tokenizer.json" not in paths_set:
        copies.append({"path": "tokenizer.json", "from": "tokenizer-compat/tokenizer.json"})

    return {
        "schema": 1,
        "family": spec["family"],
        "name": spec["name"],
        "folder": spec["folder"],
        "repo": repo,
        "revision": revision,
        "license": {
            "id": "apache-2.0",
            "name": "Apache License 2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0",
        },
        "attribution": spec["attribution"],
        "totalBytes": total_bytes,
        "files": manifest_files,
        "copies": copies,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "Resources" / "Models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for spec in MODELS:
        manifest = build_manifest(spec)
        out_path = models_dir / spec["out"]
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        gb = manifest["totalBytes"] / (1024**3)
        print(f"Wrote {out_path.name}: {len(manifest['files'])} files, {gb:.2f} GiB, rev={manifest['revision'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
