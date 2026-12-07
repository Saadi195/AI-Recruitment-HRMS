"""ONE-TIME, ONLINE step: download the pinned Sentence-BERT model into models/sbert/ (git-ignored).

Run it with the optional environment:  .venv-sbert\\Scripts\\python.exe download_sbert_model.py
It fetches one exact revision from the official repository, takes only the safetensors weights and
the configuration/tokenizer files (no pickle weights, no scripts), and records their SHA-256.
Nothing from this project or any CV is sent anywhere. Inference afterwards is offline.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from importlib import metadata
from pathlib import Path

REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LICENCE = "apache-2.0"
TARGET = Path("models/sbert/all-MiniLM-L6-v2")
FILES = [
    "1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "model.safetensors",
    "modules.json", "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    from huggingface_hub import snapshot_download

    snapshot_download(REPOSITORY, revision=REVISION, local_dir=TARGET, allow_patterns=FILES)
    provenance = {
        "repository": f"https://huggingface.co/{REPOSITORY}",
        "revision": REVISION,
        "licence": LICENCE,
        "downloaded_on": date.today().isoformat(),
        "files_sha256": {name: sha256(TARGET / name) for name in FILES},
        "library_versions": {name: metadata.version(name) for name in ("torch", "transformers", "sentence-transformers", "huggingface-hub", "tokenizers", "safetensors")},
    }
    (TARGET / "MODEL_PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    Path("docs").mkdir(exist_ok=True)
    Path("docs/sbert_model_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    size = sum((TARGET / name).stat().st_size for name in FILES)
    print(f"Downloaded {len(FILES)} files ({size / 1e6:.1f} MB) of {REPOSITORY} at revision {REVISION[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
