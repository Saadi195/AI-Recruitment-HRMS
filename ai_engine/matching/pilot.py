"""Prepare a small pilot of candidate-job pairs for HUMAN annotation.

* All label fields are left empty. Nothing is pre-filled or guessed.
* Development jobs draw candidates from the validation split, test jobs from the test split, so a
  resume group never appears on both sides, and IDF (fitted on the training split) never saw them.
* The annotator file does not reveal the dataset category or why a pair was picked.
* The dataset category is used only to CHOOSE pairs (a proxy), never as a label.
Everything written here refers to real resumes: keep it in the git-ignored folder.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import pandas as pd

from ai_engine.matching.evaluation import MANIFEST_ENCODING, PairLabel, RequirementLabel
from ai_engine.matching.jobs import job_as_text
from ai_engine.matching.lexical import TfidfScorer
from ai_engine.matching.schemas import JobRequirements

MANIFEST = "pilot_manifest.jsonl"
SAMPLING = "pilot_sampling_private.jsonl"


def select_pairs(jobs: list[JobRequirements], splits: dict[str, pd.DataFrame], scorer: TfidfScorer, *, seed: int = 13) -> list[dict]:
    """Three candidates per job: one of the job's category, one look-alike from another category
    (most similar words), and one at random."""
    generator = random.Random(seed)
    used: set[str] = set()
    pairs: list[dict] = []
    for number, job in enumerate(sorted(jobs, key=lambda item: item.job_id)):
        side = "dev" if number % 2 == 0 else "test"
        frame = splits["validation" if side == "dev" else "test"]
        free = frame[~frame["group_id"].isin(used)].reset_index(drop=True)
        similarity = scorer.similarity([job_as_text(job)], free["text"].astype(str).tolist())[0]
        same = [i for i in free.index if free.at[i, "label"] == job.job_family]
        other = [i for i in free.index if free.at[i, "label"] != job.job_family]
        chosen: list[tuple[int, str]] = []
        if same:
            chosen.append((generator.choice(same), "same_category_proxy"))
        if other:
            hardest = max(other, key=lambda i: (similarity[i], -i))
            chosen.append((hardest, "lexical_look_alike"))
        rest = [i for i in other if i not in {c for c, _ in chosen}]
        while len(chosen) < 3 and rest:
            pick = generator.choice(rest)
            rest.remove(pick)
            chosen.append((pick, "random"))
        for index, reason in chosen:
            used.add(free.at[index, "group_id"])
            pairs.append({
                "job_id": job.job_id, "split": side, "source_id": str(free.at[index, "source_id"]),
                "group_id": str(free.at[index, "group_id"]), "proxy_category": str(free.at[index, "label"]),
                "selection_reason": reason,
            })
    generator.shuffle(pairs)  # the order must not hint at the reason
    for position, pair in enumerate(pairs, 1):
        pair["pair_id"] = f"P{position:03d}"
    return pairs


def write_pilot(jobs: list[JobRequirements], pairs: list[dict], output: str | Path, archive: str | Path | None = None) -> dict:
    """Write the empty annotation manifest, the private sampling record and (optionally) the PDFs."""
    output = Path(output)
    manifest = output / MANIFEST
    if manifest.is_file():
        for line in manifest.read_text(encoding=MANIFEST_ENCODING).splitlines():
            if line.strip() and json.loads(line).get("overall_label") is not None:
                raise FileExistsError("the manifest already contains human labels; refusing to overwrite it")
    output.mkdir(parents=True, exist_ok=True)
    by_id = {job.job_id: job for job in jobs}
    members: dict[str, str] = {}
    extracted = 0
    bundle = zipfile.ZipFile(archive) if archive else None
    if bundle:
        members = {Path(name).stem: name for name in bundle.namelist() if name.lower().endswith(".pdf")}
        (output / "cvs").mkdir(exist_ok=True)
    rows = []
    for pair in sorted(pairs, key=lambda item: item["pair_id"]):
        candidate_file = ""
        if bundle and pair["source_id"] in members:
            # Renamed to the pair id: the original folder name would reveal the category.
            candidate_file = f"cvs/{pair['pair_id']}.pdf"
            (output / candidate_file).write_bytes(bundle.read(members[pair["source_id"]]))
            extracted += 1
        label = PairLabel(
            pair_id=pair["pair_id"], job_id=pair["job_id"], candidate_file=candidate_file,
            requirement_labels=[RequirementLabel(requirement_id=r.requirement_id) for r in by_id[pair["job_id"]].requirements],
        )
        rows.append(label.model_dump_json())
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (output / SAMPLING).write_text("\n".join(json.dumps(pair) for pair in pairs) + "\n", encoding="utf-8")
    return {"pairs": len(rows), "pdfs_extracted": extracted, "dev": sum(p["split"] == "dev" for p in pairs), "test": sum(p["split"] == "test" for p in pairs)}
