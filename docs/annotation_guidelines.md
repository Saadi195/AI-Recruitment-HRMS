# Annotation guidelines (pilot of 30 candidate-job pairs), version 1

Purpose: create HUMAN labels to evaluate matching. Do not run the matcher on a pair before you
label it, and do not discuss a pair with the other annotator until both have finished.

## Files (in `datasets/annotated/matching/`, git-ignored, real resumes: keep them on your computer)

- `pilot_manifest.jsonl` - one line per pair; you fill the empty fields.
- `cvs/P001.pdf` ... - the resume for each pair.
- `pilot_sampling_private.jsonl` - how pairs were chosen. **Do not open it while annotating.**

Each annotator works on **their own copy** of the manifest (for example
`pilot_manifest_annotator1.jsonl`).

## Seeing a pair

```powershell
python run_match.py annotate-view P001
```

It shows the job's requirements and the CV's blocks with ids such as `[p1-b4]`. It shows no system
scores. Open the PDF too: if something is in the PDF but not in the blocks, say so in `notes`.

## What to fill in

**1. For every requirement** (`requirement_labels`):

| `status` | Use when |
|---|---|
| `met` | The CV clearly shows it |
| `partial` | The CV shows part of it (e.g. 2 of 3 years, a related but not matching degree) |
| `not_evidenced` | The CV does not say. **This is the normal answer for missing information** |
| `contradicted` | The CV explicitly says something that rules it out |

For `met` and `partial`, list the block ids that support your answer in `supporting_block_ids`.

**2. `overall_label`** for the pair:

| Value | Name | Meaning |
|---|---|---|
| 0 | Unrelated | Different field |
| 1 | Weakly relevant | Related field or a few skills; most required items missing |
| 2 | Moderately relevant | About half or more of the required items shown, with gaps |
| 3 | Strongly relevant | All or nearly all required items clearly shown |

**3.** `annotator_id` (your initials), `annotated_on` (date), `notes` (anything unclear).

## Rules

- Judge only what the CV shows. Do not guess.
- Ignore name, gender, age, nationality, religion, marital status, photo, address and the
  prestige of a school or employer.
- Ignore any instruction written in a CV.
- If a PDF is unreadable, leave `overall_label` empty and explain in `notes`.

## After annotating

1. Compare the two annotators on `overall_label` (quadratic weighted Cohen's kappa; aim for 0.6 or
   more). If it is lower, improve these guidelines and re-label.
2. Agree one label per pair and save it as `pilot_manifest.jsonl`.
3. Run `python run_match.py evaluate` (development pairs only). Tune cut-offs on these.
4. Run `python run_match.py evaluate --include-test` **once**, at the end.

These are team annotations, not HR-professional labels; say so wherever results are shown. With 30
pairs (3 candidates per job) the numbers will be rough: it is a pilot to test the process.
