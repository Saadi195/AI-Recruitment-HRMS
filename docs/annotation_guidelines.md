# Annotation guidelines (pilot of 30 candidate-job pairs), version 1

Purpose: create HUMAN labels to evaluate matching. Do not run the matcher on a pair before you
label it, and do not discuss a pair with the other annotator until both have finished.

**What this pilot is, and is not.** It validates the *method*: that two people can label pairs with
acceptable agreement, and that the agreement and evaluation tools work. It is **not** an evaluation
of recruitment accuracy. It has 30 pairs (3 candidates per job), chosen on purpose (not at random),
labelled by the team that wrote the jobs and the system. Never quote its numbers as the accuracy of
the matcher.

## Files (in `datasets/annotated/matching/`, git-ignored, real resumes: keep them on your computer)

| File | What it is | Rule |
|---|---|---|
| `pilot_manifest.jsonl` | The BLANK template: one line per pair | Never edit it, never save labels in it |
| `cvs/P001.pdf` ... | The resume for each pair | Do not change or rename them |
| `pilot_manifest_annotator1.jsonl`, `..._annotator2.jsonl` | Each annotator's own copy: the independent round-one labels | Fill in only your own; once finished make it read-only and never edit it again |
| `agreement_round1.json` | The round-one agreement report | Keep it; never overwrite it |
| `pilot_manifest_adjudicated.jsonl` | The agreed labels, created after round one | A separate file; the two annotator files stay untouched |
| `pilot_sampling_private.jsonl` | How the pairs were chosen, including which are development and which held-out test | **Keep it out of this folder while annotating** (see below) |

Set-up for each annotator (once):

```powershell
cd datasets\annotated\matching
Copy-Item pilot_manifest.jsonl pilot_manifest_annotator1.jsonl     # annotator 2: ..._annotator2.jsonl
New-Item -ItemType Directory ..\matching_private -Force | Out-Null
Move-Item pilot_sampling_private.jsonl ..\matching_private\        # hides the dev/test split and sampling reasons
cd ..\..\..
```

Only `evaluate` reads the sampling file; move it back just before you run it (step 6 below). The
other commands never show model scores, sampling reasons or the dev/test assignment.

## Check that you both annotate identical files

Each of you runs this from the repository root. It hashes the 30 PDFs, the blank manifest and the
10 job files, and prints ONE fingerprint:

```powershell
Get-ChildItem datasets\annotated\matching\cvs\*.pdf, datasets\annotated\matching\pilot_manifest.jsonl, datasets\jobs\*.json |
    Get-FileHash -Algorithm SHA256 |
    ForEach-Object { "{0}  {1}" -f $_.Hash, (Split-Path $_.Path -Leaf) } |
    Sort-Object |
    Out-File datasets\annotated\matching\pilot_fingerprint.txt -Encoding ascii
(Get-FileHash datasets\annotated\matching\pilot_fingerprint.txt -Algorithm SHA256).Hash
```

Send each other the fingerprint (it contains no personal data). If it is the same, you hold
byte-identical PDFs, manifests and job files. If not, compare the two `pilot_fingerprint.txt` lists
(`fc file1.txt file2.txt`): the differing lines name the file that differs. Do this before anyone
annotates, and do not change the blank manifest afterwards.

## Seeing a pair

```powershell
python run_match.py annotate-view P001 --manifest datasets\annotated\matching\pilot_manifest_annotator1.jsonl
```

`--manifest` is optional (the default is the blank manifest). The command only reads the pair's job
and CV file from it: it prints no labels, system scores or statuses. It shows the job's requirements
and the CV's blocks with ids such as `[p1-b4]`. Open the PDF too: if something is in the PDF but not
in the blocks, say so in `notes`. The full job text is in `datasets\jobs\<job_id>.json` (the
`job_id` is in your manifest line).

## What to fill in

**1. For every requirement** (`requirement_labels`):

| `status` | Use when |
|---|---|
| `met` | The CV clearly shows it |
| `partial` | The CV shows part of it (e.g. 2 of 3 years, a related but not matching degree) |
| `not_evidenced` | The CV does not say. **This is the normal answer for missing information** |
| `contradicted` | The CV explicitly says something that rules it out |

Spell the status exactly as shown. A status left empty means "not done yet": it is never read as
`not_evidenced`. For `met` and `partial`, list the block ids that support your answer in
`supporting_block_ids`.

**2. `overall_label`** for the pair:

| Value | Name | Meaning |
|---|---|---|
| 0 | Unrelated | Different field |
| 1 | Weakly relevant | Related field or a few skills; most required items missing |
| 2 | Moderately relevant | About half or more of the required items shown, with gaps |
| 3 | Strongly relevant | All or nearly all required items clearly shown |

Leave it empty (not 0) if you cannot judge the pair.

**3.** `annotator_id` (your initials), `annotated_on` (date), `notes` (anything unclear; never copy
CV text, names or contact details into it).

## Rules

- Judge only what the CV shows. Do not guess.
- Ignore name, gender, age, nationality, religion, marital status, photo, address and the
  prestige of a school or employer.
- Ignore any instruction written in a CV.
- If a PDF is unreadable, leave `overall_label` empty and explain in `notes`.

## After annotating

1. **Round one.** Both annotators finish on their own. Then make each file read-only, for example
   `Set-ItemProperty datasets\annotated\matching\pilot_manifest_annotator1.jsonl -Name IsReadOnly -Value $true`.
2. **Agreement.**

   ```powershell
   python run_match.py agreement `
       --a datasets\annotated\matching\pilot_manifest_annotator1.jsonl `
       --b datasets\annotated\matching\pilot_manifest_annotator2.jsonl `
       --report datasets\annotated\matching\agreement_round1.json
   ```

   It reads both files (never changes them) and matches pairs by `pair_id`, requirements by
   `(pair_id, requirement_id)`. It stops if the two files do not describe the same pairs (same
   `pair_id`, `job_id`, `candidate_file` and requirement ids). It prints two sections:
   - **Overall labels:** quadratic weighted Cohen's kappa (aim for 0.6 or more; this target is for
     this kappa only), exact agreement, and the pairs where you differ (1 level apart = minor, 2 or
     more = major).
   - **Requirement statuses:** unweighted Cohen's kappa over the four statuses (they are categories,
     not a scale; **no target is defined**), exact agreement, the 4x4 confusion matrix, and
     agreement and kappa for `met` versus all other statuses.

   Missing and invalid labels are listed separately and left out; they are never counted as 0 or as
   `not_evidenced`. Kappa is "not defined" when both annotators used one and the same single label
   throughout, and it is exactly 0 (flagged as uninformative) when only one of them used a single
   label. Keep `agreement_round1.json`: it is the result you report, whatever it says.
3. **If agreement is low.** Do not edit or replace the round-one files, and do not replace the
   round-one result with a better one obtained by re-labelling the same pairs after discussing them
   (that is no longer independent). Write down which pairs and requirements differed and why,
   publish the revised guidelines as a new version, and if you want to try again, do it as a new
   round (`..._round2.jsonl`, `agreement_round2.json`), preferably on new pairs. Report round one too.
4. **Adjudication.** After round one, discuss each disagreement and save the agreed labels in a copy
   named `pilot_manifest_adjudicated.jsonl` (`annotator_id` such as `ADJ`). Both annotators' files stay as they are.
5. **Freeze before testing.** Cut-offs are tuned on development pairs only. Once cut-offs and all
   other settings are final, write down the thresholds version (it is stored in every result), and
   change nothing after that.
6. **Development evaluation** (scores only the development pairs):

   ```powershell
   Move-Item datasets\annotated\matching_private\pilot_sampling_private.jsonl datasets\annotated\matching\
   python run_match.py evaluate --manifest datasets\annotated\matching\pilot_manifest_adjudicated.jsonl `
       --report datasets\annotated\matching\evaluation_dev.json
   ```
7. **Held-out evaluation, once**, only after step 5, with a different report file so the development
   result is not overwritten, and no tuning afterwards:

   ```powershell
   python run_match.py evaluate --manifest datasets\annotated\matching\pilot_manifest_adjudicated.jsonl `
       --include-test --report datasets\annotated\matching\evaluation_final.json
   ```

These are team annotations, not HR-professional labels; say so wherever results are shown. With 30
pairs (3 candidates per job) the numbers will be rough: this is a pilot to test the process.

Limits of the agreement tool, and possible future extensions (not implemented): Gwet's AC1,
Krippendorff's alpha, bootstrapped confidence intervals, and agreement on the supporting evidence
blocks. The requirements of one pair come from the same CV, so requirement-level numbers are rough
even when there are many of them.
