# QCS-FL browser-upload release — 21 December 2026

This version preserves the source code, numerical outputs and documented
limitations of the audited repository. Its individual run records are now
readable consolidated CSV and JSON Lines files in `records/`, indexed by
original path and SHA-256. The original file tree used by the existing scripts
can be restored without changing any record:

```bash
python code/restore_records.py --check-only
python code/restore_records.py
```

**Run the second command before any of the analysis commands below.** Both
commands are CPU-only, require only Python's standard library and do not
train a model. The original audit notes below describe the restored file
tree. See `records/README.md` for the consolidated table schema and
`GITHUB_UPLOAD_GUIDE.md` for browser upload instructions.

# QCS-FL: recovered evidence and reproducibility staging (21 December 2026)

This package accompanies QCS_FL_PAA_Recovered.tex. It contains the original
historical and matched experiments, recovered primary records, the separate
largest-silo study, and audit outputs. No new model training was performed.
It is a private staging bundle, not a published repository. Do not release
until both authors approve, check dataset/licence constraints and review
the files for private information.

## Reproduce numerical analyses (no GPU)
From the extracted repository root:
```bash
python -m pip install -r requirements-analysis.txt
python code/audit_recovered_records.py
python code/analyze_matched.py
python code/verify_largest_silo.py
python code/screening_profile.py
python code/verify_screening_math.py
python code/analyze_screening_sensitivity.py
python code/verify_logged_weight_replay.py
python code/analyze_absolute_magnitude.py
python code/audit_manuscript_tables.py /path/to/QCS_FL_PAA_Recovered.tex
```
The new recovery audit uses the 540 main and 180 replication runs, all
40 initial matched runs and the recorded development and diagnostic
variants. It checks 108 historical mean/SD pairs, the original matched
summary/round/client consistency, table means and selection rules; it
generates the independently recomputed historical paired bootstrap
intervals and Holm-adjusted Wilcoxon tests. See data/recovered_audit/.
The fixed bootstrap RNG seed is 20261221, with 10,000 dataset-stratified
resamples. Earlier console summary CSVs are retained as an audit reference.

## Evidence and code
- recovered_raw/QCS_FL_OptionB: historical per-run summaries, logs in
  CSV form, partition records, archived analysis and selection files,
  and recovered historical runner. The original private ZIP also
  contains 966 console .log files, excluded here pending privacy review;
  redundant nested matched ZIP omitted (its directory tree is present).
  Archived divergent historical variants remain present but are not
  silently substituted for the fixed main runs.
- recovered_raw/QCS_FL_FINAL_MATCHED_20261218: all 40 matched runs,
  per-round/client logs, partition records and configuration.
- largest_silo/: 18-run original largest-silo archive with source.
- code/historical_runner.py and historical_analysis.py: identical
  SHA-256 to recovered source files. Exact source-version identity for
  every earlier run cannot be established from the recovered file alone.
- code/matched_colab_cell.py and largest_silo/experiment_cell.py:
  supplied frozen matched experiment cells. Copy each into a fresh Colab
  cell with GPU only if replication is desired; use a fresh output folder.
- code/audit_recovered_records.py: new independent CSV/JSON audit.
- data/: original transcribed references and newly recomputed results.
- figures/: vector plots.

## Limits and submission
All matched runs were audited rather than re-trained. Historical partition
comparisons verify sizes, class histograms, corrupted site identities and
flip counts, not an image-by-image reconstruction. Model checkpoints and
individual test predictions remain unavailable. Historical main experiments
used PyTorch 2.11.0+cu128 and +cu130; replication used +cu130 only. Clean
FedProx validation-tuning seeds overlap clean evaluation seeds. Confirm
historical intermediate test logging did not influence design decisions.
No direct empirical ClipFL/FedVal comparison is claimed. Absolute norm
and relative share analyses are exploratory, and the largest-silo
prespecified accuracy superiority criterion was not met. No general
superiority/equivalence claim is justified.

Use the original MedMNIST official train/validation/test splits and public
dataset instructions at https://medmnist.com/. Do not redistribute images.
See GITHUB_UPLOAD_GUIDE.md for public repository preparation.

## Release verification (additional CPU-only checks)
See CODE_AUDIT.md and README_Addendum.md. Run
  python code/verify_release.py .
  python code/reproduce_historical.py
Before using the historical runner note that its default QCS method is the
OLDER MC variant, not the frozen final design. The launcher validates every
recorded primary configuration and defaults to no execution. The original
historical and matched training code is kept for provenance; no underlying
results were changed. Review the test-logging and diagnostic caveats.

## Release packaging and technical smoke check
See RELEASE_NOTES.md for the two console-message edits, the original and
release source checksums, and the subsequent author-reported Colab check.
The original audit caveats still apply.

## Small-batch browser release
Large data tables were split into smaller readable shards at original source-record
boundaries for web uploads. The source index points to the corresponding shards.
All original record values and checksums are retained.
