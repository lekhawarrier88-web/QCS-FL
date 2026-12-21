# GitHub release packaging — 21 December 2026

This public-release candidate is derived from the audited repository.
Two end-of-run console messages in the Colab cells were generalized to
announce the results archive. No changes were made to data loading,
training, selection, aggregation, random seeds, evaluation, analysis,
or experimental records. The original audited archive remains the
provenance source; the source hashes differ only because of these
message edits. Historical runner and analysis sources are unmodified.

## Colab source SHA-256 checksums

- `code/matched_colab_cell.py`
  - Original audited source: `690e878bfa0fda360588fa2b02cd2bac64e0dec76695bc988f30038e5a370248`
  - Release copy: `f52b21844b2cb848a57aae0c25f4a354c2ecbd828451c51af116de5703d8fa9c`
- `largest_silo/experiment_cell.py`
  - Original audited source: `39c76dba273c8d803314b9caab5325d4398f08f8b9c0138cce8bb7ccda6fc209`
  - Release copy: `4e60b5ed38b68c647aa5552ca0e0cc693b33d89d8fa80acbb15dc19a88b49dbb`

## Author-reported execution check

The author supplied a successful Colab technical smoke-check console
output on 21 December 2026 for the original audited largest-silo source.
Its SHA-256 matched, on a Tesla T4; two rounds completed, exactly four
of five clients had positive aggregation weights per round, and all
weights were finite, nonnegative and normalized. The fresh check used
the validation monitor rather than official test scores. The check
used seed 99 and 500 training samples at 80% nominal corruption of the
largest client. It is an execution check, not an experiment supporting
accuracy or screening superiority, and is excluded from paper results.
The public copy is AST-identical except for the final console message;
no additional GPU training was performed to verify the message-only edit.

Co-author approval, licensing permission, privacy and the applicable
publication disclosure requirements must be confirmed before publishing.
