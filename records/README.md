# Consolidated experimental records

These are uncompressed, directly readable CSV and JSON Lines (JSONL) files.
They consolidate the original individual per-run files for browser-based
repository uploads. Values, ordering, historical variants and precision
are preserved. No records are selected for inclusion based on performance.

- source_index.csv: join using source_id to obtain the original run/file path,
  source format, original byte length and SHA-256 checksum.
- historical_rounds_*.csv and historical_clients_*.csv: historical round and
  client logs. Separate schemas preserve differences in recorded columns.
- matched_rounds_*.csv and matched_clients_*.csv: original matched and
  largest-silo round and client logs, with original paths in the source index.
- run_summaries_*.jsonl: per-run structured summaries.
- run_partitions_*.jsonl: structured partition and corruption metadata.
- legacy_supporting_text.jsonl: small ancillary historical analysis outputs,
  tables and settings retained as UTF-8 text records, not compressed archives.

The tables can be inspected directly, without reconstructing the old folder
tree. For the existing analysis and audit scripts, from the repository root:

    python code/restore_records.py --check-only
    python code/restore_records.py

The first command verifies original checksums without writing. The second
reconstructs the original directory hierarchy and verifies every original
file byte-for-byte. It refuses to overwrite differing content. Only Python's
standard library is needed. Then use the original analysis commands in the
main README. Neither command starts any training.

The independent code audit covers the specified historical primary and
matched studies, not every development configuration. The scientific
limitations in CODE_AUDIT.md and EVIDENCE_PROVENANCE.md remain applicable.
