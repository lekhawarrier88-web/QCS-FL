"""Restore the original per-run log layout from the readable release tables.

Standard-library only. Every restored record is checked against the original
byte length and SHA-256. No training, no downloads, no changed result values.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json

def safe_path(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Unsafe record path: {relative}")
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Verify reconstruction without writing files")
    parser.add_argument("--repo", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.repo.resolve()
    with (root / "records/source_index.csv").open(encoding="utf-8", newline="") as f:
        index_rows = list(csv.DictReader(f))
    index = {row["source_id"]: row for row in index_rows}
    if len(index) != len(index_rows):
        raise ValueError("Duplicate source identifiers")
    if len({row["original_path"] for row in index_rows}) != len(index_rows):
        raise ValueError("Duplicate original paths")
    by_file = defaultdict(set)
    for row in index_rows:
        by_file[row["data_file"]].add(row["source_id"])
    seen = set()
    counts = defaultdict(int)

    def verify(sid, payload, count):
        if sid in seen:
            raise ValueError(f"Duplicate reconstructed record: {sid}")
        row = index[sid]
        if len(payload) != int(row["original_bytes"]) or hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Original byte/checksum mismatch: {row['original_path']}")
        if count != int(row["record_count"]):
            raise ValueError(f"Record count mismatch: {row['original_path']}")
        if not args.check_only:
            path = safe_path(root, row["original_path"])
            if path.exists():
                if path.read_bytes() != payload:
                    raise FileExistsError(f"Refusing to overwrite changed file: {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        seen.add(sid)
        counts[row["encoding"]] += 1

    for relative, expected in sorted(by_file.items()):
        data = safe_path(root, relative)
        if data.suffix == ".csv":
            with data.open(encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader)
                if header[0] != "source_id":
                    raise ValueError(f"Unexpected header: {relative}")
                source = None
                buffer = None
                count = 0
                for row in reader:
                    sid = row[0]
                    if sid not in expected or index[sid]["encoding"] != "csv":
                        raise ValueError(f"Unexpected source in {relative}: {sid}")
                    if sid != source:
                        if source is not None:
                            verify(source, buffer.getvalue().encode("utf-8"), count)
                        source = sid
                        count = 0
                        buffer = io.StringIO(newline="")
                        eol = "\r\n" if index[sid]["csv_line_end"] == "CRLF" else "\n"
                        writer = csv.writer(buffer, lineterminator=eol)
                        writer.writerow(header[1:])
                    writer.writerow(row[1:])
                    count += 1
                if source is not None:
                    verify(source, buffer.getvalue().encode("utf-8"), count)
                # Preserve the headers of any empty per-run tables.
                for sid in sorted(expected - seen):
                    if int(index[sid]["record_count"]) != 0:
                        raise ValueError(f"Missing nonempty CSV record: {sid}")
                    empty = io.StringIO(newline="")
                    eol = "\r\n" if index[sid]["csv_line_end"] == "CRLF" else "\n"
                    csv.writer(empty, lineterminator=eol).writerow(header[1:])
                    verify(sid, empty.getvalue().encode("utf-8"), 0)
        else:
            with data.open(encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    sid = record["source_id"]
                    if sid not in expected:
                        raise ValueError(f"Unexpected source in {relative}: {sid}")
                    row = index[sid]
                    if row["encoding"] == "json":
                        indent = None if row["json_indent"] == "none" else int(row["json_indent"])
                        payload = json.dumps(record["record"], indent=indent,
                                             ensure_ascii=False).encode("utf-8")
                    elif row["encoding"] == "text":
                        payload = record["text"].encode("utf-8")
                    else:
                        raise ValueError(f"Unrecognized encoding: {row['encoding']}")
                    verify(sid, payload, 1)
    if seen != set(index):
        raise ValueError(f"Missing records: {set(index) - seen}")
    action = "Verified" if args.check_only else "Restored and verified"
    print(f"PASS: {action} {len(seen)} original files byte for byte")
    print("Per format:", dict(sorted(counts.items())))
    print("No training, inference or experimental values changed.")

if __name__ == "__main__":
    main()
