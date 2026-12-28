"""Publish Scan 02 integrity diagnostics, not reconstructed images."""
import csv
import json
import os
from pathlib import Path


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    payload = Path(inputs["integrity"]).read_text(encoding="utf-8")
    rows = json.loads(payload)["coverage"]
    (output / "scan02_integrity.json").write_text(payload, encoding="utf-8")
    with (output / "scan02_coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
