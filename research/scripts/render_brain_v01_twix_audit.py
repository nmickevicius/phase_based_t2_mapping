"""Publish the Twix coverage audit as JSON and a compact Results table."""
import csv
import json
import os
from pathlib import Path
import shutil


def main():
    source = Path(json.loads(os.environ["STILLTEX_INPUTS"])["coverage"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    volumes = json.loads(source.read_text(encoding="utf-8"))["volumes"]
    shutil.copyfile(source, output / "twix_coverage.json")
    with (output / "twix_volume_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(volumes[0]))
        writer.writeheader()
        writer.writerows(volumes)


if __name__ == "__main__":
    main()
