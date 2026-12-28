"""Extract the published Cartesian member and require all Vol01 volumes."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True

import h5py

from audit_brain_v01_twix import ARCHIVE, COILS, COLUMNS, LINES, PARTITIONS
from calculate_brain_v01_coils import VOLUMES, calculate


def extract_cartesian(archive, destination):
    with zipfile.ZipFile(archive) as source:
        members = [item for item in source.infolist() if item.filename == ARCHIVE["member"]]
        if len(members) != 1:
            raise ValueError("Expected one copy of the published Vol01 Cartesian ZIP member")
        member, = members
        if (member.file_size != ARCHIVE["member_bytes"]
                or f"{member.CRC:08x}" != ARCHIVE["member_crc32"]):
            raise ValueError("Vol01 ZIP member size or CRC does not match the published manifest")
        with source.open(member) as stream, destination.open("xb") as target:
            shutil.copyfileobj(stream, target, length=8 * 1024**2)
    if destination.stat().st_size != ARCHIVE["member_bytes"]:
        raise ValueError("Extracted Cartesian scan has an unexpected byte count")


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    image_bytes = VOLUMES * PARTITIONS * LINES * (COLUMNS // 2) * COILS * 8
    required = ARCHIVE["member_bytes"] + image_bytes + 128 * 1024**2
    free = shutil.disk_usage(output).free
    if free < required:
        raise OSError(f"Need at least {required / 1e9:.2f} GB free for extraction and coil images; "
                      f"found {free / 1e9:.2f} GB")

    with tempfile.TemporaryDirectory(dir=output, prefix=".vol01-") as scratch:
        raw = Path(scratch) / Path(ARCHIVE["member"]).name
        extract_cartesian(Path(inputs["observations"]), raw)
        print("Extracted published Cartesian member and verified ZIP CRC-32", flush=True)
        calculate(raw, output)

    qc_path = output / "twix_qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc["complete_volumes"] != VOLUMES or qc["partial_readouts_excluded"]:
        raise ValueError(f"Archive reconstruction requires {VOLUMES} complete volumes; "
                         f"found {qc['complete_volumes']} ({qc['stop_reason']})")
    qc["archive_extraction"] = dict(ARCHIVE, member_crc32_verified=True)
    with h5py.File(output / "coil_images.h5", "r+") as images:
        images.attrs.modify("reconstruction_qc", json.dumps(qc, sort_keys=True))
    qc_path.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
