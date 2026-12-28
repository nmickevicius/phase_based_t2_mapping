"""Verify and reconstruct the twelve Cartesian acquisition blocks of Vol02."""
import json
import os
from pathlib import Path
import sys
import zlib

sys.dont_write_bytecode = True

import h5py

from calculate_brain_v01_coils import calculate

EXPECTED_BYTES = 16110804992
EXPECTED_CRC32 = 0x7a71cd7f


def reconstruct_verified(raw, output, *, axial_index=None):
    if raw.stat().st_size != EXPECTED_BYTES:
        raise ValueError("Vol02 Scan 04 does not match the published uncompressed length")
    checksum = 0
    with raw.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            checksum = zlib.crc32(block, checksum)
    if checksum != EXPECTED_CRC32:
        raise ValueError(f"Vol02 Scan 04 CRC mismatch: {checksum:08x} != {EXPECTED_CRC32:08x}")
    print(f"Verified Vol02 Scan 04 against published CRC-32 {checksum:08x}", flush=True)
    calculate(raw, output, measurement=1, require_all=True, axial_index=axial_index)
    qc_path = output / "twix_qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    qc.update(volunteer="Vol02", scan="Scan04", zenodo_record=18098352,
              source_bytes=EXPECTED_BYTES, source_crc32=f"{checksum:08x}")
    with h5py.File(output / "coil_images.h5", "r+") as images:
        images.attrs.modify("reconstruction_qc", json.dumps(qc, sort_keys=True))
    qc_path.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")


def main():
    raw = Path(json.loads(os.environ["STILLTEX_INPUTS"])["observations"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    reconstruct_verified(raw, output)


if __name__ == "__main__":
    main()
