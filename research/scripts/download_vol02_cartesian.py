"""Download and verify only Cartesian Scan 04 from Zenodo's Vol02 ZIP."""

import argparse
from pathlib import Path
import shutil
import sys
from urllib.request import Request, urlopen
import zlib


URL = "https://zenodo.org/records/18098352/files/data_brain_V02.zip?download=1"
NAME = "V02_Scan04_Cartesian_nPCs12_DH1000_TR5_965BW_TA20min.dat"
START, END, ARCHIVE_BYTES = 12990178553, 24637772962, 24637773859
OUTPUT_BYTES, EXPECTED_CRC = 16110804992, 0x7A71CD7F
MIB = 1024**2


def download(directory):
    output = directory / NAME
    partial = output.with_suffix(".dat.part")
    for path in (output, partial):
        if path.exists():
            raise FileExistsError(f"Already exists: {path}")
    if shutil.disk_usage(directory).free < OUTPUT_BYTES:
        raise OSError(f"Need at least {OUTPUT_BYTES / 1e9:.2f} GB free in {directory}")

    expected_range = f"bytes {START}-{END}/{ARCHIVE_BYTES}"
    compressed_bytes = END - START + 1
    request = Request(URL, headers={"Range": f"bytes={START}-{END}",
                                    "Accept-Encoding": "identity"})
    remaining = compressed_bytes
    written = crc = 0
    next_progress = 512 * MIB
    inflate = zlib.decompressobj(-zlib.MAX_WBITS)

    with urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
            raise OSError("Zenodo did not return the requested byte range; no data saved")
        print(f"Downloading {compressed_bytes / 1e9:.2f} GB to {partial}", flush=True)
        with partial.open("xb") as dest:
            while remaining:
                compressed = response.read(min(MIB, remaining))
                if not compressed:
                    raise EOFError("Download ended early")
                remaining -= len(compressed)
                decoded = inflate.decompress(compressed)
                written += len(decoded)
                if written > OUTPUT_BYTES or inflate.unused_data:
                    raise ValueError("Unexpected content in compressed member")
                dest.write(decoded)
                crc = zlib.crc32(decoded, crc)
                received = compressed_bytes - remaining
                if received >= next_progress or remaining == 0:
                    print(f"Downloaded {received / compressed_bytes:.1%}", flush=True)
                    next_progress = received + 512 * MIB
            decoded = inflate.flush()
            written += len(decoded)
            crc = zlib.crc32(decoded, crc)
            if not inflate.eof or written != OUTPUT_BYTES or crc != EXPECTED_CRC:
                raise ValueError(f"Integrity check failed: {written:,} bytes, CRC-32 {crc:08x}")
            dest.write(decoded)

    if output.exists():
        raise FileExistsError(f"Already exists: {output}")
    partial.rename(output)
    print(f"Verified: {output} ({written:,} bytes, CRC-32 {crc:08x})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                        help="existing destination directory (default: current directory)")
    args = parser.parse_args()
    try:
        download(args.output_dir.expanduser())
    except (OSError, EOFError, ValueError, zlib.error, KeyboardInterrupt) as error:
        print(f"Download not finalized: {error or 'interrupted'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
