"""Audit recoverable Cartesian readouts without reconstructing missing data."""
import json
import mmap
import os
from pathlib import Path
import struct
import zlib

MEASUREMENT_INDEX = 2
LINES, PARTITIONS, COLUMNS, COILS, VOLUMES = 168, 120, 384, 16, 12
READOUTS = LINES * PARTITIONS
SCAN_HEADER_BYTES, CHANNEL_HEADER_BYTES = 192, 32
CHANNEL_BYTES = CHANNEL_HEADER_BYTES + 8 * COLUMNS
READOUT_BYTES = SCAN_HEADER_BYTES + COILS * CHANNEL_BYTES
ARCHIVE = dict(zenodo_record=18098352, zip_name="data_brain_V01.zip",
               member="data_brain_V01/V01_Scan04_Cartesian_nPCs12_DH1000_TR5_965BW_TA20min.dat",
               member_bytes=12113009664, member_crc32="a702df43")


def audit(data):
    def unsigned_short(offset):
        return struct.unpack_from("<H", data, offset)[0]

    def unsigned_int(offset):
        return struct.unpack_from("<I", data, offset)[0]

    initial, count = struct.unpack_from("<II", data, 0)
    if initial != 0 or not MEASUREMENT_INDEX < count <= 64:
        raise ValueError("Expected the Vol01 multi-RAID acquisition")
    offset, length = struct.unpack_from("<QQ", data, 8 + 152 * MEASUREMENT_INDEX + 8)
    protocol_bytes = unsigned_int(offset)
    start = offset + protocol_bytes
    end = min(offset + length, len(data))
    if not 4 <= protocol_bytes < length or start + READOUT_BYTES > end:
        raise ValueError("Invalid measurement bounds")
    signature = struct.pack("<HH", COLUMNS, COILS)
    if data[start + 48:start + 52] != signature or unsigned_int(start + 8) != 1:
        raise ValueError("Unexpected first readout dimensions or counter")
    measurement_uid = unsigned_int(start + 4)
    centres = tuple(unsigned_short(start + field) for field in (84, 96, 98))
    if centres != (COLUMNS // 2, LINES // 2, PARTITIONS // 2):
        raise ValueError("The encoding centres do not agree with the expected grid")
    channels = tuple(SCAN_HEADER_BYTES + index * CHANNEL_BYTES for index in range(COILS))
    coil_ids = tuple(unsigned_short(start + position + 24) for position in channels)
    if len(set(coil_ids)) != COILS:
        raise ValueError("First readout does not identify distinct coils")
    quaternion = data[start + 112:start + 128]

    found = [set() for _ in range(VOLUMES)]
    foreign = [set() for _ in range(VOLUMES)]
    rejected_channel = [set() for _ in range(VOLUMES)]
    duplicates = [set() for _ in range(VOLUMES)]
    first_unverified = None
    match = data.find(signature, start + 48, end)
    while match != -1:
        position = match - 48
        match = data.find(signature, match + 1, end)
        if position + READOUT_BYTES > end or (unsigned_int(position) & 0x1ffffff) != READOUT_BYTES:
            continue
        ordinal = unsigned_int(position + 8) - 1
        if not 0 <= ordinal < VOLUMES * READOUTS:
            continue
        volume, index = divmod(ordinal, READOUTS)
        partition, line = divmod(index, LINES)
        if (unsigned_short(position + 52), unsigned_short(position + 58)) != (line, partition):
            continue
        flags = struct.unpack_from("<Q", data, position + 40)[0]
        if (flags & ((1 << 0) | (1 << 5) | (1 << 17) | (1 << 24))
                or bool(flags & (1 << 28)) != (index == 0)
                or bool(flags & (1 << 29)) != (index == READOUTS - 1)
                or tuple(unsigned_short(position + field) for field in (84, 96, 98)) != centres
                or data[position + 112:position + 128] != quaternion):
            continue
        if unsigned_int(position + 4) != measurement_uid:
            foreign[volume].add(index)
            continue
        if any(unsigned_int(position + channel + 4) != measurement_uid
               or unsigned_int(position + channel + 8) != ordinal + 1
               or unsigned_short(position + channel + 24) != coil_id
               for channel, coil_id in zip(channels, coil_ids, strict=True)):
            rejected_channel[volume].add(index)
            if first_unverified is None:
                first_unverified = dict(offset_bytes=position, volume_number=volume + 1,
                                        line_zero_based=line, partition_zero_based=partition)
            continue
        if index in found[volume]:
            duplicates[volume].add(index)
        found[volume].add(index)

    checksum = 0
    for offset in range(0, len(data), 8 * 1024 * 1024):
        checksum = zlib.crc32(data[offset:offset + 8 * 1024 * 1024], checksum)
    crc32 = f"{checksum:08x}"
    return dict(
        published_reference=ARCHIVE, linked_file_bytes=len(data), linked_file_crc32=crc32,
        archive_member_match=len(data) == ARCHIVE["member_bytes"] and crc32 == ARCHIVE["member_crc32"],
        expected_readouts_per_volume=READOUTS, first_rejected_channel_header=first_unverified,
        volumes=[dict(volume_number=index + 1, header_verified_readouts=len(found[index]),
                      unverified_readouts=READOUTS - len(found[index]),
                      readouts_with_rejected_channel_headers=len(rejected_channel[index]),
                      candidate_readouts_with_different_measurement_uid=len(foreign[index]),
                      duplicate_verified_readout_indices=len(duplicates[index]),
                      complete_unambiguous_grid=len(found[index]) == READOUTS and not duplicates[index])
                 for index in range(VOLUMES)],
        limitation="Header coverage only; no recovery of unidentified payload, image reconstruction, or RF phase-order inference.",
    )


def main():
    source = Path(json.loads(os.environ["STILLTEX_INPUTS"])["observations"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        report = audit(data)
    (output / "twix_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
