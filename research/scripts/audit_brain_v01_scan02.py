"""Audit nominal readout slots in the archived Vol01 pole-to-pole scan."""
import json
import os
from pathlib import Path
import struct
import zipfile

MEMBER = "data_brain_V01/V01_Scan02_PoleToPole_nPCs12_200x89_TR5_965BW_TA17min.dat"
SIZE, CRC = 5418437120, 0x85527875
CYCLES, SHOTS, SPOKES = 12, 89, 200
SAMPLES, COILS = 192, 16
SCAN_BYTES, CHANNEL_BYTES = 192, 32 + 8 * SAMPLES
RECORD_BYTES = SCAN_BYTES + COILS * CHANNEL_BYTES


def record_issue(chunk, offset, index, uid, coil_ids):
    dma, current_uid, counter = struct.unpack_from("<III", chunk, offset)
    flags, samples, coils, line = struct.unpack_from("<QHHH", chunk, offset + 40)
    segment, = struct.unpack_from("<H", chunk, offset + 68)
    centre, = struct.unpack_from("<H", chunk, offset + 84)
    local = index % (SHOTS * SPOKES)
    if (dma & 0x1ffffff, current_uid, counter, samples, coils, line, segment, centre) != (
            RECORD_BYTES, uid, index + 1, SAMPLES, COILS, local, local // SPOKES, SAMPLES // 2):
        return "scan_header_mismatch"
    if (bool(flags & (1 << 28)) != (local == 0)
            or bool(flags & (1 << 29)) != (local == SHOTS * SPOKES - 1)):
        return "cycle_boundary_mismatch"
    for channel, coil_id in enumerate(coil_ids):
        base = offset + SCAN_BYTES + channel * CHANNEL_BYTES
        _, channel_uid, channel_counter = struct.unpack_from("<III", chunk, base)
        channel_id, = struct.unpack_from("<H", chunk, base + 24)
        if (channel_uid, channel_counter, channel_id) != (uid, counter, coil_id):
            return "channel_header_mismatch"
    return None


def audit(archive):
    per_cycle = SHOTS * SPOKES
    coverage = [dict(acquisition_block=index + 1, expected_slots=per_cycle,
                     inspected_slots=0, matching_headers=0) for index in range(CYCLES)]
    result = dict(member=MEMBER, expected_member_bytes=SIZE, expected_crc32=f"{CRC:08x}",
                  member_crc_verified=False, archive_read_error=None, first_mismatch=None,
                  coverage=coverage, radial=True, images_reconstructed=False,
                  interpretation="Nominal slot audit only; a matching header does not prove sample integrity. No resynchronization or RF phase assignment.")
    with zipfile.ZipFile(archive) as source:
        member = source.getinfo(MEMBER)
        if (member.file_size, member.CRC) != (SIZE, CRC):
            raise ValueError("Scan 02 member does not match the published central-directory manifest")
        try:
            with source.open(member) as stream:
                if struct.unpack("<II", stream.read(8)) != (0, 2):
                    raise ValueError("Expected two Siemens VD measurements")
                stream.seek(8 + 152)
                uid, _, start, length = struct.unpack("<IIQQ", stream.read(24))
                stream.seek(start)
                protocol, = struct.unpack("<I", stream.read(4))
                if not 4 <= protocol <= length - CYCLES * per_cycle * RECORD_BYTES:
                    raise ValueError("Invalid imaging measurement bounds")
                imaging_start = start + protocol
                stream.seek(imaging_start)
                first = stream.read(RECORD_BYTES)
                coil_ids = tuple(struct.unpack_from("<H", first,
                                 SCAN_BYTES + channel * CHANNEL_BYTES + 24)[0]
                                 for channel in range(COILS))
                if len(set(coil_ids)) != COILS or record_issue(first, 0, 0, uid, coil_ids):
                    raise ValueError("Cannot establish initial Scan 02 readout layout")
                coverage[0].update(inspected_slots=1, matching_headers=1)
                index = 1
                while index < CYCLES * per_cycle:
                    count = min(128, CYCLES * per_cycle - index)
                    chunk = stream.read(count * RECORD_BYTES)
                    for slot in range(len(chunk) // RECORD_BYTES):
                        row = coverage[index // per_cycle]
                        row["inspected_slots"] += 1
                        issue = record_issue(chunk, slot * RECORD_BYTES, index, uid, coil_ids)
                        if issue is None:
                            row["matching_headers"] += 1
                        elif result["first_mismatch"] is None:
                            result["first_mismatch"] = dict(slot_zero_based=index, issue=issue,
                                                            member_offset=imaging_start + index * RECORD_BYTES)
                        index += 1
                    if len(chunk) != count * RECORD_BYTES:
                        raise EOFError("Short read in nominal imaging record window")
                while stream.read(1024 * 1024):
                    pass
                result["member_crc_verified"] = True
        except (zipfile.BadZipFile, EOFError) as error:
            result["archive_read_error"] = str(error)
    return result


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    payload = audit(Path(inputs["observations"]))
    (output / "scan02_integrity.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
