"""Reconstruct only intact Vol01 Cartesian acquisition blocks using twixtools."""
import ctypes
import json
import os
from pathlib import Path
import struct

import h5py
import numpy as np
from scipy import fft
import twixtools
from twixtools.geometry import quat_to_rotmat
from twixtools.mdb import Mdb
from twixtools.mdh_def import Channel_header, Scan_header

MEASUREMENT = 2
VOLUMES = 12


def measurement_bounds(stream, measurement=MEASUREMENT):
    initial, count = struct.unpack("<II", stream.read(8))
    if initial != 0 or not measurement < count <= 64:
        raise ValueError("Expected Vol01 Siemens VD/VE multi-RAID data")
    stream.seek(8 + 152 * measurement + 8)
    offset, size = struct.unpack("<QQ", stream.read(16))
    stream.seek(offset)
    header_size, = struct.unpack("<I", stream.read(4))
    if not 4 <= header_size < size:
        raise ValueError("Invalid Twix protocol header size")
    return offset + header_size, min(offset + size, os.fstat(stream.fileno()).st_size)


def axial_geometry(quaternion, slab):
    if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-5):
        raise ValueError("Invalid orientation quaternion")
    prs_to_sct = quat_to_rotmat(*quaternion)
    prs_to_sct[:, :2] *= -1
    acquisition_to_sct = prs_to_sct[:, [2, 0, 1]]
    target = acquisition_to_sct[[2, 1, 0]]
    order = tuple(np.argmax(abs(target), axis=1).tolist())
    signs = target[np.arange(3), order]
    if len(set(order)) != 3 or not np.allclose(abs(signs), 1, atol=1e-5):
        raise ValueError("Expected orthogonal acquisition; this pipeline does not interpolate")
    normal = [slab["sNormal"].get(key, 0) for key in ("dSag", "dCor", "dTra")]
    if not np.allclose(abs(np.asarray(normal)), abs(acquisition_to_sct[:, 0]), atol=1e-5):
        raise ValueError("Protocol slab normal and MDH orientation disagree")
    return order, tuple(np.flatnonzero(signs < 0)), acquisition_to_sct.tolist()


def reconstruct(kspace, order, reverse, readout_base):
    axes = (0, 1, 2)
    shifted = fft.ifftshift(kspace, axes=axes)
    images = fft.fftshift(fft.ifftn(shifted, axes=axes, workers=2, norm="ortho",
                                 overwrite_x=True), axes=axes)
    crop = (images.shape[2] - readout_base) // 2
    return np.flip(images[:, :, crop:crop + readout_base].transpose((*order, 3)), axis=reverse)


def calculate(raw, output, measurement=MEASUREMENT, require_all=False, *, axial_index=None):
    protocol, = twixtools.read_twix(str(raw), include_scans=[measurement], parse_data=False,
                                   parse_pmu=False, parse_geometry=False, verbose=False)
    yaps = protocol["hdr"]["MeasYaps"]
    slab = yaps["sSliceArray"]["asSlice"][0]
    encoding = yaps["sKSpace"]
    if (encoding["ucDimension"], encoding["ucTrajectory"]) != (4, 1):
        raise ValueError("Expected 3D Cartesian encoding")
    if any(yaps["sPat"][key] != 1 for key in ("lAccelFactPE", "lAccelFact3D")):
        raise ValueError("This direct FFT requires unaccelerated Cartesian encoding")
    native = tuple(int(encoding[key]) for key in ("lPartitions", "lPhaseEncodingLines", "lBaseResolution"))
    partitions, lines, base = native
    per_volume = partitions * lines
    header_bytes = ctypes.sizeof(Scan_header)
    accepted = complete = 0
    stop = None
    rejected_readout = None
    with raw.open("rb", buffering=1024 * 1024) as stream, h5py.File(output / "coil_images.h5", "w") as h5:
        position, end = measurement_bounds(stream, measurement)
        stream.seek(position)
        first = Scan_header.from_buffer_copy(stream.read(header_bytes))
        columns, coils = int(first.SamplesInScan), int(first.UsedChannels)
        if columns != 2 * base or not coils:
            raise ValueError("Unexpected readout oversampling or coil count")
        dma_bytes = header_bytes + coils * (ctypes.sizeof(Channel_header) + 8 * columns)
        centres = (first.CenterPar, first.CenterLin, first.CenterCol)
        if centres != (partitions // 2, lines // 2, columns // 2):
            raise ValueError("Encoding centres do not match the Cartesian grid")
        quaternion = tuple(first.SliceData.Quaternion)
        order, reverse, orientation = axial_geometry(quaternion, slab)
        shape = tuple(native[index] for index in order)
        if axial_index is not None and not 0 <= axial_index < shape[0]:
            raise ValueError(f"Axial slice {axial_index} outside reconstructed grid of {shape[0]} slices")
        stored_shape = shape if axial_index is None else (1, *shape[1:])
        coil_images = h5.create_dataset("coil_images", shape=(0, *stored_shape, coils),
                                        maxshape=(VOLUMES, *stored_shape, coils), dtype=np.complex64,
                                        chunks=(1, 1, *stored_shape[1:], coils))
        if axial_index is not None:
            coil_images.attrs["stored_axial_index_zero_based"] = axial_index
        coil_images.attrs["axis_order"] = "acquisition_volume,axial,coronal,sagittal,coil"
        coil_images.attrs["rf_phase_degrees_known"] = False
        buffer = np.empty((partitions, lines, columns, coils), dtype=np.complex64)
        coil_ids = None
        while position + header_bytes <= end and complete < VOLUMES:
            stream.seek(position)
            header = Scan_header.from_buffer_copy(stream.read(header_bytes))
            flags = int(header.EvalInfoMask)
            index = accepted % per_volume
            partition, line = divmod(index, lines)
            observed = (header.SamplesInScan, header.UsedChannels, header.Counter.Par, header.Counter.Lin)
            if (observed != (columns, coils, partition, line)
                    or (int(header.FlagsAndDMALength) & 0x1ffffff) != dma_bytes
                    or position + dma_bytes > end
                    or header.ScanCounter != first.ScanCounter + accepted
                    or bool(flags & (1 << 28)) != (index == 0)
                    or bool(flags & (1 << 29)) != (index == per_volume - 1)
                    or flags & ((1 << 0) | (1 << 5) | (1 << 17) | (1 << 24))
                    or tuple(header.SliceData.Quaternion) != quaternion):
                stop = "Invalid or unsupported readout header; trailing bytes not reconstructed"
                break
            stream.seek(position)
            readout = Mdb(stream, version_is_ve=True)
            identifiers = tuple(int(channel.ChannelId) for channel in readout.channel_hdr)
            if not readout.is_image_scan():
                stop = "Expected an image scan inside the Cartesian volume"
            elif any(channel.ScanCounter != header.ScanCounter for channel in readout.channel_hdr):
                stop = "Channel header does not match its readout counter"
            elif len(set(identifiers)) != coils or (coil_ids is not None and identifiers != coil_ids):
                stop = "Unexpected coil identifiers inside the Cartesian volume"
            if stop is not None:
                rejected_readout = dict(volume_zero_based=complete, partition=partition, line=line,
                                        scan_counter=int(header.ScanCounter))
                break
            if coil_ids is None:
                coil_ids = identifiers
            buffer[partition, line] = readout.data.T
            accepted += 1
            position += dma_bytes
            if accepted % per_volume:
                continue
            images = reconstruct(buffer, order, reverse, base)
            if not np.isfinite(images).all():
                raise ValueError("Non-finite reconstructed coil images")
            coil_images.resize(complete + 1, axis=0)
            if axial_index is None:
                coil_images[complete] = images
                if complete == 0:
                    h5.create_dataset("scout_rss", data=np.sqrt(np.sum(abs(images) ** 2, axis=-1)))
            else:
                coil_images[complete, 0] = images[axial_index]
            del images
            complete += 1
            description = "complete acquisition volume" if axial_index is None else f"axial slice {axial_index} of acquisition volume"
            print(f"Wrote {description} {complete}", flush=True)
        if not complete:
            raise ValueError(f"No complete volume: stopped at byte {position} ({stop})")
        if require_all and complete != VOLUMES:
            raise ValueError(f"Required {VOLUMES} complete volumes; found {complete}: {stop} at {position}")
        coil_images.attrs["channel_ids"] = coil_ids
        widths = (slab["dThickness"], slab["dPhaseFOV"], slab["dReadoutFOV"])
        coil_images.attrs["voxel_size_mm"] = [widths[index] / native[index] for index in order]
        qc = dict(measurement_index_zero_based=measurement, complete_volumes=complete,
                  expected_volumes=VOLUMES, accepted_readouts=accepted,
                  partial_readouts_excluded=accepted - complete * per_volume,
                  stop_offset_bytes=position, stop_reason=stop or "Reached expected count or measurement boundary",
                  rejected_readout=rejected_readout,
                  coil_images_shape=list(coil_images.shape), acquisition_to_siemens_sct=orientation,
                  axial_indices_zero_based=True, raw_rf_phase_order_unverified=True,
                  scanner_raw_correction_applied=False,
                  reconstruction="Centered orthonormal 3D inverse FFT and central readout crop; no coil combination or missing data fills")
        if axial_index is not None:
            qc.update(stored_axial_index_zero_based=axial_index, reconstructed_spatial_shape=list(shape))
        h5.attrs["reconstruction_qc"] = json.dumps(qc, sort_keys=True)
    (output / "twix_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")


def main():
    inputs = json.loads(os.environ["STILLTEX_INPUTS"])
    output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    calculate(Path(inputs["observations"]), output)


if __name__ == "__main__":
    main()
