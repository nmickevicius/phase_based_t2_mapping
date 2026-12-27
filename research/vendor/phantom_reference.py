"""Manufacturer workbook interpolation and fixed sphere-to-vial key."""

import numpy as np
import openpyxl

SHEET = "MnCl Solutions @ 3.0T"
# Geometry follows the supplied manual: swapping its horizontal/vertical axes
# places its bottom T2 tag on the right, matching the image and support posts.
# No sorting of measured T2 values is used to assign identities.
SPHERE_IDS = (7, 6, 8, 14, 13, 5, 9, 12, 1, 10, 11, 4, 2, 3)
EXCLUDED = {
    2: "Manufacturer flags drift in relaxation properties; nominal reference is unsuitable for primary accuracy scoring."
}


def read_table(path):
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = []
    for row in workbook[SHEET].iter_rows(values_only=True):
        if (
            isinstance(row[0], str)
            and row[0].startswith("T2-")
            and isinstance(row[1], (int, float))
        ):
            rows.append(
                {
                    "sphere": int(row[0][3:]),
                    "temperature_c": float(row[1]),
                    "t2_ms": float(row[5]),
                    "quoted_sd_ms": float(row[6]),
                    "notes": row[7],
                }
            )
    workbook.close()
    for sphere in range(1, 15):
        available = [r["temperature_c"] for r in rows if r["sphere"] == sphere]
        if 20.0 not in available or 22.0 not in available:
            raise ValueError("Missing interpolation endpoints")
    return rows


def interpolate(table, sphere, temperature):
    rows = sorted(
        (r for r in table if r["sphere"] == sphere), key=lambda r: r["temperature_c"]
    )
    temperatures = np.array([r["temperature_c"] for r in rows])
    if temperature < temperatures.min() or temperature > temperatures.max():
        raise ValueError("Reference extrapolation is not allowed")
    return tuple(
        float(np.interp(temperature, temperatures, [r[key] for r in rows]))
        for key in ("t2_ms", "quoted_sd_ms")
    )
