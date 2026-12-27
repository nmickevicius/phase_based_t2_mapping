"""Shared StillTeX inputs, export, and provenance for manuscript figures."""
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


class FigureRun:
    def __init__(self):
        self.inputs = {name: Path(path) for name, path in
                       json.loads(os.environ["STILLTEX_INPUTS"]).items()}
        self.output = Path(os.environ["STILLTEX_OUTPUT_DIR"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.cache = TemporaryDirectory(prefix=".mpl-", dir=self.output)
        os.environ["MPLCONFIGDIR"] = self.cache.name
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams.update({"text.usetex": False, "font.family": "serif",
                                    "font.serif": ["cmr10", "DejaVu Serif"],
                                    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                                    "axes.unicode_minus": False, "font.size": 18,
                                    "axes.titlesize": 21, "axes.labelsize": 19,
                                    "xtick.labelsize": 15, "ytick.labelsize": 15,
                                    "legend.fontsize": 16, "pdf.fonttype": 42})

    def export(self, figure, stem):
        from matplotlib import pyplot as plt

        figure.savefig(self.output / f"{stem}.png", dpi=300)
        figure.savefig(self.output / f"{stem}.pdf", dpi=300,
                       metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)

    def provenance(self, **details):
        inputs = {name: {"filename": path.name,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for name, path in sorted(self.inputs.items())}
        packages = {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib")}
        (self.output / "provenance.json").write_text(
            json.dumps({"inputs": inputs, "packages": packages, **details},
                       indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    def table(self, name, fields, rows):
        with (self.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
