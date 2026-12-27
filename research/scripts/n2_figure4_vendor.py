"""Expose Figure 4's declared vendor package to the calculation entry point."""
from importlib import import_module
from pathlib import Path
import sys

research_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(research_dir))
package = import_module("vendor")
if Path(package.__file__).resolve().parent != research_dir / "vendor":
    raise ImportError("Expected the Figure 4 vendor package from the project snapshot")

dual = import_module(".dual", package.__name__)
gibbs = import_module(".gibbs", package.__name__)
phase = import_module(".phase", package.__name__)
phase_drift = import_module(".phase_drift", package.__name__)
phantom_reference = import_module(".phantom_reference", package.__name__)
phantom_roi = import_module(".phantom_roi", package.__name__)
scan = import_module(".scan", package.__name__)
