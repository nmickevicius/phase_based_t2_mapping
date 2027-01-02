"""Rebuild the Vol02 TV display planes without the later brain-mask analysis."""
import sys

sys.dont_write_bytecode = True

from calculate_brain_v02_drift_3d_rmse import main


if __name__ == "__main__":
    main(include_brain_agreement=False)
