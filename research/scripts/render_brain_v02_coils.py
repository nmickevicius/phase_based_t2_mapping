"""Export the measured Vol02 coil volumes and indexed axial scout."""
import sys

sys.dont_write_bytecode = True

from render_brain_v01_coils import main


if __name__ == "__main__":
    main("Vol02", show_suptitle=False)
