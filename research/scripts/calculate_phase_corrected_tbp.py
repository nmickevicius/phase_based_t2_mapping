"""Calculate pooled TBP comparisons after between-batch phase alignment."""
import sys

sys.dont_write_bytecode = True

from calculate_batch_fit import main


if __name__ == "__main__":
    main(include_pooled=True)
