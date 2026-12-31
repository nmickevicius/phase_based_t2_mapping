"""Publish the compact numerical result from the raw-data calculation stage."""
import json
import os
from pathlib import Path
import shutil


def main():
    inputs = json.loads(os.environ['STILLTEX_INPUTS'])
    out = Path(os.environ['STILLTEX_OUTPUT_DIR'])
    shutil.copyfile(inputs['calculated'], out / 'vol02-fit-foreground-t2-errors.json')


if __name__ == '__main__':
    main()
