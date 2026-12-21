# Code written with the help of Claude (Anthropic), following the author's specifications; see the appendix of the paper.
"""Run every notebook in code/ in order, from a fresh kernel, and save their outputs.

Contains no analysis: each stage lives in its own notebook (Requirement 4.8).
Usage:  python run_all.py
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

CODE = Path(__file__).resolve().parent / "code"
NOTEBOOKS = sorted(CODE.glob("[0-9][0-9]_*.ipynb"))

start = time.time()
for path in NOTEBOOKS:
    t0 = time.time()
    print(f"Running {path.name} ...", end=" ", flush=True)
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(CODE)}})
    try:
        client.execute()
    except CellExecutionError as err:
        nbformat.write(nb, path)          # keep the outputs up to the failing cell
        print("FAILED")
        print(err)
        sys.exit(1)
    nbformat.write(nb, path)
    print(f"done ({time.time() - t0:.0f} s)")

print(f"All {len(NOTEBOOKS)} notebooks ran successfully in {(time.time() - start) / 60:.1f} min.")
print("Tables are in results/, figures in figures/.")