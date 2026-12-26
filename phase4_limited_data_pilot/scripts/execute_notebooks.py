"""Run notebooks from top to bottom and save them with their outputs:  python scripts/execute_notebooks.py 05_small_data_results"""
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

folder = Path(__file__).resolve().parents[1] / "notebooks"
for name in sys.argv[1:]:
    nb = nbformat.read(folder / f"{name}.ipynb", 4)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(folder)}}).execute()
    nbformat.write(nb, folder / f"{name}.ipynb"); print("done:", name)
