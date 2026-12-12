"""Validate notebook structure and Python cell syntax without executing Colab operations."""

import ast
from pathlib import Path

import nbformat

for path in sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and not cell.outputs
    print(path.name, "Notebook schema and Python cell syntax valid; no saved output.")
