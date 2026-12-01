"""The notebooks under notebooks/ and the runner that stores their outputs (scripts/run_notebook.py)."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
# A user's folder in a stored output (JSON escapes Windows backslashes, so they appear doubled).
LOCAL_PATH = re.compile(r"[A-Za-z]:(\\\\|/)Users(\\\\|/)|/home/[^/\s\"]+/|/Users/[^/\s\"]+/")


def _runner():
    spec = importlib.util.spec_from_file_location("run_notebook", ROOT / "scripts" / "run_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _notebook(*sources: str) -> dict:
    cells = [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "source": src, "execution_count": None,
              "outputs": []} for i, src in enumerate(sources)]
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_runner_stores_outputs_like_a_kernel(tmp_path):
    path = tmp_path / "t.ipynb"
    path.write_text(json.dumps(_notebook(
        "print('hi')\nx = 21",
        "x * 2",
        "import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.show()",
        "display(1, 'a')\nx;",
        "1 / 0",
        "print('never')")), encoding="utf-8")
    assert _runner().run_notebook(path) is False

    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    assert cells[0]["outputs"] == [{"output_type": "stream", "name": "stdout", "text": ["hi\n"]}]
    assert cells[1]["outputs"][0]["output_type"] == "execute_result"
    assert cells[1]["outputs"][0]["data"]["text/plain"] == ["42"]
    assert "image/png" in cells[2]["outputs"][0]["data"]
    assert [o["output_type"] for o in cells[3]["outputs"]] == ["display_data", "display_data"]  # `x;` is silent
    assert cells[4]["outputs"][0]["ename"] == "ZeroDivisionError"
    assert cells[5]["execution_count"] is None and cells[5]["outputs"] == []   # nothing runs after an error

    import matplotlib.pyplot as plt
    assert plt.show.__module__ == "matplotlib.pyplot"     # the runner put plt.show back


def test_results_notebook_runs(tmp_path):
    """Notebook 2 reads only results/*.csv, so it runs anywhere in seconds."""
    nb = ROOT / "notebooks" / "02_results_walkthrough.ipynb"
    out = tmp_path / nb.name
    assert _runner().run_notebook(nb, out=out)
    cells = json.loads(out.read_text(encoding="utf-8"))["cells"]
    assert all(c["execution_count"] for c in cells if c["cell_type"] == "code")


# Keys nbformat 4.5 requires, per cell type and output type.
CELL_KEYS = {"markdown": {"id", "cell_type", "metadata", "source"},
             "code": {"id", "cell_type", "metadata", "source", "execution_count", "outputs"}}
OUTPUT_KEYS = {"stream": {"name", "text"}, "display_data": {"data", "metadata"},
               "execute_result": {"data", "metadata", "execution_count"}, "error": {"ename", "evalue", "traceback"}}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_stored_notebooks_are_executed_and_clean(path):
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert (nb["nbformat"], nb["nbformat_minor"]) >= (4, 5)
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    for cell in nb["cells"]:
        assert CELL_KEYS[cell["cell_type"]] <= cell.keys()
        for out in cell.get("outputs", []):
            assert OUTPUT_KEYS[out["output_type"]] <= out.keys()
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["execution_count"] for c in code), f"run: python scripts/run_notebook.py {path.name}"
    assert not [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
    assert not LOCAL_PATH.search(raw), "a stored output shows a local folder"
