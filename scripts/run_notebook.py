"""Run a notebook's code cells in order and save their outputs, without Jupyter.

The project's environment has no Jupyter (requirements.txt keeps to the pipeline's own stack), so
this runner executes the notebooks under notebooks/ and stores what each cell prints, returns and
plots, the way a Jupyter run would:

    python scripts/run_notebook.py notebooks/02_results_walkthrough.ipynb

Cells share one namespace and run with the notebook's folder as the working directory, like a
kernel. A cell's last expression is shown (a pandas DataFrame as an HTML table), `display(...)`
works, and matplotlib figures are saved as PNG at plt.show() and when the cell ends. Magics (%...)
are not supported. To work with the notebooks interactively, install Jupyter
(`pip install jupyterlab`) and open them as usual.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import os
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

TEXT_MIMES = ("text/plain", "text/html", "text/markdown")


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


class _Stream(io.TextIOBase):
    """A cell's stdout or stderr: consecutive writes merge into one stream output."""

    def __init__(self, sink: list, name: str):
        super().__init__()
        self.sink, self.name = sink, name

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not s:
            return 0
        last = self.sink[-1] if self.sink else None
        if last is not None and last["output_type"] == "stream" and last["name"] == self.name:
            last["text"] += s
        else:
            self.sink.append({"output_type": "stream", "name": self.name, "text": s})
        return len(s)


def _bundle(obj) -> dict:
    """MIME bundle of a value, as Jupyter's display machinery builds it for common objects."""
    data = {"text/plain": repr(obj)}
    for attr, mime in (("_repr_html_", "text/html"), ("_repr_markdown_", "text/markdown")):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                value = fn()
            except Exception:  # noqa: BLE001 - a failing rich repr falls back to text
                value = None
            if value:
                data[mime] = value
    return data


class Runner:
    def __init__(self, dpi: int = 110):
        self.dpi = dpi
        self.outputs: list[dict] = []
        self.ns: dict = {"__name__": "__main__", "display": self.display}
        self.plt = None
        try:
            import matplotlib
        except ImportError:
            return
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self._show = plt.show
        plt.show = lambda *args, **kwargs: self._flush_figures()
        self.plt = plt

    def close(self) -> None:
        """Puts plt.show back (the runner may share a process with other code, e.g. tests)."""
        if self.plt is not None:
            self.plt.close("all")
            self.plt.show = self._show

    def display(self, *objs) -> None:
        for obj in objs:
            self.outputs.append({"output_type": "display_data", "metadata": {}, "data": _bundle(obj)})

    def _flush_figures(self) -> None:
        if self.plt is None:
            return
        for num in self.plt.get_fignums():
            fig = self.plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=self.dpi, bbox_inches="tight")
            w, h = fig.get_size_inches() * fig.dpi
            self.outputs.append({"output_type": "display_data", "metadata": {}, "data": {
                "image/png": base64.b64encode(buf.getvalue()).decode("ascii"),
                "text/plain": f"<Figure size {w:.0f}x{h:.0f} with {len(fig.axes)} Axes>"}})
        self.plt.close("all")

    def run_cell(self, source: str, count: int) -> tuple[list[dict], bool]:
        """Runs one cell; returns its outputs and whether it raised."""
        self.outputs = []
        name = f"<cell {count}>"
        failed = False
        try:
            with redirect_stdout(_Stream(self.outputs, "stdout")), redirect_stderr(_Stream(self.outputs, "stderr")):
                tree = ast.parse(source, filename=name)
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, name, "exec"), self.ns)
                value = eval(compile(ast.Expression(last.value), name, "eval"), self.ns) if last else None
                if value is not None and not source.rstrip().endswith(";"):
                    self.outputs.append({"output_type": "execute_result", "execution_count": count,
                                         "metadata": {}, "data": _bundle(value)})
                self._flush_figures()
        except (Exception, SystemExit) as e:  # noqa: BLE001 - reported in the notebook, like a kernel
            failed = True
            if self.plt is not None:
                self.plt.close("all")
            frames = traceback.extract_tb(e.__traceback__)
            first = next((i for i, f in enumerate(frames) if f.filename.startswith("<cell")), 0)
            keep = frames[first:]   # from the cell down into the libraries, without the runner's frames
            tb = ["Traceback (most recent call last):"]
            tb += [line.rstrip("\n") for line in traceback.format_list(keep)]
            tb += [line.rstrip("\n") for line in traceback.format_exception_only(type(e), e)]
            self.outputs.append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e),
                                 "traceback": tb})
        return self.outputs, failed


def _store(outputs: list[dict]) -> list[dict]:
    """nbformat stores multi-line text as lists of lines."""
    for out in outputs:
        if out["output_type"] == "stream":
            out["text"] = _lines(out["text"])
        for mime, value in (out.get("data") or {}).items():
            if mime in TEXT_MIMES and isinstance(value, str):
                out["data"][mime] = _lines(value)
    return outputs


def run_notebook(path: Path, dpi: int = 110, stop_on_error: bool = True, out: Path | None = None) -> bool:
    """Executes the notebook at `path` (its folder is the working directory) and writes it, with
    outputs, to `out` (default: in place). Returns False if a cell raised."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    runner = Runner(dpi=dpi)
    cwd, argv = os.getcwd(), sys.argv
    os.chdir(path.parent)
    sys.argv = [str(path)]
    failed_any, skip, count, t_all = False, False, 0, time.time()
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            if skip:                # after an error, later cells are left unrun, as in a kernel run
                cell["outputs"], cell["execution_count"] = [], None
                continue
            count += 1
            t0 = time.time()
            outputs, failed = runner.run_cell(source, count)
            cell["outputs"], cell["execution_count"] = _store(outputs), count
            print(f"[{path.name}] cell {count}: {time.time() - t0:.1f}s" + (" FAILED" if failed else ""),
                  file=sys.__stdout__, flush=True)
            if failed:
                failed_any, skip = True, stop_on_error
    finally:
        runner.close()
        os.chdir(cwd)
        sys.argv = argv
    (out or path).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{path.name}] {'had errors' if failed_any else 'done'} in {time.time() - t_all:.0f}s",
          file=sys.__stdout__, flush=True)
    return not failed_any


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("notebooks", nargs="+", type=Path)
    p.add_argument("--dpi", type=int, default=110, help="resolution of the saved figures")
    p.add_argument("--keep-going", action="store_true", help="run the remaining cells after an error")
    args = p.parse_args(argv)
    ok = True
    for nb in args.notebooks:
        ok = run_notebook(nb.resolve(), dpi=args.dpi, stop_on_error=not args.keep_going) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
