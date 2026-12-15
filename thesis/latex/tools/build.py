"""Compile the English source edition. No model weights are needed for typesetting."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def run_step(command, work):
    run = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if run.returncode:
        sys.stderr.write(run.stdout.decode(errors="replace")[-5000:] + "\n")
        raise SystemExit(run.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="Read the project results and rebuild the tables and figures.")
    parser.add_argument("--output", type=Path, default=ROOT / "main.pdf")
    args = parser.parse_args()
    if args.regenerate:
        for script in ("build_results.py", "build_interpretation.py", "build_appendix.py", "build_normalization.py", "build_development.py", "build_validation_stress.py", "build_mult_figure.py"):
            subprocess.run([sys.executable, ROOT / "tools" / script], cwd=ROOT, check=True)
    destination = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix="av-emotion-thesis-") as folder:
        work = Path(folder)
        # A single working directory makes bibliography and figure lookup portable.
        for name in ("chapters", "generated"):
            shutil.copytree(ROOT / name, work / name)
        for name in ("main.tex", "references.bib"):
            shutil.copy2(ROOT / name, work / name)
        command = ["pdflatex", "-interaction=nonstopmode", "-file-line-error", "-halt-on-error", "main.tex"]
        run_step(command, work)
        run_step(["bibtex", "main"], work)
        previous = None
        for _ in range(6):
            run_step(command, work)
            log = (work / "main.log").read_text(encoding="utf-8", errors="replace")
            # A float can move after the lists of figures and tables change length.
            state = tuple(path.read_bytes() for path in sorted(work.glob("main.*"))
                          if path.suffix in {".aux", ".toc", ".lof", ".lot", ".out"})
            if state == previous and "Label(s) may have changed" not in log:
                break
            previous = state
        else:
            raise SystemExit("Page references and contents did not stabilize.")
        bib = (work / "main.blg").read_text(encoding="utf-8", errors="replace")
        if "undefined references" in log or "undefined citations" in log or "Warning--I didn't find" in bib:
            raise SystemExit("Unresolved reference or citation in the final typesetting pass.")
        for line in log.splitlines():
            if "Overfull" in line or "LaTeX Warning" in line or "Package hyperref Warning" in line:
                print(line)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep any previous working PDF in place if compilation fails.
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
            stage = Path(staged.name)
        try:
            shutil.copyfile(work / "main.pdf", stage)
            os.replace(stage, destination)
        finally:
            stage.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    main()
