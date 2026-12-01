"""Check one study-day folder (or one-day chapter folder) of the study book.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/tools/check_day.py FOLDER --reference SOLUTIONS.py

What it checks:
  1. All required files exist.
  2. Every ```python block in lesson.md and dataset_practice.md runs on its own.
  3. In lesson.md, the real output equals the ```output block under the code.
     A block marked ```python norun is skipped and must NOT show an output.
  4. practice.py is an unfinished exercise: every test fails.
  5. With the reference solutions, every test passes.
  6. Every relative link and picture in the .md files exists.

The reference file is a complete practice.py with solutions. Keep it outside the book.
"""

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED = [
    "README.md",
    "lesson.md",
    "dataset_practice.md",
    "practice.py",
    "test_practice.py",
    "answers.md",
    "interview_notes.md",
    "results_log.md",
]
ENV = {
    **os.environ,
    "MPLBACKEND": "Agg",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def fences(text):
    """Return a list of (first line number, info string, body, text between blocks)."""
    found, lines, i, gap = [], text.splitlines(), 0, []
    while i < len(lines):
        match = re.match(r"^(\s*)(`{3,})(.*)$", lines[i])
        if not match:
            gap.append(lines[i])
            i += 1
            continue
        indent, ticks, info = match.groups()
        start, body = i + 1, []
        i += 1
        while i < len(lines) and not re.match(rf"^\s*{ticks}`*\s*$", lines[i]):
            body.append(lines[i][len(indent):] if lines[i].startswith(indent) else lines[i])
            i += 1
        i += 1
        found.append((start, info.strip(), "\n".join(body), "\n".join(gap)))
        gap = []
    return found


def clean(output):
    return "\n".join(line.rstrip() for line in output.rstrip().splitlines())


def run_block(code, folder):
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "block.py"
        script.write_text(code, encoding="utf-8")
        runner = (
            "import runpy, sys; sys.path[0] = ''; "
            f"runpy.run_path({str(script)!r}, run_name='__main__')"
        )
        return subprocess.run(
            [sys.executable, "-c", runner],
            cwd=folder, env=ENV, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=600,
        )


def check_code(folder, name, compare, problems):
    blocks = fences((folder / name).read_text(encoding="utf-8"))
    ran = skipped = 0
    for index, (line, info, body, _) in enumerate(blocks):
        words = info.split()
        if not words or words[0] != "python":
            continue
        following = blocks[index + 1] if index + 1 < len(blocks) else None
        has_output = bool(
            following and following[1] == "output" and not following[3].strip()
        )
        if "norun" in words:
            skipped += 1
            if has_output:
                problems.append(f"{name}:{line} is 'norun' but shows an output block")
            continue
        result = run_block(body, folder)
        ran += 1
        if result.returncode != 0:
            problems.append(f"{name}:{line} code failed:\n{result.stderr[-1500:]}")
        elif compare:
            real = clean(result.stdout)
            if has_output and real != clean(following[2]):
                problems.append(
                    f"{name}:{line} output is different.\n--- real ---\n{real[:1500]}"
                )
            elif not has_output and real:
                problems.append(f"{name}:{line} prints text but has no output block")
    print(f"{name}: {ran} code blocks run, {skipped} marked norun")


def pytest_summary(folder):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(folder), "-q", "--tb=short",
         "-p", "no:cacheprovider", "--rootdir", str(folder)],
        env=ENV, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=600,
    )
    last = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else result.stderr
    counts = {
        word: int(number)
        for number, word in re.findall(r"(\d+) (passed|failed|skipped|error)", last)
    }
    return last, counts, result.stdout


def functions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def check_tests(folder, reference, problems):
    last, counts, _ = pytest_summary(folder)
    print("tests on the unfinished practice.py:", last)
    if counts.get("passed", 0) or not counts.get("failed", 0) or counts.get("error", 0):
        problems.append("On the unfinished practice.py every test must FAIL: " + last)
    if reference is None:
        problems.append("No --reference file given, so the tests were not proven")
        return
    missing = functions(folder / "practice.py") - functions(reference)
    if missing:
        problems.append(f"The reference file lacks: {sorted(missing)}")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "day"
        shutil.copytree(folder, copy)
        shutil.copy(reference, copy / "practice.py")
        last, counts, full = pytest_summary(copy)
    print("tests with the reference solutions:", last)
    if not counts.get("passed", 0) or any(counts.get(k, 0) for k in ("failed", "error", "skipped")):
        problems.append("With the reference every test must PASS:\n" + full[-2500:])


def check_links(folder, problems):
    for page in folder.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        text = re.sub(r"`[^`\n]*`", "", text)
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            target = link.split("#")[0]
            if target and not re.match(r"^[a-z]+:", target):
                if not (page.parent / target).exists():
                    problems.append(f"{page.name}: broken link {link}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-lines", type=int, help="longest allowed lesson.md")
    args = parser.parse_args()
    folder = args.folder.resolve()
    reference = args.reference.resolve() if args.reference else None
    problems = []

    absent = [name for name in REQUIRED if not (folder / name).is_file()]
    if absent:
        print("FAIL: missing files:", ", ".join(absent))
        return 1
    lines = len((folder / "lesson.md").read_text(encoding="utf-8").splitlines())
    print(f"lesson.md: {lines} lines")
    if args.max_lines and lines > args.max_lines:
        problems.append(f"lesson.md has {lines} lines; the limit is {args.max_lines}")
    check_code(folder, "lesson.md", True, problems)
    check_code(folder, "dataset_practice.md", False, problems)
    check_tests(folder, reference, problems)
    check_links(folder, problems)

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s)")
        for item in problems:
            print(" -", item)
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
