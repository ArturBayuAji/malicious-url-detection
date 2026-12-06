#!/usr/bin/env python3
"""First-pass public-release audit helper.

Place this file at scripts/audit_public_release.py in the project repository.
Run from the repository root with: python scripts/audit_public_release.py

The report avoids printing detected URL values. This is a screening aid, not a
legal opinion or a guarantee that a repository is safe to publish.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SUSPICIOUS_EXTENSIONS = {
    ".csv", ".parquet", ".feather", ".arrow", ".pkl", ".pickle",
    ".joblib", ".sqlite", ".db", ".zip", ".7z", ".tar", ".gz",
}
URL_PATTERN = re.compile(
    r"(?i)(?:https?://|ftp://|www\.)[^\s\"'<>]+|"
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|net|org|edu|gov|io|co|info|biz|ru|cn|uk|id|xyz|top|site|online)"
    r"(?::\d{1,5})?(?:/[^\s\"'<>]*)?"
)
EXCLUDED_NOTEBOOK_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}


def run_git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8",
        errors="replace", capture_output=True, check=False,
    )


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def under_data(path: str) -> bool:
    p = normalize(path)
    return p.startswith("data/raw/") or p.startswith("data/processed/")


def is_gitkeep_placeholder(path: str) -> bool:
    """Return True for the conventional .gitkeep folder placeholder.

    Empty .gitkeep files are intentionally trackable so Git preserves the
    empty data/raw and data/processed directories. They are not dataset files.
    The local-file section separately checks that a current .gitkeep is empty.
    """
    return Path(normalize(path)).name == ".gitkeep"


def iter_notebooks() -> Iterable[Path]:
    for path in ROOT.rglob("*.ipynb"):
        rel_parts = set(path.relative_to(ROOT).parts)
        if rel_parts.isdisjoint(EXCLUDED_NOTEBOOK_DIRS):
            yield path


def flatten_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from flatten_strings(item)


def scan_notebook_object(notebook: dict[str, Any]) -> tuple[int, list[tuple[int, int]]]:
    total = 0
    cells_with_candidates: list[tuple[int, int]] = []
    for cell_index, cell in enumerate(notebook.get("cells", [])):
        cell_count = 0
        # Outputs are the primary risk: dataframe displays and printed records can
        # be saved in the .ipynb even when the source CSV is ignored by Git.
        for output in cell.get("outputs", []):
            for text_value in flatten_strings(output.get("data", {})):
                cell_count += len(URL_PATTERN.findall(text_value))
            for text_value in flatten_strings(output.get("text", [])):
                cell_count += len(URL_PATTERN.findall(text_value))
        if cell_count:
            total += cell_count
            cells_with_candidates.append((cell_index, cell_count))
    return total, cells_with_candidates


def scan_notebook(path: Path) -> tuple[int, list[tuple[int, int]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[REVIEW] Could not parse notebook {path.relative_to(ROOT)}: {exc}")
        return -1, []
    return scan_notebook_object(data)


def main() -> int:
    print(f"Repository: {ROOT}")
    if not (ROOT / ".git").exists():
        print("[BLOCKER] .git not found. Put this script inside the repository at scripts/audit_public_release.py.")
        return 2

    blockers = 0
    reviews = 0

    section("1. Current index")
    tracked = run_git("ls-files")
    if tracked.returncode != 0:
        print(f"[BLOCKER] git ls-files failed: {tracked.stderr.strip()}")
        return 2
    tracked_paths = [line.strip() for line in tracked.stdout.splitlines() if line.strip()]
    tracked_data = sorted(
        p for p in tracked_paths if under_data(p) and not is_gitkeep_placeholder(p)
    )
    tracked_artifacts = sorted(p for p in tracked_paths if Path(p).suffix.lower() in SUSPICIOUS_EXTENSIONS)
    print(f"Tracked paths: {len(tracked_paths)}")
    if tracked_data:
        blockers += 1
        print("[BLOCKER] Tracked data files under data/raw or data/processed:")
        for path in tracked_data:
            print(f"  - {path}")
    else:
        placeholders = [p for p in tracked_paths if under_data(p) and is_gitkeep_placeholder(p)]
        if placeholders:
            print("[PASS] No dataset files are tracked; only .gitkeep directory placeholders are tracked:")
            for path in sorted(placeholders):
                print(f"  - {path}")
        else:
            print("[PASS] No data/raw or data/processed files are currently tracked.")
    if tracked_artifacts:
        reviews += 1
        print("[REVIEW] Tracked data/archive/model-like extensions (inspect each file):")
        for path in tracked_artifacts:
            print(f"  - {path}")
    else:
        print("[PASS] No tracked files with the screened data/archive extensions.")

    section("2. Reachable Git history")
    history_data = run_git("log", "--all", "--full-history", "--format=", "--name-only", "--", "data/raw", "data/processed")
    if history_data.returncode != 0:
        blockers += 1
        print(f"[BLOCKER] Unable to inspect data-folder history: {history_data.stderr.strip()}")
    else:
        historical_paths = sorted({
            normalize(p.strip()) for p in history_data.stdout.splitlines()
            if p.strip() and under_data(p) and not is_gitkeep_placeholder(p)
        })
        if historical_paths:
            blockers += 1
            print("[BLOCKER] Dataset/data files appear in reachable Git history (including deleted files):")
            for path in historical_paths:
                print(f"  - {path}")
        else:
            historical_placeholders = sorted({
                normalize(p.strip()) for p in history_data.stdout.splitlines()
                if p.strip() and under_data(p) and is_gitkeep_placeholder(p)
            })
            if historical_placeholders:
                print("[PASS] No dataset files found in reachable history; only .gitkeep placeholders appear:")
                for path in historical_placeholders:
                    print(f"  - {path}")
            else:
                print("[PASS] No data/raw or data/processed paths found in reachable commit history.")

    objects = run_git("rev-list", "--objects", "--all")
    historical_notebooks: list[tuple[str, str]] = []
    if objects.returncode != 0:
        reviews += 1
        print(f"[REVIEW] Could not enumerate historical Git objects: {objects.stderr.strip()}")
    else:
        historical_suspicious = sorted({
            parts[1].strip() for line in objects.stdout.splitlines()
            if len(parts := line.split(" ", 1)) == 2
            and Path(parts[1].strip()).suffix.lower() in SUSPICIOUS_EXTENSIONS
        })
        if historical_suspicious:
            blockers += 1
            print("[BLOCKER] Data/archive/model-like files appear in reachable Git history:")
            for path in historical_suspicious:
                print(f"  - {path}")
        else:
            print("[PASS] No screened data/archive/model-like file extensions found in reachable Git history.")

        for line in objects.stdout.splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip().lower().endswith(".ipynb"):
                historical_notebooks.append((parts[0], parts[1].strip()))
        seen: set[str] = set()
        historical_nb_reviews = 0
        historical_nb_errors = 0
        for sha, path in historical_notebooks:
            if sha in seen:
                continue
            seen.add(sha)
            blob = run_git("cat-file", "blob", sha)
            if blob.returncode != 0:
                historical_nb_errors += 1
                print(f"[REVIEW] Could not read historical notebook blob {path}@{sha[:10]}.")
                continue
            try:
                notebook = json.loads(blob.stdout)
            except json.JSONDecodeError:
                historical_nb_errors += 1
                print(f"[REVIEW] Could not parse historical notebook blob {path}@{sha[:10]}.")
                continue
            count, cells = scan_notebook_object(notebook)
            if count:
                historical_nb_reviews += 1
                reviews += 1
                print(f"[REVIEW] Historical notebook {path}@{sha[:10]}: {count} URL-like output strings; candidate cells {cells}.")
        if historical_nb_errors:
            reviews += 1
            print(f"[REVIEW] {historical_nb_errors} historical notebook object(s) could not be inspected.")
        if historical_nb_reviews == 0 and historical_nb_errors == 0:
            print("[PASS] No URL-like strings detected in reachable historical notebook outputs.")

    section("3. .gitignore coverage")
    ignore_targets = [
        "data/raw/malicious_urls_651191.csv",
        "data/processed/malicious_urls_cleaned.csv",
        "data/processed/url_features.csv",
        ".venv/", "__pycache__/sample.pyc", ".pytest_cache/sample",
        "notebooks/.ipynb_checkpoints/sample.ipynb",
    ]
    missing = [p for p in ignore_targets if run_git("check-ignore", "-q", p).returncode != 0]
    if missing:
        blockers += 1
        print("[BLOCKER] These sample paths are not ignored:")
        for path in missing:
            print(f"  - {path}")
    else:
        print("[PASS] All sampled local data/environment/cache paths are ignored.")
    rules = run_git("check-ignore", "-v", *ignore_targets)
    if rules.stdout.strip():
        print("Matching ignore rules:")
        for line in rules.stdout.splitlines():
            print(f"  {line}")

    section("4. Local-only data files")
    for folder_name in ("data/raw", "data/processed"):
        folder = ROOT / folder_name
        local_files = sorted(p for p in folder.rglob("*") if p.is_file()) if folder.exists() else []
        print(f"{folder_name}: {len(local_files)} file(s)")
        for path in local_files:
            rel = path.relative_to(ROOT).as_posix()
            if path.name == ".gitkeep":
                if path.stat().st_size == 0:
                    print(f"  [PLACEHOLDER] {rel} (empty)" + (" [tracked]" if rel in tracked_paths else ""))
                else:
                    print(f"[REVIEW] {rel} is named .gitkeep but is not empty; inspect its contents.")
                    reviews += 1
                continue
            if rel in tracked_paths:
                print(f"[BLOCKER] Tracked local data file: {rel}")
                blockers += 1
            else:
                print(f"  [LOCAL ONLY] {rel}")

    section("5. Current notebook outputs")
    notebooks = list(iter_notebooks())
    if not notebooks:
        reviews += 1
        print("[REVIEW] No notebooks found. Confirm this is expected for this project.")
    else:
        for path in notebooks:
            count, cells = scan_notebook(path)
            rel = path.relative_to(ROOT).as_posix()
            if count < 0:
                reviews += 1
            elif count:
                reviews += 1
                print(f"[REVIEW] {rel}: {count} URL-like output string(s); candidate cells {cells}.")
            else:
                print(f"[PASS] {rel}: no URL-like strings detected in saved outputs.")
    print("[NOTE] Heuristic scan only. Manually inspect notebook tables, plots, attachments, and outputs even when no candidates are detected.")

    section("6. Working tree")
    status = run_git("status", "--short")
    if status.stdout.strip():
        reviews += 1
        print("[REVIEW] Uncommitted or untracked paths exist; inspect every item before staging:")
        for line in status.stdout.splitlines():
            print(f"  {line}")
    else:
        print("[PASS] Working tree is clean.")

    section("RESULT")
    print(f"Blockers: {blockers}; manual review items: {reviews}")
    if blockers:
        print("DO NOT publish. Resolve every blocker and rerun this audit.")
        return 1
    if reviews:
        print("NOT CLEARED YET. Resolve every review item and complete the human checklist.")
        return 0
    print("FIRST-PASS SCREENING PASSED. Complete the human checklist and clean-clone test before publishing.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
