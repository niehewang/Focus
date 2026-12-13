"""Inspect tracked files or a clean export. Use --history after a full checkout."""

import argparse
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ALLOW = {
    ".github/workflows/checks.yml", ".gitignore", "README.md", "SECURITY.md",
    "examples/__init__.py", "examples/demo.py", "focus/__init__.py", "focus/__main__.py",
    "focus/baselines.py", "focus/model.py", "focus/replay.py", "focus/review.py",
    "focus/score.cpp", "pyproject.toml", "requirements.txt", "tests/test_focus.py",
    "tests/test_comparisons.py", "tools/check_release.py",
}
RULES = {
    "absolute path": r"(?i)\b[a-z]:[\\/]|/(?:home|Users|mnt|root|opt|srv|var|data|tmp)/",
    "network address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:https?|ssh|sftp)://",
    "mail address": r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
    "key material": r"-----BEGIN [A-Z ]+KEY-----|(?:gh[pousr]_|github_pat_|sk-)[\w-]{16,}",
    "literal assignment": r"(?i)\b(?:password|api_key|token|secret)\s*[:=]\s*\S+",
    "embedded document": r"\\(?:documentclass|bibliography|begin\{document\}|includegraphics)",
    "external metadata": r"(?i)\b(?:doi|manuscript|submission|affiliation|funding|acknowledgements)\b",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inspect(name, data):
    if len(data) > 200_000 or b"\x00" in data:
        raise SystemExit(f"{name} is oversized or binary")
    text = data.decode("utf-8")
    if name == "tools/check_release.py":
        # Exclude the regular expressions, but still inspect executable code.
        text = re.sub(r"(?ms)^RULES = \{\n.*?^\}\n", "", text, count=1)
    for reason, pattern in RULES.items():
        if re.search(pattern, text):
            raise SystemExit(f"{name} contains a possible {reason}")


def check_export():
    names = set()
    for p in ROOT.rglob("*"):
        name = p.relative_to(ROOT).as_posix()
        if p.is_symlink():
            raise SystemExit("symbolic link in export")
        if p.is_file():
            if name not in ALLOW:
                raise SystemExit(f"unexpected file {name}")
            names.add(name)
            inspect(name, p.read_bytes())
    return names


def check_git(history):
    if history and git("rev-parse", "--is-shallow-repository").strip() == b"true":
        raise SystemExit("full history required")
    commits = git("rev-list", "--all", "HEAD").splitlines() if history else [b"HEAD"]
    seen = set()
    current = set()
    for ref in dict.fromkeys([b"HEAD", *commits]):
        rev = ref.decode("ascii")
        inspect("commit message", git("show", "-s", "--format=%B", rev))
        for entry in git("ls-tree", "-rz", rev).split(b"\0"):
            if not entry:
                continue
            attrs, raw_name = entry.split(b"\t", 1)
            mode, kind, oid = attrs.split()
            name = raw_name.decode("utf-8")
            if name not in ALLOW or mode not in (b"100644", b"100755") or kind != b"blob":
                raise SystemExit(f"unexpected entry {name}")
            if rev == "HEAD":
                current.add(name)
            if (name, oid) not in seen:
                inspect(name, git("cat-file", "blob", oid.decode("ascii")))
                seen.add((name, oid))
    print(f"Checked {len(commits)} commits and {len(seen)} file versions")
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if (ROOT / ".git").exists():
        names = check_git(args.history)
    elif args.history:
        parser.error("history requires a Git checkout")
    else:
        names = check_export()
    if names != ALLOW:
        raise SystemExit(f"missing files {sorted(ALLOW - names)}")
    print(f"Checked {len(names)} files")


if __name__ == "__main__":
    main()
