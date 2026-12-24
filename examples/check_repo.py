#!/usr/bin/env python3
"""Checks that need no data, weights or packages (standard library and bash only):

  syntax      every .py file parses, every shell file passes `bash -n`, every .json file loads
  manifests   every weights/*.sha256 is well formed: <bytes> <sha256> <relative path>, no path listed twice
  code        the submission code is byte-identical to submission_code.sha256 (checked with tools/verify_manifest.py)
  links       every relative link in the Markdown files points to a file in the repository
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "examples" / "submission_code.sha256"
CODE = ["ch1", "ch2", "src", "env", "weights", "splits", "tools", "env.sh"]
SHELL = {".sh", ".inc", ".sbatch"}


def tracked(*where):
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", *where], capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def syntax(files):
    bad, n = [], 0
    for rel in files:
        p = ROOT / rel
        try:
            if p.suffix == ".py":
                ast.parse(p.read_text(encoding="utf-8"), rel)
            elif p.suffix == ".json":
                json.loads(p.read_text(encoding="utf-8"))
            elif p.suffix in SHELL:
                r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
                if r.returncode:
                    raise ValueError(r.stderr.strip())
            else:
                continue
            n += 1
        except (SyntaxError, ValueError) as e:
            bad.append(f"{rel}: {e}")
    return n, bad


def manifests():
    bad, n = [], 0
    for m in sorted((ROOT / "weights").glob("*.sha256")):
        seen = set()
        for k, line in enumerate(m.read_text().splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            f = re.fullmatch(r"(\d+)\s+([0-9a-f]{64})\s+(\S.*)", line)
            if not f or f[3].startswith("/") or ".." in Path(f[3]).parts or f[3] in seen:
                bad.append(f"{m.name}:{k}: {line[:100]}")
                continue
            seen.add(f[3])
            n += 1
    return n, bad


def code():
    listed = {line.split(None, 2)[2] for line in MANIFEST.read_text().splitlines()}
    bad = [f"not listed: {p}" for p in tracked(*CODE) if p not in listed]
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "verify_manifest.py"), str(MANIFEST), str(ROOT)], capture_output=True, text=True)
    if r.returncode:
        bad += r.stdout.splitlines()
    return len(listed), bad


def links(files):
    bad, n = [], 0
    for rel in (f for f in files if f.endswith(".md")):
        text = re.sub(r"(?s)```.*?```", "", (ROOT / rel).read_text(encoding="utf-8"))
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z]+:|#", target):
                continue
            n += 1
            if not ((ROOT / rel).parent / target.split("#")[0]).exists():
                bad.append(f"{rel}: {target}")
    return n, bad


def main():
    files = tracked()
    failed = False
    for name, (n, bad) in (("syntax", syntax(files)), ("manifests", manifests()), ("code", code()), ("links", links(files))):
        print(f"{name}: {n} checked, {len(bad)} bad")
        for b in bad:
            print("  ", b)
        failed |= bool(bad)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
