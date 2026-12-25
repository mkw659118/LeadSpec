"""Build the upload archive from a reviewed allowlist. Never include previous runs."""
from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT/"exp"/"leadspec_paper"
OUTPUT = ROOT/"output"/"LeadSpec_server.zip"
INPUTS = ("datasets/LeadSpecReplay/abilene.csv", "datasets/LeadSpecReplay/geant.csv",
          "datasets/LeadSpecPaper/abilene_later.npz")


def package():
    files = {"run_train.py", "run_all.sh", "requirements_server.txt", "README_server.md",
             "tests/verify_paper_results.py", "script/package_leadspec_paper.py",
             "exp/leadspec_paper/dependencies.txt", *INPUTS}
    files.update((PAPER/"dependencies.txt").read_text(encoding="utf-8").splitlines())
    files.update(p.relative_to(ROOT).as_posix() for p in PAPER.glob("*.py"))
    for f in files:
        path = (ROOT/f).resolve(strict=True)
        if path.relative_to(ROOT).as_posix() != f or (f not in INPUTS and path.suffix not in (".py", ".md", ".txt", ".sh")):
            raise ValueError(f"Unexpected file {f}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            data = (ROOT/name).read_bytes()
            if name.endswith((".py", ".sh", ".md", ".txt")):
                data = data.replace(b"\r\n", b"\n")
            if name.endswith(".py"):
                compile(data, name, "exec")
            info = zipfile.ZipInfo("LeadSpec_server/"+name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        for package in ("exp", "utils", "modules", "configs", "data_provider"):
            z.writestr("LeadSpec_server/"+package+"/__init__.py", b"")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt zip")
        print(len(z.namelist()), "files; data inputs:", INPUTS)
    tmp.replace(OUTPUT)
    print(OUTPUT, OUTPUT.stat().st_size, "sha256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
