# Copyright 2026 Scott Friedman
# SPDX-License-Identifier: Apache-2.0
"""
Build the runner tarball for the trn2 host and print its sha256 (issue #34).

    python examples/nki/make_tarball.py OUT_DIR [--upload s3://bucket/oe/dist/]

The tarball unpacks to ``oe-runner/`` with ``oe_runner.py``, ``eval_worker.py``, ``problems/`` and
``smoke/``. On the host::

    tar xzf oe-runner.tar.gz -C /home/ubuntu/agent-oe && cd /home/ubuntu/agent-oe/oe-runner
    python3 oe_runner.py setup && python3 oe_runner.py smoke --core K
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["oe_runner.py", "eval_worker.py", "guard.py", "problems", "smoke", "wheels"]


def build(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "oe-runner.tar.gz"

    def clean(ti):
        return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti

    with tarfile.open(out, "w:gz") as t:
        for f in FILES:
            t.add(HERE / "runner" / f, arcname=f"oe-runner/{f}", filter=clean)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--upload", help="S3 prefix to copy the tarball and its .sha256 to")
    a = p.parse_args()
    out = build(Path(a.out_dir))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / (out.name + ".sha256")).write_text(f"{sha}  {out.name}\n")
    print(out, sha)
    if a.upload:
        for f in (out, out.parent / (out.name + ".sha256")):
            subprocess.run(["aws", "s3", "cp", "--quiet", "--region", "ap-southeast-4", str(f),
                            a.upload.rstrip("/") + "/" + f.name], check=True)
        print("uploaded to", a.upload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
