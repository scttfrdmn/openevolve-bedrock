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
import sys
import urllib.parse
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["oe_runner.py", "eval_worker.py", "guard.py", "problems", "smoke", "wheels"]


NRTPY_VERSION = "2.35.33+d2725ccb"         # matches SDK 2.33.1's runtime-lib 2.35.33
NRTPY_SHA256 = "d94a22ce88b07325188a365203fa7020b43bb0baaa79906ca0b2ea9b866007be"


def fetch_nrtpy(dest: Path) -> None:
    """Download AWS's nrtpy wheel for the box (Python 3.12, x86_64) from AWS's own index and check
    it against a pinned sha256 (the index publishes none).

    The AWS Neuron Software License is non-transferable, so the wheel is fetched at build
    time for our own account's use and is never committed to this repository."""
    import hashlib
    import urllib.request
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.glob("nrtpy-*cp312*.whl")):
        return
    name = f"nrtpy-{NRTPY_VERSION}-cp312-cp312-linux_x86_64.whl"
    url = "https://pip.repos.neuron.amazonaws.com/nrtpy/" + urllib.parse.quote(name)
    data = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != NRTPY_SHA256:     # the index publishes no hashes: pinned here
        raise RuntimeError(f"{name}: sha256 does not match the pinned {NRTPY_SHA256}")
    (dest / name).write_bytes(data)


def build(out_dir: Path, with_nrtpy: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if with_nrtpy:
        fetch_nrtpy(HERE / "runner" / "wheels")
    out = out_dir / "oe-runner.tar.gz"

    def clean(ti):
        return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti

    with tarfile.open(out, "w:gz") as t:
        for f in FILES:
            if (HERE / "runner" / f).exists():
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
