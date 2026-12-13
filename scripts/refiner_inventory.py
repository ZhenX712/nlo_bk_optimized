"""Hash all scientific artifacts, including local-only replay/mask checkpoints."""

import argparse
import subprocess
from collections import Counter

from physical_amplitude import ROOT, atomic_json, digest, read
from refiner_archive import Q

BASE = "22bc6a41892490a3865418da07086e13a481599c"
PROTECTED = [
    "src/nlo_torch/bk",
    "src/nlo_torch/numerics",
    "src/nlo_torch/dis",
    "src/nlo_torch/custom_kernels",
    "scripts/run_large_acceptance.py",
    "results/acceptance_summary.json",
]


def main(verify=False):
    path = Q / "ARTIFACT_MANIFEST.json"
    if verify:
        record = read(path)
        for file, entry in record["files"].items():
            assert digest(ROOT / file) == entry["sha256"], file
        for file, entry in record["code"].items():
            assert digest(ROOT / file) == entry, file
        print("MANIFEST_VERIFIED", len(record["files"]), flush=True)
        return
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", BASE, "--", *PROTECTED], cwd=ROOT, text=True
    )
    assert not changed, "Production/gate changed: " + changed
    files = {}
    sizes = Counter()
    for file in sorted(Q.rglob("*")):
        if (
            not file.is_file()
            or file == path
            or file.suffix == ".lock"
            or file.name == "prefetch_owner.json"
        ):
            continue
        size = file.stat().st_size
        sizes[file.suffix] += size
        files[str(file.relative_to(ROOT))] = dict(
            bytes=size, sha256=digest(file), local_only=file.suffix == ".pt"
        )
    sources = set(ROOT.glob("src/nlo_torch/spectral_refiner/*.py"))
    sources.update(ROOT.glob("scripts/refiner_*.py"))
    sources.update(
        ROOT / p
        for p in [
            "scripts/run_spectral_refiner.py",
            "scripts/verify_spectral_refiner.py",
            "scripts/diagnose_frozen_masks.py",
            "scripts/multi_rapidity.py",
            "scripts/physical_search.py",
            "scripts/restoration_long.py",
            "scripts/numerical_mp.py",
            "tests/test_spectral_refiner.py",
            "README.md",
            "CHANGES.md",
        ]
    )
    atomic_json(
        path,
        dict(
            base_commit=BASE,
            implementation_head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            production_and_gate_unchanged=PROTECTED,
            bytes_by_extension=dict(sizes),
            code={str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)},
            files=files,
            limitation=(
                "Local .pt files are required to replay; "
                "Git does not contain the large checkpoints."
            ),
        ),
    )
    print("MANIFEST_WRITTEN", len(files), sum(sizes.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
