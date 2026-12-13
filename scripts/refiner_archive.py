"""Seal step 41 before using it as a source in the spectral-refiner experiments."""

import shutil

from physical_amplitude import ROOT, atomic_json, digest, read

Q = ROOT / "results/spectral_refiner"
PREV = ROOT / "results/numerical_margin_restoration"
SOURCE = ROOT / read(PREV / "branches/main/accepted/step_41.json")["source"]


def seal():
    Q.mkdir(exist_ok=True)
    dest = Q / "regression41"
    if not dest.exists():
        tmp = Q / ".sealing41"
        tmp.mkdir(exist_ok=False)
        for path, sha in read(SOURCE / "checkpoint.json")["sha256"].items():
            assert digest(ROOT / path) == sha
        shutil.copytree(SOURCE, tmp / "short")
        for seed in (7, 59):
            path = PREV / f"long_rapidity_validation/step_41_seed{seed}"
            shutil.copytree(path, tmp / path.name)
            shutil.copy2(path.with_suffix(".json"), tmp / (path.name + ".json"))
        atomic_json(
            tmp / "manifest.json",
            dict(
                commit="22bc6a41892490a3865418da07086e13a481599c",
                source=str(SOURCE.relative_to(ROOT)),
                flags=dict(
                    formal_window=True,
                    full_positive=False,
                    full_strict=False,
                    HERA_refit=False,
                    gradient_gate=False,
                ),
                sha256={
                    str(f.relative_to(tmp)): digest(f)
                    for f in sorted(tmp.rglob("*"))
                    if f.is_file()
                },
            ),
        )
        tmp.rename(dest)
    assert all(digest(dest / p) == sha for p, sha in read(dest / "manifest.json")["sha256"].items())
    print(
        "sealed41",
        len(read(dest / "manifest.json")["sha256"]),
        digest(dest / "manifest.json"),
        flush=True,
    )


if __name__ == "__main__":
    seal()
