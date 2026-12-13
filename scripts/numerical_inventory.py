"""Collect the complete long-window audit, step-36 binding sites and file hashes."""

import hashlib

import numpy as np
from numerical_analysis import write
from numerical_archive import ARCHIVE, Q
from numerical_search import MAIN
from physical_amplitude import read, rel
from verify_numerical_margin import chain


def trajectories():
    rows = []
    end = chain()[-1]["index"]
    for seed in (7, 59):
        files = [
            ARCHIVE / f"selected_36_seed{seed}",
            *(
                Q / "long_rapidity_validation" / f"{name}_seed{seed}"
                for name in ("independent399", f"step_{end}")
            ),
        ]
        for folder in files:
            data = read(folder / "audit.json")
            for method in ("Gauss24", "Gauss40"):
                result = data[method]
                assert len(result["rows"]) == 51
                for x in result["rows"]:
                    item = dict(
                        label=folder.name,
                        seed=seed,
                        method=method,
                        formal_window_pass=result["formal_pass_observed"],
                        all_positive=result["all_positive"],
                        all_strict=result["all_strict"],
                    )
                    item.update({k: v for k, v in x.items() if k != "intervals"})
                    rows.append(item)
    write("long_slices.csv", rows)


def binding():
    file = MAIN / "step_37/try_00/initial_residuals.npz"
    item = np.load(file)
    data = np.load(ARCHIVE / "step36.npz")
    rows = []
    for name in [
        "Y0_positive",
        "Y0_strict_decrease",
        "initial_N_nondecreasing",
        "gamma_lower",
        "gamma_cap",
        "gamma_nonincreasing",
        "small_r_gamma",
    ]:
        values = item[name]
        indices = set(np.argsort(-values)[:8])
        if name == "Y0_strict_decrease":
            indices.update(np.flatnonzero(values >= -np.maximum(2 * item["reserve"], 1.0e-5)))
        elif name in ("gamma_nonincreasing", "gamma_lower"):
            indices.update(np.flatnonzero(values >= -1.0e-8))
        elif name == "initial_N_nondecreasing":
            indices.update(np.flatnonzero(values >= -1.0e-12))
        for i in sorted(indices):
            if name.startswith("Y0"):
                x = data["k"][i]
            elif name == "initial_N_nondecreasing":
                x = data["r"][i]
            elif name == "small_r_gamma":
                x = read(ARCHIVE / "input_provenance.json")["formal_config"]["physics"][
                    "small_r_max"
                ]
            else:
                x = np.exp(item["gamma_log_r"][i])
            rows.append(
                dict(family=name, index=i, coordinate=x, signed=values[i], slack=-values[i])
            )
    write("step36_near_active.csv", rows)


def inventory():
    git = []
    local = []
    for p in sorted(Q.rglob("*")):
        if not p.is_file() or p.suffix == ".md" or p.name.startswith("SHA256SUMS"):
            continue
        with p.open("rb") as stream:
            h = hashlib.file_digest(stream, "sha256").hexdigest()
        record = f"{h}  {rel(p)}\n"
        (local if p.suffix == ".pt" else git).append(record)
    (Q / "SHA256SUMS").write_text("".join(git))
    (Q / "SHA256SUMS.local").write_text("".join(local))
    print("portable", len(git), "local", len(local))


if __name__ == "__main__":
    trajectories()
    binding()
    inventory()
