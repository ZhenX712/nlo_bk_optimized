"""Additional diagnostic veto. The formal gate must still pass independently."""

import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

from adjacent_spectrum import verdict
from numerical_mp import calculate


def classify(data, den):
    with localcontext() as ctx:
        ctx.prec = 95
        ref = Decimal(data[-1])
        error = 4 * max(abs(Decimal(x) - ref) for x in data)
        return dict(
            delta=str(ref),
            error=str(error),
            signed=str(ref / Decimal(den) + Decimal(".0001")),
            status=verdict(float(ref), float(error), float(den)),
        )


def local(path):
    out = path / "precision"
    out.mkdir(exist_ok=True)
    pairs = json.loads((path / "margins.json").read_text())["review_indices"]
    refs = []
    for order, bits in [(24, 128), (40, 128), (40, 256)]:
        calculate({"proposal": path}, out, order, bits, pairs, 14)
        refs.append(json.loads((out / f"mp_{order}_{bits}.json").read_text())["data"])
    result = {}
    for j in map(str, pairs):
        result[j] = classify(
            [x[j]["states"]["proposal"]["delta"] for x in refs], refs[-1][j]["den"]
        )
    (out / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    local(Path(sys.argv[1]))
