"""Second-pass local MPFR diagnostics prompted by Filon and curvature screens."""

import json

from adjacent_spectrum import factors, gauss_adjacent
from numerical_inputs import D, inputs, sources
from numerical_mp import calculate, quadrature

EXTRA = (5669, 5758, 6354, 7219, 7596, 7842, 7843)


if __name__ == "__main__":
    out = D / "extended"
    out.mkdir(exist_ok=True)
    for order, bits in [(24, 80), (40, 128), (40, 80), (24, 128), (40, 256), (24, 256), (64, 256)]:
        calculate(sources(), out, order, bits, EXTRA, 14, diagnose=bits == 128)
    r, k, n = inputs()
    for order in (24, 40):
        f = factors(quadrature, r, n, k[-1], order)
        data = {
            name: {j: gauss_adjacent(f, k, j, i) for j in EXTRA} for i, name in enumerate(sources())
        }
        (out / f"screen_{order}.json").write_text(json.dumps(dict(details=data), indent=2) + "\n")
