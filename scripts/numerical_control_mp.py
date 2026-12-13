"""Private precision checks on unaccepted diagnostic controls. Never upgrade their status."""

import json
import sys

from numerical_inputs import SITES, Q
from numerical_local import local

if __name__ == "__main__":
    path = Q / "controls" / sys.argv[1] / "try_00"
    info = path / "margins.json"
    if not info.exists():
        info.write_text(json.dumps(dict(review_indices=SITES), indent=2) + "\n")
    local(path)
