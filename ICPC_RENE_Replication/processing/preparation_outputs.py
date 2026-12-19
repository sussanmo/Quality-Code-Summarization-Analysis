"""Save preparation outputs without silently replacing existing files."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def save_or_verify(outputs):
    """Write missing files; reuse existing identical outputs; reject differences."""
    for path, content in outputs.items():
        path = Path(path)
        if not path.exists():
            continue
        previous = path.read_bytes()
        if path.suffix.lower() == ".png":
            with Image.open(BytesIO(previous)) as old, Image.open(BytesIO(content)) as new:
                matches = np.array_equal(np.asarray(old.convert("RGBA")), np.asarray(new.convert("RGBA")))
        else:
            matches = previous == content
        if not matches:
            raise FileExistsError(
                f"Existing output differs from the reconstructed output: {path}. "
                "It was not overwritten; review the difference or choose a separate output location."
            )
    for path, content in outputs.items():
        path = Path(path)
        if path.exists():
            print(f"Verified existing output: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                file.write(content)
            print(f"Created output: {path}")
