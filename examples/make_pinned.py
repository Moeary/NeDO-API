"""Generate the public 10 x 10 grid fixture from scratch. Coordinates are in metres."""
from pathlib import Path

import numpy as np


def sample():
    side = 10
    line = np.linspace(-0.12, 0.12, side, dtype=np.float32)
    x, y = np.meshgrid(line, line)
    rest = np.stack((x, y, np.full_like(x, 0.30)), axis=-1).reshape(-1, 3)
    faces = []
    for row in range(side - 1):
        for col in range(side - 1):
            a = row * side + col
            faces.extend(((a, a+1, a+side+1), (a, a+side+1, a+side)))
    return dict(rest=rest, positions=rest.copy(), faces=np.array(faces, dtype=np.int32),
                pin_indices=np.arange(90, 100, dtype=np.int32),
                stitches=np.empty((0, 2), dtype=np.int32),
                fps=np.float32(24), substeps=np.int32(8), iterations=np.int32(8),
                body_positions=np.empty((4, 0, 3), dtype=np.float32),
                body_faces=np.empty((0, 3), dtype=np.int32))


if __name__ == "__main__":
    np.savez(Path(__file__).with_name("pinned.npz"), **sample())
