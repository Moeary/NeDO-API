"""Check array and output sizes before allocating tensors or accepting a job."""
import math
import re
import zipfile

import numpy as np

MAX_BYTES = 512 * 1024**2
MAX_ITERATIONS = 200


def validate(path, half):
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 100 or sum(x.file_size for x in entries) > MAX_BYTES:
            raise ValueError("Input expands past the NPZ budget")
        for entry in entries:
            if (not re.fullmatch(r"[a-z_0-9]+\.npy", entry.filename)
                    or entry.filename in shapes or entry.flag_bits & 1
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                raise ValueError("Invalid or duplicate NPZ member")
            with archive.open(entry) as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise ValueError("Expected standard NPY v1 members")
                shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                if (dtype.kind not in "biuf" or len(shape) > 4
                        or any(d < 0 or d > 5_000_000 for d in shape)
                        or math.prod(shape) * dtype.itemsize != entry.file_size - f.tell()):
                    raise ValueError("Invalid primitive NPZ array")
                shapes[entry.filename] = shape

    vertices, axes = shapes["rest.npy"]
    frames, body_vertices, body_axes = shapes["body_positions.npy"]
    if (axes != 3 or body_axes != 3 or shapes["positions.npy"] != (vertices, 3)
            or shapes["faces.npy"][1:] != (3,) or not shapes["faces.npy"][0]
            or shapes["body_faces.npy"][1:] != (3,)
            or (body_vertices and not shapes["body_faces.npy"][0])
            or shapes["stitches.npy"][1:] != (2,)):
        raise ValueError("Invalid cloth, collider or stitch shapes")
    if not (2 <= frames <= 10_000 and 3 <= vertices <= 200_000):
        raise ValueError("Expected 2..10000 frames and 3..200000 cloth vertices")
    if vertices * frames * 12 * (2 if half else 1) > MAX_BYTES - 4096:
        raise ValueError("Output would exceed the NPZ limit")
    with np.load(path, allow_pickle=False) as z:
        for key, limit in (("substeps", 120), ("iterations", MAX_ITERATIONS), ("fps", np.inf)):
            if math.prod(shapes[key + ".npy"]) != 1:
                raise ValueError("Expected a scalar")
            number = z[key].item()
            if not (np.isfinite(number) and 0 < number <= limit):
                raise ValueError("Invalid simulation budget")
            if key != "fps" and number != int(number):
                raise ValueError("Expected integer counts")
    return frames
