"""Compare repeated HTTP solves with optional NPZ references. No filenames in the output."""
import argparse
from contextlib import nullcontext
from io import BytesIO
from itertools import combinations, product
import json
import os
from pathlib import Path
import time

import numpy as np

from nedo_api.access import Settings
from scripts.smoke import Client, temporary_server


def arrays(source):
    with np.load(source, allow_pickle=False) as data:
        result = {name: data[name] for name in ("positions", "midpoints") if name in data}
    if "positions" not in result or any(x.dtype.kind != "f" or x.ndim != 3 or x.shape[-1] != 3
                                       or not np.isfinite(x).all() for x in result.values()):
        raise ValueError("Expected finite floating point result arrays")
    return result


def compare(pairs):
    stats = {}
    for left, right in pairs:
        if left.keys() != right.keys():
            raise ValueError("Use the same half-frame setting for all samples")
        for key, x in left.items():
            y = right[key]
            if x.shape != y.shape:
                raise ValueError("Different topology or frame count")
            delta = (x.astype(np.float64) - y) * 1000
            row = stats.setdefault(key, dict(squares=0.0, count=0, peaks=[]))
            row["squares"] += float(np.square(delta).sum())
            row["count"] += delta.size
            row["peaks"].append(float(np.abs(delta).max()))
    return {
        k: dict(pairs=len(v["peaks"]), coordinate_rmse_mm=(v["squares"] / v["count"])**.5,
                median_pair_max_abs_mm=float(np.median(v["peaks"])), max_abs_mm=max(v["peaks"]))
        for k, v in stats.items()
    }


def measure(client, payload, half, repetitions, references):
    info = client.request("GET", "/v1/info")
    outputs = []
    runs = []
    for _ in range(repetitions):
        started = time.monotonic()
        job = client.request("POST", "/v1/jobs", payload, {"X-NeDO-Half-Frame": str(int(half))}, expect=202)
        try:
            state = client.wait(job, timeout=1800)
            binary = client.request("GET", job["result_url"])
            outputs.append(arrays(BytesIO(binary)))
            runs.append(dict(network_calls=state["network_calls"],
                             elapsed_seconds=round(time.monotonic() - started, 4)))
        finally:
            client.request("DELETE", job["status_url"])
    return dict(accelerator=info["accelerator"], checkpoint=info["checkpoint"], sha256=info["sha256"],
                positions_shape=list(outputs[0]["positions"].shape), half_frames=half, runs=runs,
                within_service=compare(combinations(outputs, 2)),
                within_references=compare(combinations(references, 2)),
                service_vs_references=compare(product(outputs, references)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--reference", type=Path, action="append", default=[], help="Repeat for multiple baselines")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--half", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Start a temporary local service")
    p.add_argument("--url", default="http://127.0.0.1:19118")
    p.add_argument("--output", type=Path, help="Create a new JSON file without overwriting an existing result")
    args = p.parse_args()
    if args.repeat < 1:
        p.error("Provide at least one repetition")
    if args.self_test:
        from nedo_api.__main__ import server
        target = temporary_server(server(Settings(backend=os.getenv("NEDO_BACKEND", "auto"))))
        token = ""
    else:
        target = nullcontext(args.url)
        token = Settings.from_env().token
    references = [arrays(path) for path in args.reference]
    with target as url:
        result = measure(Client(url, token), args.input.read_bytes(), args.half, args.repeat, references)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")


if __name__ == "__main__":
    main()
