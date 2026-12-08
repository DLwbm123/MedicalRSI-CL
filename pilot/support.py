import hashlib
import json
import os
import time
from pathlib import Path


def seed(*parts):
    raw = json.dumps([20261207, *parts], ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def solver_seed(bench, job):
    uid = bench + "/" + job["sample_id"]
    if job["job"].startswith("frozen|"):
        return seed(uid, job.get("retry", 0))
    return seed(os.environ["STAGE"], os.environ["ROUND"], "solver", bench, uid, job["job"])


def candidate_seed(key, slot, path):
    return seed(os.environ["STAGE"], os.environ["ROUND"], "improver", *key, Path(path).name, slot)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def ledger(event, **fields):
    image = Path("../pilot.volume").stat()
    entry = {"event": event, "unix": time.time(), "pilot_allocated_image_bytes": image.st_blocks * 512, **fields}
    with open("resource_ledger.jsonl", "a") as f:
        print(json.dumps(entry), file=f)

