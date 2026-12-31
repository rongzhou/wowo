"""Builds the byte-level Python corpus of the paper: data/train.bin (4.0 GB) and data/val.bin (20 MB).

Source: codeparrot/codeparrot-clean-train (the first 4 of its 53 shards) and codeparrot/codeparrot-clean-valid on
the Hugging Face Hub: Python files from GitHub, exact duplicates removed, filtered by the dataset's authors. About
1.1 GB is downloaded (needs `pip install huggingface_hub`).

Format: each file UTF-8 encoded and followed by one 0x00 byte (the document separator), uint8, concatenated in the
order of the shards; files that contain 0x00, are empty or are over 1 MiB are skipped; the train file stops before
the file that would pass 4e9 bytes, the validation file before 20e6. Validation files whose SHA-1 occurs among the
train files used are dropped. The result is checked against the SHA-256 of the paper's files.

  python prepare_data.py                 into ./data (or $WOWO_DATA)
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

TRAIN_REPO, VALID_REPO = "codeparrot/codeparrot-clean-train", "codeparrot/codeparrot-clean-valid"
SEP = b"\x00"
SHA256 = {"train.bin": "6bd8ec8b763638d71e2ccba1087b65fcaddbf49a22364cd5aa444ec68001a51d",
          "val.bin": "1fab676512283e5f2ba3e3cbe7a14d6c0adfe6edb37861df26920fceca7acdbc"}


def records(path):
    """The records of one shard (JSON lines, or one JSON array)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.readline()
        try:
            yield json.loads(first)
            for line in f:
                if line.strip():
                    yield json.loads(line)
        except json.JSONDecodeError:
            f.seek(0)
            yield from json.load(f)


def shards(repo, n):
    from huggingface_hub import HfApi
    names = sorted(p for p in HfApi().list_repo_files(repo, repo_type="dataset") if p.endswith(".json.gz"))
    return names[:n] if n else names


def download(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset")


def encode(rec, seen=None, skip=None, max_file=1 << 20):
    b = rec["content"].encode("utf-8", errors="replace")
    if SEP in b or not b.strip() or len(b) > max_file:
        return None
    h = hashlib.sha1(b).hexdigest()
    if skip is not None and h in skip:
        return None
    if seen is not None:
        seen.add(h)
    return b


def write(docs, path, max_bytes):
    """Documents with separators into path, stopping before max_bytes. Returns (bytes, files)."""
    n_bytes = n_files = 0
    with open(path, "wb") as f:
        for b in docs:
            if n_bytes + len(b) + 1 > max_bytes:
                break
            f.write(b + SEP)
            n_bytes += len(b) + 1
            n_files += 1
    return n_bytes, n_files


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.environ.get("WOWO_DATA", str(Path(__file__).resolve().parent / "data")))
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--max_train_bytes", type=float, default=4e9)
    p.add_argument("--max_val_bytes", type=float, default=20e6)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    names = shards(TRAIN_REPO, a.shards)
    paths = [download(TRAIN_REPO, n) for n in names]
    train_docs = (b for pth in paths for b in (encode(r, seen) for r in records(pth)) if b)
    tb, tf = write(train_docs, out / "train.bin", a.max_train_bytes)
    vpath = download(VALID_REPO, shards(VALID_REPO, 1)[0])
    val_docs = (b for b in (encode(r, skip=seen) for r in records(vpath)) if b)
    vb, vf = write(val_docs, out / "val.bin", a.max_val_bytes)
    meta = dict(source=dict(train=TRAIN_REPO, train_shards=names, valid=VALID_REPO), train_bytes=tb, train_files=tf,
                val_bytes=vb, val_files=vf, separator=0, vocab=256)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    for name, want in SHA256.items():
        got = sha256(out / name)
        print(f"{name}: sha256 {'matches the paper' if got == want else 'DIFFERS from the paper: ' + got}")


if __name__ == "__main__":
    main()
