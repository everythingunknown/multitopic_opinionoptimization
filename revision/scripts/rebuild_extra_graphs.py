"""Rebuild or verify the three two-column KONECT inputs for the unified rerun."""

import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import urllib.request


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "sources.tsv"
EXTRA_KEYS = ("filmtrust", "adolescenthealth", "twitterlists")


def verify_hash(data, expected, label):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} has SHA-256 {actual}, expected {expected}")


def read_archive(row, archives_dir):
    slug = row["filename"].removesuffix(".txt.gz")
    cached = archives_dir / f"{slug}.konect.tar.bz2"
    if cached.is_file():
        return cached.read_bytes()
    request = urllib.request.Request(
        row["source_url"], headers={"User-Agent": "CompJ-revision-data/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def edge_payload(archive_bytes, row):
    verify_hash(archive_bytes, row["source_sha256"], row["key"] + " archive")
    edges = []
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:bz2") as archive:
        member = archive.getmember(row["source_member"])
        if not member.isfile():
            raise ValueError(f"{member.name} is not a regular file")
        with archive.extractfile(member) as source:
            for line in source:
                line = line.strip()
                if line and not line.startswith((b"#", b"%")):
                    u, v = map(int, line.split()[:2])
                    edges.append((u, v))

    n, m = int(row["raw_n"]), int(row["raw_m"])
    nodes = {vertex for edge in edges for vertex in edge}
    if (
        nodes != set(range(1, n + 1))
        or len(edges) != m
        or len(set(edges)) != m
        or any(u == v for u, v in edges)
    ):
        raise ValueError(f"{row['key']} does not match the manifest's simple 1-based graph")

    payload = "".join(f"{u}\t{v}\n" for u, v in edges).encode("ascii")
    verify_hash(payload, row["payload_sha256"], row["key"] + " edge payload")
    return payload


def rebuild(row, output_dir, archives_dir):
    target = output_dir / row["filename"]
    if not target.exists():
        payload = edge_payload(read_archive(row, archives_dir), row)
        with tempfile.TemporaryDirectory(dir=output_dir) as work:
            staged = Path(work) / row["filename"]
            with staged.open("wb") as file:
                with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as zipped:
                    zipped.write(payload)
            try:
                os.link(staged, target)
            except FileExistsError:
                pass
    with gzip.open(target, "rb") as source:
        verify_hash(source.read(), row["payload_sha256"], str(target))
    print(f"Verified {target} ({row['raw_n']} vertices, {row['raw_m']} directed edges)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--archives-dir", type=Path,
        help="directory with the original .konect.tar.bz2 files (defaults to output_dir)",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = args.archives_dir or args.output_dir
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = {row["key"]: row for row in csv.DictReader(stream, delimiter="\t")}
    for key in EXTRA_KEYS:
        rebuild(rows[key], args.output_dir, archives_dir)


if __name__ == "__main__":
    main()
