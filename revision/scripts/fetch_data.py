"""Download and verify the graph files used by the Julia benchmarks."""

import argparse
import csv
import gzip
import hashlib
import http.client
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zlib

from rebuild_extra_graphs import EXTRA_KEYS, edge_payload


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "sources.tsv"
CHUNK_SIZE = 1 << 20
DATA_ERRORS = (
    OSError, EOFError, ValueError, tarfile.TarError, zlib.error, http.client.HTTPException,
)


def verify_hash(stream, expected, label):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
        digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"{label} has SHA-256 {actual} (expected {expected})")


def verify_payload(path, dataset):
    with gzip.open(path, "rb") as stream:
        verify_hash(stream, dataset["payload_sha256"], f"{path} uncompressed payload")


def verify_existing(path, dataset):
    try:
        verify_payload(path, dataset)
    except DATA_ERRORS as error:
        raise ValueError(
            f"Existing file {path} failed verification. Move it before retrying. {error}"
        ) from error


def package_member(archive, member_name, destination):
    with tarfile.open(archive, "r:bz2") as data:
        try:
            member = data.getmember(member_name)
        except KeyError as error:
            raise ValueError(f"Archive is missing {member_name}") from error
        if not member.isfile():
            raise ValueError(f"Archive member {member_name} must be a regular file")
        with data.extractfile(member) as source, destination.open("wb") as target:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=target, mtime=0, compresslevel=9
            ) as output:
                shutil.copyfileobj(source, output, length=CHUNK_SIZE)


def fetch_dataset(data_dir, destination, dataset):
    with tempfile.TemporaryDirectory(prefix=f".{dataset['key']}-", dir=data_dir) as work:
        raw = Path(work) / "download"
        request = urllib.request.Request(
            dataset["source_url"], headers={"User-Agent": "CompJ-revision-data/1.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as source, raw.open("wb") as target:
            shutil.copyfileobj(source, target, length=CHUNK_SIZE)
        with raw.open("rb") as source:
            verify_hash(source, dataset["source_sha256"], dataset["source_url"])

        staged = raw
        if dataset["source_member"]:
            staged = Path(work) / "edges.txt.gz"
            if dataset["key"] in EXTRA_KEYS:
                payload = edge_payload(raw.read_bytes(), dataset)
                with staged.open("wb") as target:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as output:
                        output.write(payload)
            else:
                package_member(raw, dataset["source_member"], staged)
        verify_payload(staged, dataset)

        # Publish only a complete file and do not clobber a concurrent download.
        try:
            os.link(staged, destination)
        except FileExistsError:
            verify_existing(destination, dataset)
            return "Verified"
    return "Downloaded and verified"


def main(argv=None):
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        datasets = {row["key"]: row for row in csv.DictReader(stream, delimiter="\t")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="directory for the benchmark .txt.gz files")
    parser.add_argument(
        "--verify-only", action="store_true", help="check existing files without downloading or writing"
    )
    parser.add_argument(
        "--dataset", action="append", nargs="+", choices=datasets, metavar="KEY",
        help="process only these dataset keys (repeatable). Available keys are " + ", ".join(datasets),
    )
    args = parser.parse_args(argv)
    selected = datasets if args.dataset is None else dict.fromkeys(
        key for group in args.dataset for key in group
    )

    try:
        if not args.verify_only:
            args.data_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1

    failures = 0
    for key in selected:
        dataset = datasets[key]
        destination = args.data_dir / dataset["filename"]
        try:
            if destination.exists() or destination.is_symlink():
                verify_existing(destination, dataset)
                action = "Verified"
            elif args.verify_only:
                raise FileNotFoundError(f"Missing file {destination}")
            else:
                action = fetch_dataset(args.data_dir, destination, dataset)
            print(f"{action} {destination} ({dataset['raw_n']} vertices, {dataset['raw_m']} raw edges)")
        except DATA_ERRORS as error:
            print(f"{key}: {error}", file=sys.stderr)
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
