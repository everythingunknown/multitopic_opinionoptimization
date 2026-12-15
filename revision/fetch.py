import gzip
import hashlib
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

SOURCES = [
    ("p2p-Gnutella08.txt.gz", "https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz",
     "", "fecc14ef3c36ac13210bf9618cec773d7354ec9b033fe716a3af3fb815049499"),
    ("soc-Epinions1.txt.gz", "https://snap.stanford.edu/data/soc-Epinions1.txt.gz",
     "", "3e42b000e66cada74053ac7f8b24de291f9837264421dc2f3730b45cc58d17b1"),
    ("web-Stanford.txt.gz", "https://snap.stanford.edu/data/web-Stanford.txt.gz",
     "", "9d41477203ec369e7671a867c9ecd90cc663355e233b01dbd4666a1bc8defba6"),
    ("google-modern.txt.gz", "https://konect.unamur.be/files/download.tsv.ego-gplus.tar.bz2",
     "ego-gplus/out.ego-gplus", "2f4d400826994fc9ba0d96d76949bea3a0ef5d6d9dd8df76f31a13a7df457304"),
    ("munmun_twitter_social.txt.gz", "https://konect.unamur.be/files/download.tsv.munmun_twitter_social.tar.bz2",
     "munmun_twitter_social/out.munmun_twitter_social", "b152b5b95fb7bfef8bb3798a99e5387067e243728036740773c3a1e5ac3d72e5"),
    ("soc-pokec-relationships.txt.gz", "https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz",
     "", "8edee20f3d56d31f0e2075528a2e6987e4a3e5445e8726b767e0a93ecc50a4a2"),
    ("cit-Patents.txt.gz", "https://snap.stanford.edu/data/cit-Patents.txt.gz",
     "", "d2a11214ec084e3767f147e8736fc9f723aea5f1b067632007d5206cf54c8529"),
    ("librec-filmtrust-trust.txt.gz", "https://konect.unamur.be/files/download.tsv.librec-filmtrust-trust.tar.bz2",
     "librec-filmtrust-trust/out.librec-filmtrust-trust", "a3bb239f6496eb214b51f9761c5efe042672237e4df415aff3ba5a58346a9f8c"),
    ("moreno_health.txt.gz", "https://konect.unamur.be/files/download.tsv.moreno_health.tar.bz2",
     "moreno_health/out.moreno_health_health", "5d892c0217eeb52f82e40df68646d5ff0812cb79ca0af6f09dc3bd8134a112b6"),
    ("ego-twitter.txt.gz", "https://konect.unamur.be/files/download.tsv.ego-twitter.tar.bz2",
     "ego-twitter/out.ego-twitter", "4bbd1d469ebda266372a193bec98ec8ce6917e5aca3b892ce1deedf4ad915531"),
]

def download(directory, filename, url, member, digest):
    target = directory / filename
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        archive = Path(tmp) / "download"
        with urlopen(url, timeout=90) as stream, archive.open("wb") as out:
            shutil.copyfileobj(stream, out)
        path = archive
        if member:
            path = Path(tmp) / filename
            with tarfile.open(archive, "r:bz2") as tar, gzip.open(path, "wb") as out:
                with tar.extractfile(member) as src:
                    if filename in {"librec-filmtrust-trust.txt.gz", "moreno_health.txt.gz", "ego-twitter.txt.gz"}:
                        for line in src:
                            line = line.strip()
                            if line and not line.startswith((b"#", b"%")):
                                u, v = map(int, line.split()[:2])
                                out.write(f"{u}\t{v}\n".encode())
                    else:
                        shutil.copyfileobj(src, out)
        with gzip.open(path, "rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(filename)
        path.rename(target)

if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        download(directory, *source)
