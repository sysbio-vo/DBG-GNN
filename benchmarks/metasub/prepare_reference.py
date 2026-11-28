"""Fetch and verify the pinned GRCh38 no-alt Bowtie 2 index for this benchmark."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

URL = "https://genome-idx.s3.amazonaws.com/bt/GRCh38_noalt_as.zip?versionId=vHeEcUDg0h0m516hdVdmJJrE6nUtzbZn"
SIZE = 3749245718
ETAG = "c00cd594108b9cee4019315af8e2ef79-447"
PREFIX = "GRCh38_noalt_as"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    dest = args.data / "reference"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / (PREFIX + ".zip")
    if not archive.exists() or archive.stat().st_size != SIZE:
        subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
                        "--output", str(archive), URL], check=True)
    with archive.open("rb") as f:
        chunks = []
        digest = hashlib.sha256()
        while block := f.read(8 * 1024 * 1024):
            chunks.append(hashlib.md5(block).digest())
            digest.update(block)
    etag = f"{hashlib.md5(b''.join(chunks)).hexdigest()}-{len(chunks)}"
    if archive.stat().st_size != SIZE or etag != ETAG:
        raise ValueError(f"Reference integrity check failed for {archive}. Expected {ETAG}, got {etag}")
    checksum_rows = [f"{digest.hexdigest()}  {archive.name}"]
    suffixes = (".1.bt2", ".2.bt2", ".3.bt2", ".4.bt2", ".rev.1.bt2", ".rev.2.bt2")
    with zipfile.ZipFile(archive) as z:
        members = [name for name in z.namelist() if name.endswith(".bt2")]
        names = {Path(name).name: name for name in members}
        expected = {PREFIX + suffix for suffix in suffixes}
        if set(names) != expected or len(members) != len(expected):
            raise ValueError(f"Unexpected Bowtie 2 index members: {members}")
        for name in sorted(expected):
            path = dest / name
            part = path.with_suffix(".bt2.part")
            with z.open(names[name]) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            part.replace(path)
            with path.open("rb") as f:
                checksum_rows.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}")
    (dest / "SHA256SUMS").write_text("\n".join(checksum_rows) + "\n")
    print(dest / PREFIX)


if __name__ == "__main__":
    main()
