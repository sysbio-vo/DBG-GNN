"""Check strict mate removal against a tiny artificial Bowtie2 reference."""
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from filter_cohort import record, run, spot


def main():
    rng = random.Random(17)
    def sequence(length):
        return "".join(rng.choices("ACGT", k=length))
    ref = sequence(550)
    with TemporaryDirectory() as temp:
        data = Path(temp)
        for name in ("reads", "downloads", "logs"):
            (data / name).mkdir()
        reference = data / "mock"
        (data / "ref.fa").write_text(">mock\n" + ref + "\n")
        subprocess.run(["bowtie2-build", "-q", str(data / "ref.fa"), str(reference)], check=True)
        row = {"run_id": "SMOKE", "pair_count": 5}
        truth = {}
        for i in range(1, 6):
            one = ref[:120] if i == 1 else sequence(120)
            two = ref[145:265] if i == 2 else sequence(120)
            truth[f"SMOKE.{i}".encode()] = (one.encode(), two.encode())
        for mate in (1, 2):
            name = f"SMOKE_{mate}.fastq.gz"
            raw = data / "downloads" / name
            with gzip.open(raw, "wb") as handle:
                for key, pair in truth.items():
                    seq = pair[mate-1]
                    handle.write(b"@" + key + f"/{mate}\n".encode() + seq + b"\n+\n" + b"I"*len(seq) + b"\n")
            row.update({f"url{mate}": "https://example.invalid/" + name, f"r{mate}": "reads/" + name, f"bytes_{mate}": raw.stat().st_size,
                        f"md5_{mate}": hashlib.md5(raw.read_bytes()).hexdigest()})
        run(row, SimpleNamespace(data=data, reference=reference, kneaddata="kneaddata",
                                     fastp="fastp", threads=2, pairs=3))
        assert json.loads((data / "logs/SMOKE.json").read_text())["retained_pairs"] == 3
        for mate in (1, 2):
            with gzip.open(data / row[f"r{mate}"], "rb") as handle:
                reads = [rec for rec in iter(lambda: record(handle), None)]
            assert {spot(rec[0]) for rec in reads} == {b"SMOKE.3", b"SMOKE.4", b"SMOKE.5"}
            assert all(rec[1].strip() == truth[spot(rec[0])][mate-1] for rec in reads)
    print("Verified that mapping of either mate rejects the pair and retained sequences match the source.")


if __name__ == "__main__":
    main()
