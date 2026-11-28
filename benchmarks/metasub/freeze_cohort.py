"""Freeze outcome-independent biological swabs and location-disjoint folds from pinned sources."""
import argparse
import collections
import csv
import hashlib
import itertools
from pathlib import Path
import re
import subprocess

COMMIT = "1d738748b28b12b88c8fc3f5fe3eb3c4754bba1f"
BASE = f"https://raw.githubusercontent.com/MetaSUB/MetaSUB-metadata/{COMMIT}/"
FIELDS = "run_accession,sample_accession,sample_alias,library_name,library_layout,fastq_ftp,fastq_md5,fastq_bytes,base_count,read_count"
URLS = {
    "complete_metadata.csv": BASE + "complete_metadata.csv",
    "samples.csv": BASE + "spreadsheets/MetaSub_Complete_CSD16_17_with_HudsonAlpha_ID_v1_2_counts.csv",
    "ena.tsv": "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA732392&result=read_run&fields=" + FIELDS + "&format=tsv&limit=0",
}
CITIES = {"berlin": "Berlin", "new_york_city": "New York", "sacramento": "Sacramento", "santiago": "Santiago"}
EMPTY = {"", "na", "n/a", "nan", "none"}


def order(value):
    return hashlib.sha256(("2020:" + value).encode()).hexdigest()


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ","))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    metadata = args.data / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (metadata / name).exists():
            part = metadata / (name + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--output", str(part), url], check=True)
            part.replace(metadata / name)
    clean = {r["uuid"]: r for r in load(metadata / "complete_metadata.csv")}
    sample = {r["CAP_uuid"]: r for r in load(metadata / "samples.csv")}
    city_sites = {c: collections.defaultdict(list) for c in CITIES}
    seen = set()
    for ena in sorted(load(metadata / "ena.tsv"), key=lambda r: r["run_accession"]):
        c = clean.get(ena["library_name"], {})
        s = sample.get(ena["sample_alias"], {})
        city = c.get("city")
        if city not in CITIES or c.get("project") != "CSD16" or c["control_type"].lower() not in EMPTY:
            continue
        location = s.get("meta_location", "")
        sample_id = s.get("sample_ID", "")
        if location.lower().strip() in EMPTY or sample_id.lower().strip() in EMPTY or s["meta_duplicate"].lower() not in EMPTY | {"no", "false", "0"}:
            continue
        if (city, sample_id) in seen or ena["library_layout"] != "PAIRED":
            continue
        urls = ena["fastq_ftp"].split(";")
        if len(urls) != 2 or any(not u.endswith(f"_{i}.fastq.gz") for i, u in enumerate(urls, 1)):
            continue
        seen.add((city, sample_id))
        location_key = re.sub(r"[^a-z0-9]+", " ", location.lower()).strip()
        run = ena["run_accession"]
        row = dict(run_id=run, city=CITIES[city], site=location_key, fold="", sample_id=sample_id,
                   sample_accession=ena["sample_accession"], uuid=ena["sample_alias"], site_reported=location,
                   object_swabbed=s["meta_object_swabbed"], flowcell=s["HA_seq_flowcell"], pair_count=int(ena["read_count"]))
        for i, (url, md5, size) in enumerate(zip(urls, ena["fastq_md5"].split(";"), ena["fastq_bytes"].split(";"), strict=True), 1):
            row.update({f"url{i}": "https://" + url, f"md5_{i}": md5, f"bytes_{i}": int(size), f"r{i}": f"reads/{run}_{i}.fastq.gz"})
        city_sites[city][location_key].append(row)

    chosen, reserve = [], []
    for city, sites in city_sites.items():
        sites_sorted = sorted(sites, key=lambda key: order(city + "/" + key))
        choices = [sorted(sites[site], key=lambda r: order(r["run_id"])) for site in sites_sorted]
        ranked = [r for wave in itertools.zip_longest(*choices) for r in wave if r is not None]
        batch, alternate = ranked[:16], ranked[16:]
        assert len(batch) == 16
        groups = collections.defaultdict(list)
        for row in batch:
            groups[row["site"]].append(row)
        counts = [0] * 5
        for site in sorted(groups, key=lambda key: (-len(groups[key]), order(city + "/" + key))):
            fold = min(range(5), key=lambda i: (counts[i], order(city + "/" + str(i))))
            counts[fold] += len(groups[site])
            for row in groups[site]:
                row["fold"] = fold
        assert min(counts) > 0
        chosen.extend(batch)
        reserve.extend(alternate)
    assert len(chosen) == len({r["run_id"] for r in chosen}) == len({r["sample_accession"] for r in chosen}) == 64
    write_csv(args.data / "cohort.csv", chosen)
    write_csv(args.data / "reserve.csv", reserve)
    with (metadata / "sources.sha256").open("w") as out:
        for name in URLS:
            out.write(hashlib.sha256((metadata / name).read_bytes()).hexdigest() + "  " + name + "\n")


if __name__ == "__main__":
    main()
