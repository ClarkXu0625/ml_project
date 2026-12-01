"""Download the raw data needed by ``preprocess.py``.

The CSVs are ~160 MB, so they are not kept in git: this script fetches them
into ``data/raw/`` and verifies an MD5 checksum for every file.

    python get_data.py            # download what is missing
    python get_data.py --force    # re-download everything

Sources
-------
* METR-LA / PEMS-BAY speed series and the PEMS-BAY adjacency:
  Zenodo record 5146275 ("PEMS-BAY and METR-LA in csv", CC-BY-4.0), which the
  DCRNN authors point to.
* METR-LA adjacency, sensor locations and the distance tables:
  the DCRNN repository (liyaguang/DCRNN, data/sensor_graph/).

Other archives of the same series exist (e.g. the STID / BasicTS mirrors).
They are not interchangeable without care: this project assumes speed 0 means
"missing", which is the convention of this Zenodo copy.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

ZENODO = "https://zenodo.org/api/records/5146275/files/{name}/content"
DCRNN = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/{name}"

FILES = [
    # (url, filename, md5, size in bytes)
    (ZENODO.format(name="METR-LA.csv"), "METR-LA.csv",
     "d3adaa79856bf610f25558fc242c7190", 72802450),
    (ZENODO.format(name="PEMS-BAY.csv"), "PEMS-BAY.csv",
     "c8dea58987a5882e946217c22fdb8256", 85718439),
    (ZENODO.format(name="PEMS-BAY-META.csv"), "PEMS-BAY-META.csv",
     "6427ca7d8b37140535886dd66d6f0211", 43875),
    (ZENODO.format(name="adj_mx_bay.pkl"), "adj_mx_bay.pkl",
     "55d25daceac847312b7748c59ded6f77", 1681480),
    (DCRNN.format(name="adj_mx.pkl"), "adj_mx.pkl",
     "55996dfce3e39cc981e6e42e3f427da8", None),
    (DCRNN.format(name="graph_sensor_ids.txt"), "graph_sensor_ids.txt",
     "5cbbcadfc83f0c1141fee5d853eb7004", None),
    (DCRNN.format(name="graph_sensor_locations.csv"), "graph_sensor_locations.csv",
     "ecf7246e5aaddd5d971ef5886b9a8ae4", None),
    (DCRNN.format(name="graph_sensor_locations_bay.csv"), "graph_sensor_locations_bay.csv",
     "b4132fda15443d68dd05b376bb6735c5", None),
    (DCRNN.format(name="distances_la_2012.csv"), "distances_la_2012.csv",
     "aca7e68cde930a10083d6ab2c389a2c1", None),
    (DCRNN.format(name="distances_bay_2017.csv"), "distances_bay_2017.csv",
     "d251289f886418cf135550bcd613d74d", None),
]


def md5sum(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: str) -> None:
    tmp = dest + ".part"

    def report(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(blocks * block_size / total, 1.0)
            sys.stdout.write(f"\r  {done*100:5.1f}%  {total/1e6:6.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=report)
    sys.stdout.write("\n")
    os.replace(tmp, dest)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="re-download even if present")
    args = p.parse_args()
    os.makedirs(RAW, exist_ok=True)

    bad = []
    for url, name, want_md5, want_size in FILES:
        dest = os.path.join(RAW, name)
        if os.path.exists(dest) and not args.force:
            got = md5sum(dest)
            if got == want_md5:
                print(f"[ok   ] {name} (already present)")
                continue
            print(f"[redown] {name} (checksum mismatch)")
        else:
            print(f"[get  ] {name}\n  {url}")
            try:
                download(url, dest)
            except Exception as exc:  # network errors are the common case
                print(f"[FAIL ] {name}: {exc}")
                bad.append(name)
                continue
        got = md5sum(dest)
        size = os.path.getsize(dest)
        if got != want_md5:
            print(f"[FAIL ] {name}: md5 {got} != {want_md5}")
            bad.append(name)
        elif want_size is not None and size != want_size:
            print(f"[warn ] {name}: size {size} != expected {want_size}")
        else:
            print(f"[ok   ] {name}")

    if bad:
        print(f"\n{len(bad)} file(s) missing or corrupt: {', '.join(bad)}")
        raise SystemExit(1)
    print("\nall raw files present -- now run: python preprocess.py")


if __name__ == "__main__":
    main()
