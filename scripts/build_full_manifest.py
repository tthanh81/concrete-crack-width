"""Build the full ROI--CSV mapping from original local sources.
No inference, geometry cutting or width calculation is performed.
Run with the project's .venv-infer Python.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import json
import re
import struct
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/krkCMd_images"
TABLE = ROOT / "downloads/krkCMd_table.csv"
DAYS = {1: 0, 2: 2, 3: 4, 4: 7, 5: 14, 6: 28}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    with TABLE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=",")
        rows = list(reader)
    require(len(rows) == 19098, f"Unexpected CSV record count: {len(rows)}")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["Series"], int(row["Image"]),
               row["Gridline"], int(row["Stage"]))
        require(key not in seen, f"Duplicate CSV key: {key}")
        require(key[3] in DAYS, f"Unknown Stage: {key}")
        seen.add(key)
        groups[key[:2]].append(row)

    mapping = []
    jobs = []
    used_csv_groups = set()
    roi_hashes = {}
    for series_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        series = series_dir.name
        candidates = {
            image: {row["Gridline"] for row in records}
            for (group_series, image), records in groups.items()
            if group_series == series
        }
        for tif in sorted(series_dir.glob("*.tif")):
            match = re.search(r"_Image(\d+)$", tif.stem)
            require(match is not None, f"Unexpected TIFF name: {tif.name}")
            image_tiff = int(match.group(1))
            archive = series_dir / (
                "ROI_" + series.removeprefix("CMd_")
                + f"_Image{image_tiff}.zip"
            )
            require(archive.is_file(), f"Missing ROI archive: {archive}")
            rois = {}
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".roi"):
                        continue
                    roi_id = Path(info.filename).stem
                    require(roi_id not in rois, f"Duplicate ROI: {archive}/{roi_id}")
                    data = z.read(info)
                    require(len(data) >= 64 and data[:4] == b"Iout",
                            f"Invalid ROI header: {archive}/{roi_id}")
                    require(data[6] == 3, f"ROI is not a straight line: {archive}/{roi_id}")
                    ax, ay, bx, by = struct.unpack_from(">ffff", data, 18)
                    require(np.isfinite([ax, ay, bx, by]).all(),
                            f"Nonfinite coordinates: {archive}/{roi_id}")
                    require(ax != bx or ay != by, f"Zero length ROI: {archive}/{roi_id}")
                    rois[roi_id] = (info.filename, ax, ay, bx, by)
            roi_ids = set(rois)
            matches = [image for image, ids in candidates.items() if ids == roi_ids]
            require(len(matches) == 1,
                    f"Need a unique exact ROI-set match for {tif.name}; candidates={matches}")
            image_csv = matches[0]
            group_key = (series, image_csv)
            require(group_key not in used_csv_groups,
                    f"CSV group matched twice: {group_key}")
            used_csv_groups.add(group_key)
            records = groups[group_key]
            stages = defaultdict(list)
            for row in records:
                stages[row["Gridline"]].append(int(row["Stage"]))
            require(all(sorted(values) == list(DAYS) for values in stages.values()),
                    f"Incomplete/repeated stages: {group_key}")
            mapping.append(dict(Series=series, Image_TIFF=image_tiff,
                Image_CSV=image_csv, positions=len(rois), records=len(records),
                tif_path=str(tif), roi_archive=str(archive),
                rule="unique exact equality of complete Gridline/ROI ID sets"))
            roi_hashes[str(archive)] = hashlib.sha256(archive.read_bytes()).hexdigest()
            for row in records:
                stage = int(row["Stage"])
                member, ax, ay, bx, by = rois[row["Gridline"]]
                jobs.append(dict(No=row["No"], Profile=row["Profile"],
                    Series=series, Image_TIFF=image_tiff, Image_CSV=image_csv,
                    Gridline=row["Gridline"], Stage=stage, day=DAYS[stage],
                    tif_path=str(tif), roi_archive=str(archive), roi_member=member,
                    A_x=ax, A_y=ay, B_x=bx, B_y=by,
                    p_x=(ax+bx)/2, p_y=(ay+by)/2))

    require(len(mapping) == 36, f"Expected 36 mappings, got {len(mapping)}")
    require(used_csv_groups == set(groups), "Some CSV groups have no unique TIFF match")
    require(len(jobs) == len(rows), "Full job list does not cover the CSV")
    require({job["No"] for job in jobs} == {row["No"] for row in rows},
            "Record identifiers do not match CSV")
    index = {(j["Series"], j["Image_TIFF"], j["Gridline"], j["Stage"]): j
             for j in jobs}
    require(len(index) == len(jobs), "Duplicate full job key")

    jobs.sort(key=lambda j: int(j["No"]))
    output = ROOT / "outputs/full_manifest"
    output.mkdir(parents=True, exist_ok=False)
    for name, records in [("image_mapping.csv", mapping), ("jobs.csv", jobs)]:
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    audit = dict(records=len(jobs), images=len(mapping),
        positions=len(jobs)//6, 
        uses_MANwidth=False, inference_started=False,
        csv_sha256=hashlib.sha256(TABLE.read_bytes()).hexdigest(),
        roi_sha256=roi_hashes,
        notes="Mapping recomputed from original ROI ID sets; no old mapping table used. Stage-to-TIFF-page selection is not performed in this step.")
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("PASS: 36 unique TIFF--CSV mappings")
    print("PASS: 19098 jobs / 3183 positions, each with six stages")
    print("No MANwidth used. No inference started.")
    for m in mapping:
        print(m["Series"], "TIFF", m["Image_TIFF"], "-> CSV", m["Image_CSV"],
              "| positions:", m["positions"])
    print("OUTPUT:", output)

if __name__ == "__main__":
    main()
