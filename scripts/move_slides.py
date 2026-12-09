"""
Move a list of MRXS slides (the .mrxs file plus its data folder of the same
name) from a source folder into a new folder.

The list is either a .txt file (one name per line) or a .csv file (names in
--column, default "filename"). Names may be given with or without ".mrxs",
and with or without a leading path (only the base name is used).

For each slide "X", these are moved from SOURCE into DESTINATION:
    X.mrxs
    X/            (the data folder with Index.dat, Slidedat.ini, Data*.dat)

Uses the same safe copy as move_files.py: copy to "<name>.partial", check
size, rename, then delete the source. Network errors are retried. Files that
already exist at the destination are skipped.

With --zarr, only the "X.zarr" folder is moved instead (SOURCE is the zarr
directory), e.g. zarr_dir/X.zarr -> DESTINATION/X.zarr.

Usage:
    python move_slides.py LIST SOURCE DESTINATION [--column filename]
                          [--retries 15] [--delay 5] [--dry-run] [--zarr]
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from move_files import move_folder, move_one_file, with_retry


def read_slide_names(list_path, column="filename"):
    """Return slide base names (no .mrxs, no path) from a .txt or .csv list."""
    list_path = Path(list_path)
    if list_path.suffix.lower() == ".csv":
        import pandas as pd
        raw = pd.read_csv(list_path)[column].dropna().astype(str).tolist()
    else:
        raw = [line.strip() for line in list_path.read_text().splitlines()]

    names = []
    for r in raw:
        r = r.strip()
        if not r or r.startswith("#"):
            continue
        name = Path(r.replace("\\", "/")).name
        if name.lower().endswith(".mrxs"):
            name = name[:-5]
        names.append(name)
    return list(dict.fromkeys(names))  # drop duplicates, keep order


def move_slide(name, source, destination, retries=15, delay=5, dry_run=False):
    """Move X.mrxs and the X/ folder. Returns a dict of counts."""
    counts = {"moved": 0, "skipped": 0, "failed": 0}
    mrxs = source / f"{name}.mrxs"
    data_dir = source / name

    # (src, dst) pairs: the .mrxs file, then every file in the data folder
    pairs = [(mrxs, destination / mrxs.name)]
    if data_dir.is_dir():
        for src_dir, _subdirs, files in os.walk(data_dir):
            rel = Path(src_dir).relative_to(source)
            for f in files:
                pairs.append((Path(src_dir) / f, destination / rel / f))

    for src, dst in pairs:
        label = str(src.relative_to(source))
        try:
            result = with_retry(lambda: move_one_file(src, dst, False, dry_run),
                                f"'{label}'", retries, delay)
        except (OSError, shutil.Error) as e:
            print(f"FAILED  {label}: {e}")
            counts["failed"] += 1
            continue
        counts[result] += 1
        if result == "skipped":
            print(f"Skipped (exists at destination): {label}")

    # Remove the source data folder if it is now empty
    if not dry_run and data_dir.is_dir():
        for src_dir, _subdirs, _files in os.walk(data_dir, topdown=False):
            p = Path(src_dir)
            if not any(p.iterdir()):
                p.rmdir()
    return counts


def move_slides(list_path, source, destination, column="filename",
                retries=15, delay=5, dry_run=False) -> bool:
    source, destination = Path(source), Path(destination)
    if not source.is_dir():
        print(f"Source folder '{source}' does not exist.")
        return False

    names = read_slide_names(list_path, column)
    print(f"{len(names)} slides in list.")
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)

    missing_mrxs, missing_dir, failed = [], [], []
    for i, name in enumerate(names, 1):
        has_mrxs = (source / f"{name}.mrxs").is_file()
        has_dir = (source / name).is_dir()
        if not has_mrxs:
            missing_mrxs.append(name)
            print(f"[{i}/{len(names)}] NOT FOUND  {name}.mrxs")
            continue
        if not has_dir:
            missing_dir.append(name)
            print(f"[{i}/{len(names)}] WARNING  no data folder for {name}, moving .mrxs only")

        c = move_slide(name, source, destination, retries, delay, dry_run)
        print(f"[{i}/{len(names)}] {'Would move' if dry_run else 'Moved'}  {name}  "
              f"({c['moved']} files, {c['skipped']} skipped, {c['failed']} failed)")
        if c["failed"]:
            failed.append(name)

    print(f"\nDone. {len(names) - len(missing_mrxs) - len(failed)} slides OK, "
          f"{len(missing_mrxs)} not found, {len(missing_dir)} without data folder, "
          f"{len(failed)} with failed files.")
    for label, lst in [("Not found", missing_mrxs), ("No data folder", missing_dir),
                       ("Failed", failed)]:
        if lst:
            print(f"{label}: {', '.join(lst)}")
    return not (missing_mrxs or failed)


def move_zarrs(list_path, source, destination, column="filename",
               retries=15, delay=5, dry_run=False) -> bool:
    """Move the X.zarr folder for each slide X in the list (no .mrxs files)."""
    source, destination = Path(source), Path(destination)
    if not source.is_dir():
        print(f"Source folder '{source}' does not exist.")
        return False

    names = read_slide_names(list_path, column)
    print(f"{len(names)} slides in list.")

    missing, failed = [], []
    for i, name in enumerate(names, 1):
        src = source / f"{name}.zarr"
        if not src.is_dir():
            missing.append(name)
            print(f"[{i}/{len(names)}] NOT FOUND  {src.name}")
            continue
        print(f"[{i}/{len(names)}] {src.name}")
        ok = move_folder(src, destination / src.name, retries, delay,
                         dry_run=dry_run)
        if not ok:
            failed.append(name)
        elif not dry_run and src.is_dir() and not any(src.iterdir()):
            src.rmdir()

    print(f"\nDone. {len(names) - len(missing) - len(failed)} zarr folders OK, "
          f"{len(missing)} not found, {len(failed)} with failed files.")
    for label, lst in [("Not found", missing), ("Failed", failed)]:
        if lst:
            print(f"{label}: {', '.join(lst)}")
    return not (missing or failed)


def main():
    ap = argparse.ArgumentParser(description="Move listed .mrxs slides and their data folders.")
    ap.add_argument("list", help=".txt (one name per line) or .csv list of slide names")
    ap.add_argument("source", help="folder that holds the .mrxs files and data folders")
    ap.add_argument("destination", help="folder to move them into (created if missing)")
    ap.add_argument("--column", default="filename", help="column with names when the list is a .csv")
    ap.add_argument("--retries", type=int, default=15, help="retries per file on network error")
    ap.add_argument("--delay", type=float, default=5, help="seconds between retries")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen without changing anything")
    ap.add_argument("--zarr", action="store_true",
                    help="move the X.zarr folders instead of X.mrxs + X/ (SOURCE is the zarr dir)")
    args = ap.parse_args()

    fn = move_zarrs if args.zarr else move_slides
    ok = fn(args.list, args.source, args.destination, args.column,
                     args.retries, args.delay, args.dry_run)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
