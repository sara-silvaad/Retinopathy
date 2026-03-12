"""
Download and prepare data for diabetic retinopathy training.

This project uses the Kaggle "Diabetic Retinopathy Detection" competition data.
The raw images + labels are converted into TFRecord files that the training
pipeline consumes.

Kaggle downloads for this competition arrive as **split zip files**
(``train.zip.001``, ``train.zip.002``, …, ``test.zip.001``, …).
This script can reassemble them, extract the images, and convert
them into TFRecord shards.

Usage:
    # Full pipeline: download → reassemble split zips → extract → convert
    python -m scripts.prepare_data --download --convert --output-dir data/

    # Reassemble + extract split zips you already downloaded
    python -m scripts.prepare_data --extract --output-dir data/

    # Convert already-extracted images to TFRecords (train)
    python -m scripts.prepare_data --convert \\
        --images-dir data/train \\
        --labels-csv data/trainLabels.csv \\
        --tfrecords-dir data/tfrecords/train

    # Convert test images to TFRecords (no labels)
    python -m scripts.prepare_data --convert --test \\
        --images-dir data/test \\
        --tfrecords-dir data/tfrecords/test
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import io
import os
import re
import subprocess
import sys
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ── Download helpers ─────────────────────────────────────────────────────

def download_from_kaggle(output_dir: str) -> None:
    """
    Download the Kaggle competition data using the ``kaggle`` CLI.

    Prerequisites
    -------------
    1. ``pip install kaggle``
    2. Place your ``kaggle.json`` API token in ``~/.kaggle/kaggle.json``
       (or set ``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` env vars).
    3. Accept the competition rules at
       https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules

    The competition slug is ``diabetic-retinopathy-detection``.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Downloading Kaggle data to {output_dir} ...")
    ret = os.system(
        f"kaggle competitions download "
        f"-c diabetic-retinopathy-detection "
        f"-p {output_dir}"
    )
    if ret != 0:
        print(
            "\n✗ kaggle download failed.  Make sure:\n"
            "  1. `pip install kaggle`\n"
            "  2. Accept the competition rules at:\n"
            "     https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules\n"
            "  3. Your API token is at ~/.kaggle/kaggle.json\n"
        )
        sys.exit(1)
    print("✓ Download complete.\n")


# ── Split-zip reassembly & extraction ────────────────────────────────────

def _find_split_zips(directory: str) -> dict[str, list[str]]:
    """
    Scan *directory* for Kaggle-style split zip parts and group them.

    Kaggle produces files like ``train.zip.001``, ``train.zip.002``, …
    or ``test.zip.001``, ``test.zip.007``, etc.

    Returns a dict mapping the base name (e.g. ``"train.zip"``) to a
    **sorted** list of part paths.
    """
    pattern = re.compile(r"^(.+\.zip)\.(\d+)$")
    groups: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)

    for fname in os.listdir(directory):
        m = pattern.match(fname)
        if m:
            base = m.group(1)       # e.g. "test.zip"
            part_num = int(m.group(2))
            groups[base].append((part_num, os.path.join(directory, fname)))

    # Sort each group by part number and return just the paths
    return {
        base: [path for _, path in sorted(parts)]
        for base, parts in groups.items()
    }


def reassemble_split_zips(directory: str, cleanup: bool = False) -> list[str]:
    """
    Concatenate Kaggle split-zip parts into whole ``.zip`` files.

    Parameters
    ----------
    directory : str
        Folder containing ``*.zip.NNN`` files.
    cleanup : bool
        If True, delete the part files after successful reassembly.

    Returns
    -------
    list of str
        Paths to the reassembled ``.zip`` files.
    """
    groups = _find_split_zips(directory)
    if not groups:
        print("  No split-zip parts found — nothing to reassemble.")
        return []

    assembled = []
    for base, parts in groups.items():
        out_path = os.path.join(directory, base)
        if os.path.exists(out_path):
            print(f"  {base} already exists, skipping reassembly.")
            assembled.append(out_path)
            continue

        print(f"  Reassembling {len(parts)} parts → {base} ...")
        with open(out_path, "wb") as out_f:
            for part_path in parts:
                with open(part_path, "rb") as part_f:
                    while True:
                        chunk = part_f.read(64 * 1024 * 1024)  # 64 MB chunks
                        if not chunk:
                            break
                        out_f.write(chunk)
        assembled.append(out_path)

        if cleanup:
            for part_path in parts:
                os.remove(part_path)
            print(f"    Removed {len(parts)} part files.")

    return assembled


def extract_zips(directory: str, cleanup: bool = False) -> None:
    """
    Extract all ``.zip`` files found in *directory* into *directory*.

    Also handles plain (non-split) zips that Kaggle may produce.
    """
    zip_files = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.endswith(".zip") and not re.search(r"\.zip\.\d+$", f)
    )
    if not zip_files:
        print("  No .zip files to extract.")
        return

    for zpath in zip_files:
        print(f"  Extracting {os.path.basename(zpath)} ...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(directory)
        if cleanup:
            os.remove(zpath)

    print("✓ Extraction complete.\n")
    print("Expected layout:")
    print(f"  {directory}/train/          ← training images (.jpeg)")
    print(f"  {directory}/test/           ← test images (.jpeg)")
    print(f"  {directory}/trainLabels.csv ← ground truth labels")


# ── TFRecord conversion ─────────────────────────────────────────────────

def _bytes_feature(value: bytes):
    import tensorflow as tf
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _int64_feature(value: int):
    import tensorflow as tf
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _make_example(image_bytes: bytes, image_name: str, eye: int, level: int):
    import tensorflow as tf

    feature = {
        "image": _bytes_feature(image_bytes),
        "image_name": _bytes_feature(image_name.encode("utf-8")),
        "eye": _int64_feature(eye),
        "level_cat": _int64_feature(level),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def _eye_from_name(name: str) -> int:
    """Determine eye from filename convention: ``*_left`` → 0, ``*_right`` → 1."""
    return 0 if name.endswith("_left") else 1


def _collect_image_files(images_dir: str) -> list[str]:
    """Return sorted list of image filename stems found in *images_dir*."""
    stems = []
    for fname in os.listdir(images_dir):
        if fname.lower().endswith((".jpeg", ".jpg", ".png")):
            stems.append(os.path.splitext(fname)[0])
    return sorted(stems)


def _write_shards(
    image_names: list[str],
    images_dir: str,
    output_dir: str,
    labels: dict[str, int] | None,
    samples_per_record: int,
    prefix: str,
) -> tuple[int, int]:
    """
    Write images into TFRecord shards.

    Parameters
    ----------
    image_names : list of str
        Filename stems to write.
    images_dir : str
        Folder containing the actual image files.
    output_dir : str
        Where to write shards.
    labels : dict or None
        ``{image_name: level}`` mapping. ``None`` for test images (level
        is stored as ``-1``).
    samples_per_record : int
    prefix : str
        Filename prefix for shards (e.g. ``"train"`` or ``"test"``).

    Returns
    -------
    (total_written, total_skipped)
    """
    import tensorflow as tf

    os.makedirs(output_dir, exist_ok=True)

    shard_idx = 0
    writer = None
    written_in_shard = 0
    total = 0
    skipped = 0

    for name in image_names:
        # Open a new shard when needed
        if writer is None or written_in_shard >= samples_per_record:
            if writer is not None:
                writer.close()
            shard_path = os.path.join(
                output_dir, f"{prefix}{shard_idx:02d}-{samples_per_record}.tfrec"
            )
            writer = tf.io.TFRecordWriter(shard_path)
            print(f"  Writing {shard_path} ...")
            shard_idx += 1
            written_in_shard = 0

        # Find the actual file (try common extensions)
        img_path = None
        for ext in (".jpeg", ".jpg", ".png"):
            candidate = os.path.join(images_dir, f"{name}{ext}")
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path is None:
            skipped += 1
            continue

        with open(img_path, "rb") as img_f:
            image_bytes = img_f.read()

        level = labels[name] if labels is not None else -1
        example = _make_example(
            image_bytes=image_bytes,
            image_name=name,
            eye=_eye_from_name(name),
            level=level,
        )
        writer.write(example.SerializeToString())
        written_in_shard += 1
        total += 1

    if writer is not None:
        writer.close()

    return total, skipped


def convert_to_tfrecords(
    images_dir: str,
    labels_csv: str | None,
    output_dir: str,
    samples_per_record: int = 1536,
    prefix: str = "train",
) -> None:
    """
    Convert raw images into TFRecord shards.

    For **train** data, pass *labels_csv* pointing to ``trainLabels.csv``.
    For **test** data (no labels), pass ``labels_csv=None``; the
    ``level_cat`` field will be set to ``-1``.

    Parameters
    ----------
    images_dir : str
        Folder with image files (``.jpeg``, ``.jpg``, or ``.png``).
    labels_csv : str or None
        Path to ``trainLabels.csv`` (columns: ``image``, ``level``).
        ``None`` for unlabelled test data.
    output_dir : str
        Where to write the ``.tfrec`` shards.
    samples_per_record : int
        Max examples per shard (default 1536 to match the original dataset).
    prefix : str
        Shard filename prefix (``"train"`` or ``"test"``).
    """
    labels: dict[str, int] | None = None
    if labels_csv is not None:
        labels = {}
        with open(labels_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                labels[row["image"]] = int(row["level"])
        print(f"Found {len(labels)} labelled images in {labels_csv}")
        # Only convert images that have labels
        image_names = sorted(labels.keys())
    else:
        # Test images — discover from directory
        image_names = _collect_image_files(images_dir)
        print(f"Found {len(image_names)} images in {images_dir} (no labels — test mode)")

    total, skipped = _write_shards(
        image_names=image_names,
        images_dir=images_dir,
        output_dir=output_dir,
        labels=labels,
        samples_per_record=samples_per_record,
        prefix=prefix,
    )

    print(f"\n✓ Wrote {total} examples to {output_dir}/")
    if skipped:
        print(f"  (skipped {skipped} entries – image files not found)")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download and/or convert diabetic retinopathy data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (download + reassemble + extract + convert train + convert test)
  python -m scripts.prepare_data --download --convert --output-dir data/

  # Reassemble & extract split zips you already have
  python -m scripts.prepare_data --extract --output-dir data/

  # Convert train images to TFRecords
  python -m scripts.prepare_data --convert \\
      --images-dir data/train --labels-csv data/trainLabels.csv \\
      --tfrecords-dir data/tfrecords/train

  # Convert test images to TFRecords (no labels)
  python -m scripts.prepare_data --convert --test \\
      --images-dir data/test --tfrecords-dir data/tfrecords/test
""",
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Download raw data from Kaggle",
    )
    parser.add_argument(
        "--extract", action="store_true",
        help="Reassemble split zips and extract (run automatically after --download)",
    )
    parser.add_argument(
        "--convert", action="store_true",
        help="Convert raw images to TFRecords",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Convert test images (no labels; level_cat=-1)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data",
        help="Base output directory (default: data/)",
    )
    parser.add_argument(
        "--images-dir", type=str, default=None,
        help="Path to folder with .jpeg images (default: <output-dir>/train or /test)",
    )
    parser.add_argument(
        "--labels-csv", type=str, default=None,
        help="Path to trainLabels.csv (default: <output-dir>/trainLabels.csv)",
    )
    parser.add_argument(
        "--tfrecords-dir", type=str, default=None,
        help="Where to write TFRecords (default: <output-dir>/tfrecords/{train|test})",
    )
    parser.add_argument(
        "--samples-per-record", type=int, default=1536,
        help="Max samples per TFRecord shard (default: 1536)",
    )
    parser.add_argument(
        "--cleanup", action="store_true",
        help="Delete zip parts and zips after extraction",
    )
    args = parser.parse_args()

    if not args.download and not args.extract and not args.convert:
        parser.print_help()
        print("\nError: specify --download, --extract, and/or --convert")
        sys.exit(1)

    # Step 1: Download
    if args.download:
        download_from_kaggle(args.output_dir)
        # Auto-trigger extraction after download
        args.extract = True

    # Step 2: Reassemble split zips & extract
    if args.extract:
        print("── Reassembling split zip files ──")
        reassemble_split_zips(args.output_dir, cleanup=args.cleanup)
        print("\n── Extracting zip files ──")
        extract_zips(args.output_dir, cleanup=args.cleanup)

    # Step 3: Convert to TFRecords
    if args.convert:
        if args.test:
            # --- Test images (no labels) ---
            images_dir = args.images_dir or os.path.join(args.output_dir, "test")
            tfrecords_dir = args.tfrecords_dir or os.path.join(
                args.output_dir, "tfrecords", "test"
            )
            print(f"\n── Converting test images → TFRecords ──")
            convert_to_tfrecords(
                images_dir=images_dir,
                labels_csv=None,
                output_dir=tfrecords_dir,
                samples_per_record=args.samples_per_record,
                prefix="test",
            )
        else:
            # --- Train images (with labels) ---
            images_dir = args.images_dir or os.path.join(args.output_dir, "train")
            labels_csv = args.labels_csv or os.path.join(
                args.output_dir, "trainLabels.csv"
            )
            tfrecords_dir = args.tfrecords_dir or os.path.join(
                args.output_dir, "tfrecords", "train"
            )
            print(f"\n── Converting train images → TFRecords ──")
            convert_to_tfrecords(
                images_dir=images_dir,
                labels_csv=labels_csv,
                output_dir=tfrecords_dir,
                samples_per_record=args.samples_per_record,
                prefix="train",
            )


if __name__ == "__main__":
    main()
