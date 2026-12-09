"""Export Hugging Face ILSVRC/imagenet-1k shards to the CAP ImageFolder layout."""

import argparse
from collections import Counter
from pathlib import Path
import re

import pyarrow.parquet as pq


def export_split(shards, destination, synsets):
    counts = Counter()
    for shard in shards:
        with pq.ParquetFile(shard) as parquet:
            row_number = 0
            for batch in parquet.iter_batches(batch_size=64, columns=["image", "label"]):
                for row in batch.to_pylist():
                    label = row["label"]
                    if type(label) is not int or not 0 <= label < len(synsets):
                        raise ValueError(f"{shard}: invalid label {label!r} in row {row_number}")
                    image = row["image"]
                    content = image["bytes"] if image else None
                    if not content:
                        raise ValueError(f"{shard}: missing image bytes in row {row_number}")
                    folder = destination / synsets[label]
                    if not counts[label]:
                        folder.mkdir(parents=True, exist_ok=True)
                    suffix = Path(image.get("path") or "").suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}:
                        suffix = ".jpg"
                    target = folder / f"{shard.stem}-{row_number:06d}{suffix}"
                    if target.exists():
                        if target.stat().st_size != len(content):
                            raise ValueError(f"Existing output has a different size: {target}")
                    else:
                        temporary = target.with_suffix(".partial")
                        temporary.write_bytes(content)
                        temporary.replace(target)
                    counts[label] += 1
                    row_number += 1
        print(f"{destination.name}: {shard.name}, {counts.total():,} images so far", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing train and validation Parquet shards")
    parser.add_argument("destination", type=Path, help="Output root containing train/ and val/")
    parser.add_argument("--synsets", required=True, type=Path, help="Text file with one ImageNet WordNet ID per line")
    args = parser.parse_args()
    synsets = sorted(args.synsets.read_text().split())
    if len(set(synsets)) != 1000 or len(synsets) != 1000 or any(not re.fullmatch(r"n[0-9]{8}", s) for s in synsets):
        parser.error("Expected 1,000 unique ImageNet WordNet IDs.")

    splits = (
        ("train", "train", 294, 1_281_167),
        ("validation", "val", 14, 50_000),
    )
    for source_name, _, shard_count, _ in splits:
        for index in range(shard_count):
            shard = args.source / f"{source_name}-{index:05d}-of-{shard_count:05d}.parquet"
            if not shard.is_file():
                parser.error(f"Missing shard: {shard}")

    for source_name, dest_name, shard_count, expected_images in splits:
        shards = [args.source / f"{source_name}-{index:05d}-of-{shard_count:05d}.parquet"
                  for index in range(shard_count)]
        counts = export_split(shards, args.destination / dest_name, synsets)
        if counts.total() != expected_images or len(counts) != 1000:
            raise ValueError(f"{dest_name}: unexpected totals of {counts.total():,} images and {len(counts)} classes")
        print(f"{dest_name}: {counts.total():,} images across {len(counts)} classes", flush=True)


if __name__ == "__main__":
    main()
