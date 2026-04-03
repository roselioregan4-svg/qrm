import argparse
import csv
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from analyze_dataset import RECOMMENDED_FULL, build_balanced_subset, load_class_counts


def read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_classes_file(path: Path) -> List[str]:
    classes = []
    for line in read_lines(path):
        if line.startswith("#"):
            continue
        classes.append(line.lstrip('\ufeff'))
    return classes


def parse_split_file(dataset_root: Path, split_file: Path, selected: set) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {c: [] for c in selected}
    for rel in read_lines(split_file):
        rp = Path(rel)
        if len(rp.parts) < 4:
            continue
        cls = rp.parts[2]
        if cls not in selected:
            continue
        fp = dataset_root / rp
        if fp.exists() and fp.is_file():
            out[cls].append(fp)
    return out


def unique_dest(dst_dir: Path, filename: str) -> Path:
    dst = dst_dir / filename
    if not dst.exists():
        return dst
    stem = dst.stem
    suffix = dst.suffix
    i = 1
    while True:
        cand = dst_dir / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def copy_file(src: Path, dst: Path, copy_method: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_method == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def split_val(train_files: List[Path], val_ratio: float, seed: int) -> Tuple[List[Path], List[Path]]:
    files = list(train_files)
    rnd = random.Random(seed)
    rnd.shuffle(files)

    if val_ratio <= 0 or len(files) <= 1:
        return files, []

    n_val = int(round(len(files) * val_ratio))
    if n_val == 0:
        n_val = 1
    if n_val >= len(files):
        n_val = len(files) - 1

    return files[n_val:], files[:n_val]


def resolve_classes(raw_dir: Path, class_mode: str, classes_file: str, min_count: int) -> List[str]:
    all_classes = sorted([p.name for p in raw_dir.iterdir() if p.is_dir()])
    counts = load_class_counts(raw_dir)

    if class_mode == "all":
        selected = all_classes
    elif class_mode == "recommended_full":
        selected = [c for c in RECOMMENDED_FULL if c in all_classes]
    elif class_mode == "recommended_balanced":
        selected = [c for c in build_balanced_subset(counts, min_count=min_count) if c in all_classes]
    elif class_mode == "from_file":
        if not classes_file:
            raise ValueError("classes_file is required for class_mode=from_file")
        requested = read_classes_file(Path(classes_file))
        selected = [c for c in requested if c in all_classes]
        missing = [c for c in requested if c not in all_classes]
        if missing:
            print("[WARN] missing classes:")
            for c in missing:
                print(f"  {c}")
    else:
        raise ValueError(f"Unsupported class_mode: {class_mode}")

    if not selected:
        raise RuntimeError("No classes selected")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PlantVillage split for multiclass training.")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--raw_type", type=str, default="color", choices=["color", "grayscale", "segmented"])
    parser.add_argument("--class_mode", type=str, default="recommended_full", choices=["all", "recommended_full", "recommended_balanced", "from_file"])
    parser.add_argument("--classes_file", type=str, default="")
    parser.add_argument("--min_count", type=int, default=500)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy_method", type=str, default="copy", choices=["copy", "hardlink"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root = Path(args.dataset_root)
    raw_dir = dataset_root / "raw" / args.raw_type
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw dir not found: {raw_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = resolve_classes(raw_dir, args.class_mode, args.classes_file, args.min_count)
    class_set = set(classes)

    split_dir = dataset_root / "splits"
    train_split = split_dir / f"{args.raw_type}_train.txt"
    test_split = split_dir / f"{args.raw_type}_test.txt"

    if train_split.exists() and test_split.exists():
        class_train = parse_split_file(dataset_root, train_split, class_set)
        class_test = parse_split_file(dataset_root, test_split, class_set)
        source_mode = "official_split"
    else:
        source_mode = "random_split_from_raw"
        class_train = {}
        class_test = {}
        rnd = random.Random(args.seed)
        for cls in classes:
            files = [p for p in (raw_dir / cls).iterdir() if p.is_file()]
            rnd.shuffle(files)
            n_test = int(round(len(files) * args.test_ratio))
            if args.test_ratio > 0 and n_test == 0 and len(files) >= 2:
                n_test = 1
            if n_test >= len(files):
                n_test = max(0, len(files) - 1)
            class_test[cls] = files[:n_test]
            class_train[cls] = files[n_test:]

    split_stats = {"train": {}, "val": {}, "test": {}}
    manifest = []

    for i, cls in enumerate(classes):
        train_files, val_files = split_val(class_train.get(cls, []), args.val_ratio, args.seed + i * 997)
        test_files = list(class_test.get(cls, []))

        for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            split_stats[split_name][cls] = len(files)
            dst_cls_dir = out_dir / split_name / cls
            dst_cls_dir.mkdir(parents=True, exist_ok=True)

            for src in files:
                dst = unique_dest(dst_cls_dir, src.name)
                copy_file(src, dst, args.copy_method)
                manifest.append(
                    {
                        "split": split_name,
                        "class": cls,
                        "src_path": str(src),
                        "dst_path": str(dst),
                    }
                )

    label2id = {c: idx for idx, c in enumerate(classes)}
    (out_dir / "label2id.json").write_text(json.dumps(label2id, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "src_path", "dst_path"])
        w.writeheader()
        w.writerows(manifest)

    summary = {
        "dataset_root": str(dataset_root),
        "raw_type": args.raw_type,
        "class_mode": args.class_mode,
        "source_split": source_mode,
        "selected_classes": classes,
        "num_classes": len(classes),
        "label2id": label2id,
        "split_stats": split_stats,
        "totals": {
            "train": sum(split_stats["train"].values()),
            "val": sum(split_stats["val"].values()),
            "test": sum(split_stats["test"].values()),
        },
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Done] prepared dataset")
    print(f"- output_dir: {out_dir.resolve()}")
    print(f"- classes: {len(classes)}")
    print(f"- train: {summary['totals']['train']}")
    print(f"- val: {summary['totals']['val']}")
    print(f"- test: {summary['totals']['test']}")


if __name__ == "__main__":
    main()
