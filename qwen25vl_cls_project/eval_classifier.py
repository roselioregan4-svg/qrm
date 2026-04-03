import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def norm_path(p: Path) -> str:
    return str(p.resolve()).lower()


def load_gt(test_dir: Path) -> Dict[str, str]:
    gt = {}
    for class_dir in sorted(test_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        for p in class_dir.rglob("*"):
            if p.is_file() and p.suffix in IMAGE_EXTS:
                gt[norm_path(p)] = label
    return gt


def load_predictions(pred_file: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if pred_file.suffix.lower() == ".jsonl":
        with pred_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    elif pred_file.suffix.lower() == ".csv":
        with pred_file.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows.extend(reader)
    else:
        raise ValueError("pred_file must be .jsonl or .csv")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PlantVillage classification predictions.")
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--pred_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    test_dir = Path(args.test_dir)
    pred_file = Path(args.pred_file)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = load_gt(test_dir)
    preds = load_predictions(pred_file)

    per_class_total = Counter()
    per_class_correct = Counter()
    confusion = defaultdict(Counter)

    matched = 0
    correct = 0
    missing = 0

    for row in preds:
        img = row.get("image", "")
        pred = row.get("pred_label", "")
        if not img or not pred:
            continue

        p = Path(img)
        key = norm_path(p) if p.exists() else ""
        if not key and not p.is_absolute():
            cand = (test_dir / p)
            if cand.exists():
                key = norm_path(cand)

        if not key or key not in gt:
            missing += 1
            continue

        true_label = gt[key]
        matched += 1
        per_class_total[true_label] += 1
        confusion[true_label][pred] += 1

        if pred == true_label:
            correct += 1
            per_class_correct[true_label] += 1

    accuracy = (correct / matched) if matched > 0 else 0.0

    labels = sorted(set(list(per_class_total.keys()) + [k for d in confusion.values() for k in d.keys()]))

    metrics = {
        "matched_samples": matched,
        "correct_samples": correct,
        "accuracy": accuracy,
        "unmatched_predictions": missing,
        "num_gt_images": len(gt),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out_dir / "per_class_accuracy.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "total", "correct", "accuracy"])
        for cls in sorted(per_class_total.keys()):
            total = per_class_total[cls]
            corr = per_class_correct[cls]
            acc = corr / total if total > 0 else 0.0
            w.writerow([cls, total, corr, f"{acc:.6f}"])

    with (out_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt\\pred"] + labels)
        for gt_label in labels:
            row = [gt_label]
            for pred_label in labels:
                row.append(confusion[gt_label][pred_label])
            w.writerow(row)

    print("[Done] Evaluation")
    print(f"- matched: {matched}")
    print(f"- correct: {correct}")
    print(f"- accuracy: {accuracy:.6f}")
    print(f"- unmatched_predictions: {missing}")
    print(f"- output_dir: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
