import argparse
import json
from pathlib import Path
from typing import Dict, List

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}

# Overlap-focused classes for transfer to PlantDoc-like tasks.
RECOMMENDED_FULL = [
    "Apple___Apple_scab",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___healthy",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]


def count_images(class_dir: Path) -> int:
    return sum(1 for p in class_dir.iterdir() if p.is_file() and p.suffix in IMAGE_EXTS)


def load_class_counts(raw_dir: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for class_dir in sorted(raw_dir.iterdir()):
        if class_dir.is_dir():
            counts[class_dir.name] = count_images(class_dir)
    return counts


def build_balanced_subset(counts: Dict[str, int], min_count: int = 500) -> List[str]:
    return [c for c in RECOMMENDED_FULL if counts.get(c, 0) >= min_count]


def summarize_counts(counts: Dict[str, int]) -> Dict[str, int]:
    values = sorted(counts.values())
    return {
        "num_classes": len(values),
        "total_images": sum(values),
        "min_count": values[0] if values else 0,
        "median_count": values[len(values) // 2] if values else 0,
        "max_count": values[-1] if values else 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze PlantVillage dataset and recommend finetuning classes.")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--raw_type", type=str, default="color", choices=["color", "grayscale", "segmented"])
    parser.add_argument("--min_count", type=int, default=500)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.dataset_root) / "raw" / args.raw_type
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw dir not found: {raw_dir}")

    counts = load_class_counts(raw_dir)
    summary = summarize_counts(counts)
    balanced = build_balanced_subset(counts, min_count=args.min_count)

    print("[Summary]")
    for k, v in summary.items():
        print(f"- {k}: {v}")

    print("\n[Top 10 classes]")
    for c, n in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"- {c}: {n}")

    print("\n[Bottom 10 classes]")
    for c, n in sorted(counts.items(), key=lambda x: x[1])[:10]:
        print(f"- {c}: {n}")

    print("\n[Recommended full overlap classes]")
    for c in RECOMMENDED_FULL:
        print(f"- {c}: {counts.get(c, 0)}")

    print(f"\n[Recommended balanced classes >= {args.min_count}] ({len(balanced)} classes)")
    for c in balanced:
        print(f"- {c}: {counts.get(c, 0)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "summary": summary,
        "recommended_full": RECOMMENDED_FULL,
        "recommended_balanced": balanced,
        "class_counts": counts,
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "recommended_full.txt").write_text("\n".join(RECOMMENDED_FULL) + "\n", encoding="utf-8")
    (output_dir / "recommended_balanced.txt").write_text("\n".join(balanced) + "\n", encoding="utf-8")

    print(f"\nSaved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
