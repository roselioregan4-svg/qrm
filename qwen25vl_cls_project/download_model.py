import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download model from Hugging Face Hub.")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--local_dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from huggingface_hub import snapshot_download

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {"repo_id": args.model_id, "cache_dir": str(cache_dir)}
    if args.local_dir:
        local_dir = Path(args.local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        kwargs["local_dir"] = str(local_dir)
        kwargs["local_dir_use_symlinks"] = False

    print(f"[Download] {args.model_id}")
    out = snapshot_download(**kwargs)
    print(f"[Done] {out}")


if __name__ == "__main__":
    main()
