import argparse
from pathlib import Path

from tqdm import tqdm

from data import find_images, read_image


def main():
    parser = argparse.ArgumentParser(description="Export noise or entropy maps.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", choices=("noise", "entropy"), required=True)
    args = parser.parse_args()

    root = args.data.resolve()
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Choose an output directory outside the input dataset.")
    samples = find_images(root)
    output.mkdir(parents=True, exist_ok=False)
    for path, _ in tqdm(samples, desc=args.features):
        target = output / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        image = read_image(path, args.features)
        image.save(target.with_suffix(target.suffix + ".png"))


if __name__ == "__main__":
    main()
