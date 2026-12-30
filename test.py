import argparse
from pathlib import Path

from torch import nn

from data import find_images, make_loader
from engine import (
    argument_parser,
    build_model,
    configure,
    positive_float,
    report,
    run_epoch,
)


def jpeg_quality(value):
    quality = int(value)
    if not 0 <= quality <= 100:
        raise argparse.ArgumentTypeError("Invalid JPEG quality.")
    return quality


def main():
    parser = argument_parser("Evaluate a real/fake image classifier.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gaussian-noise", type=positive_float, nargs="+", metavar="STD")
    parser.add_argument("--gaussian-blur", type=positive_float, nargs="+", metavar="RADIUS")
    parser.add_argument("--jpeg", type=jpeg_quality, nargs="+", metavar="QUALITY")
    parser.add_argument("--include-clean", action="store_true")
    args = configure(parser)

    conditions = [
        (name, strength)
        for name in ("gaussian_noise", "gaussian_blur", "jpeg")
        for strength in getattr(args, name) or []
    ]
    if args.include_clean or not conditions:
        conditions.insert(0, ("clean", None))

    samples = find_images(args.data)
    model = build_model(args.model, args.device, args.weights)
    for condition in conditions:
        loader = make_loader(samples, args, condition=condition)
        metrics = run_epoch(model, loader, args.device, nn.CrossEntropyLoss())
        report(
            {
                "model": args.model,
                "features": args.features,
                "condition": condition[0],
                "strength": condition[1],
                "seed": args.seed,
                **metrics,
            },
            args.output,
        )


if __name__ == "__main__":
    main()
