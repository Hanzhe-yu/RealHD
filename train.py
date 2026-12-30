from pathlib import Path

import torch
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


def main():
    parser = argument_parser("Train a real/fake image classifier.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--lr", type=positive_float, required=True)
    parser.add_argument("--class-weights", type=positive_float, nargs=2, metavar=("REAL", "FAKE"))
    parser.add_argument("--init", type=Path)
    parser.add_argument("--save-each", action="store_true")
    args = configure(parser)
    if args.epochs < 1:
        parser.error("Epochs must be positive.")

    train_loader = make_loader(find_images(args.train), args, training=True)
    val_loader = make_loader(find_images(args.val), args)
    model = build_model(args.model, args.device, args.init)
    weights = None
    if args.class_weights:
        weights = torch.tensor(args.class_weights, device=args.device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, args.device, criterion, optimizer)
        val = run_epoch(model, val_loader, args.device, criterion)
        if val["accuracy"] > best_accuracy:
            best_accuracy = val["accuracy"]
            torch.save(model.state_dict(), args.output / "best.pth")
        torch.save(model.state_dict(), args.output / "last.pth")
        if args.save_each:
            torch.save(model.state_dict(), args.output / f"epoch_{epoch}.pth")
        report(
            {
                "epoch": epoch,
                "model": args.model,
                "features": args.features,
                "lr": args.lr,
                "class_weights": args.class_weights,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "train": train,
                "val": val,
            },
            args.output / "metrics.jsonl",
        )


if __name__ == "__main__":
    main()
