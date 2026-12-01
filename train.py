import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fscr_net import FSCRNet
from fscr_net.data import DATASETS, ChangeDataset
from fscr_net.evaluation import evaluate
from fscr_net.loss import ReliabilityWeightedRobustLoss


def main():
    parser = argparse.ArgumentParser(description="Train FSCR-Net for binary change detection.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--loss-penalty", type=float, default=0.10)
    parser.add_argument("--no-pretrained-backbone", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("--epochs and --batch-size must be positive. --image-size must be at least 32.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    root = args.data_root / args.dataset
    training = ChangeDataset(root / "train", image_size=args.image_size, augment=True)
    validation = ChangeDataset(root / "val", image_size=args.image_size)
    if args.image_size <= 32 and (args.batch_size == 1 or len(training) % args.batch_size == 1):
        parser.error("Use an image size greater than 32 or avoid single-sample training batches.")
    train_loader = DataLoader(
        training, batch_size=args.batch_size, num_workers=args.workers, shuffle=True,
    )
    val_loader = DataLoader(validation, batch_size=args.batch_size, num_workers=args.workers)

    model = FSCRNet(
        gamma=args.gamma, pretrained_backbone=not args.no_pretrained_backbone,
    ).to(device)
    loss_fn = ReliabilityWeightedRobustLoss(alpha=args.alpha, penalty=args.loss_penalty)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr,
    )

    output = args.output_dir / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for first, second, target, _ in batches:
            scores, inconsistency = model(first.to(device), second.to(device))
            loss = loss_fn(scores, target.to(device), inconsistency[-1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batches.set_postfix(loss=f"{loss.item():.4f}")

        metrics = evaluate(model, val_loader, device)
        scheduler.step()
        print(f"Validation IoU {metrics['iou']:.4f}, F1 {metrics['f1']:.4f}")
        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            temporary = output / "best.pt.tmp"
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "gamma": args.gamma,
                "image_size": args.image_size,
                "alpha": args.alpha,
                "validation": metrics,
            }, temporary)
            temporary.replace(output / "best.pt")


if __name__ == "__main__":
    main()
