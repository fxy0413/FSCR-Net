import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fscr_net import FSCRNet
from fscr_net.data import DATASETS, ChangeDataset
from fscr_net.evaluation import compare_reliability, evaluate


def load_model(checkpoint, device):
    model = FSCRNet(gamma=checkpoint["gamma"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate FSCR-Net on a held-out data split.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, help="Override the checkpoint's input size.")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument(
        "--alpha-zero-checkpoint", type=Path,
        help="Also compare decoder gate-off and alpha=0 on the test split.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    image_size = args.image_size if args.image_size is not None else checkpoint["image_size"]
    if image_size < 1:
        parser.error("--image-size must be positive.")
    data = ChangeDataset(args.data_root / args.dataset / args.split, image_size=image_size)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers)
    device = torch.device(args.device)
    output = args.output_dir / args.dataset / args.split
    model = load_model(checkpoint, device)
    results = {
        "dataset": args.dataset,
        "split": args.split,
        "gamma": checkpoint["gamma"],
        "image_size": image_size,
    }
    if args.alpha_zero_checkpoint is None:
        results["decision_rule"] = "change_probability_gt_0.5"
        results.update(evaluate(
            model, loader, device,
            masks_dir=output / "masks" if args.save_masks else None,
        ))
        filename = "metrics.json"
    else:
        if args.split != "test" or args.save_masks:
            parser.error("--alpha-zero-checkpoint requires the test split without --save-masks.")
        alpha_checkpoint = torch.load(args.alpha_zero_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["alpha"] == 0 or alpha_checkpoint["alpha"] != 0:
            parser.error("Provide the full model first and the alpha=0 model second.")
        if any(checkpoint[key] != alpha_checkpoint[key] for key in ("gamma", "image_size")):
            parser.error("Both checkpoints must use the same gamma and image size.")
        results.update(compare_reliability(model, load_model(alpha_checkpoint, device), loader, device))
        filename = "reliability.json"

    output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(results, indent=2)
    (output / filename).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
