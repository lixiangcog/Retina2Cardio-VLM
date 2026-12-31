"""Train and evaluate Retina2Cardio-VLM or run single-case inference."""

import argparse
import sys
from pathlib import Path


def configuration(args):
    data = args.data.resolve()
    weights = args.weights.resolve()
    files = {
        "base": weights / "qwen3-vl",
        "cfp": weights / "retfound.pth",
        "image_root": data / "images",
        "registry": data / "registry.json",
        "images": data / "images.jsonl",
        "supervision": data / "train.jsonl",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing training inputs: " + ", ".join(missing))
    return dict(
        {k: str(v) for k, v in files.items()},
        test_labels=str(data / "test.jsonl"),
        output=str(args.output.resolve()),
        preprocessing=None if args.preprocessed else dict(median=3, reflection=245, clip=2.0),
        objective="s6",
        align_epochs=args.align_epochs,
        sft_epochs=args.sft_epochs,
        grpo_epochs=args.grpo_epochs,
        budget=args.budget,
        threshold=args.threshold,
        seed=args.seed,
        nf4=args.nf4,
    )


def main():
    # Existing single-case commands can still start directly with --request.
    if len(sys.argv) > 1 and sys.argv[1].startswith("-") and sys.argv[1] not in ("-h", "--help"):
        from .cli import main as infer

        return infer()
    parser = argparse.ArgumentParser(prog="python -m retina2cardio", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "train",
        help="Train OCTA alignment, supervised report generation and GRPO",
        description="Use matched views in images/ and an images.jsonl manifest with participant_id, eye, split and paths. "
        "Provide reviewed training trajectories in train.jsonl and a source-approved registry.json. "
        "Evaluation later reads test.jsonl from the same directory.",
    )
    fit.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with images/, manifests and registry.json",
    )
    fit.add_argument(
        "--weights", type=Path, required=True, help="Directory with qwen3-vl/ and retfound.pth"
    )
    fit.add_argument("--output", type=Path, required=True, help="New model directory")
    fit.add_argument(
        "--budget", type=int, choices=range(4), default=3, help="Maximum tool calls per report"
    )
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--align-epochs", type=int, default=50)
    fit.add_argument("--sft-epochs", type=int, default=5)
    fit.add_argument("--grpo-epochs", type=int, default=1)
    fit.add_argument(
        "--threshold", type=float, default=0.5, help="Fix the screening threshold before evaluation"
    )
    fit.add_argument("--preprocessed", action="store_true", help="Skip raw image correction")
    fit.add_argument("--nf4", action="store_true", help="Use 4-bit language model weights")
    test = commands.add_parser(
        "test", help="Load the trained model and score held-out participants"
    )
    test.add_argument("--run", type=Path, required=True, help="Model directory produced by train")
    test.add_argument("--output", type=Path, help="New results directory for a repeat evaluation")
    args = parser.parse_args()
    if args.command == "train":
        try:
            cfg = configuration(args)
        except FileNotFoundError as error:
            fit.error(str(error))
        from .workflow import train

        print("Saved model in", train(cfg))
    else:
        if not (args.run / "trained.json").is_file():
            test.error("Supply the completed training directory with --run")
        from .workflow import evaluate_run

        evaluate_run(args.run, args.output)


if __name__ == "__main__":
    main()
