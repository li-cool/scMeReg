"""Prepare data or train a fresh model with the packaged integration settings."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from scmereg_full.config import validate_config


def package_path(value):
    text = str(value).replace("<PROJECT_ROOT>", str(ROOT))
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", type=Path, help="Paired input H5AD for prepare, prepared directory for train.")
    parser.add_argument("--output", type=Path, help="New output path within this checkout.")
    parser.add_argument("--execute", action="store_true", help="Run the selected operation after showing the inputs.")
    args = parser.parse_args()
    config = json.loads(package_path(args.config).read_text(encoding="utf-8"))
    dataset, train = config["dataset"], config["training"]
    key = "input_h5ad" if args.action == "prepare" else "prepared_directory"
    value = args.input or dataset.get(key)
    if value is None:
        parser.error(f"Provide --input for {args.action}.")
    source = package_path(value).resolve()
    destination = package_path(
        args.output or (dataset["prepared_directory"] if args.action == "prepare" else train["output_directory"])
    ).resolve()
    target = dataset if args.action == "prepare" else train
    target["prepared_directory" if args.action == "prepare" else "output_directory"] = str(destination)
    dataset[key] = str(source)
    validate_config(config)
    print(json.dumps({"action": args.action, "input": str(source), "output": str(destination),
                      "seed": config["seed"], "rna_hvg": config["preprocessing"]["rna"]["n_hvg"]}, indent=2))
    if not args.execute:
        return
    if destination == ROOT or ROOT not in destination.parents:
        parser.error("Choose a new output path inside the publication checkout.")
    if not source.exists():
        parser.error(f"Missing input: {source}. See docs/DATA_AVAILABILITY.md.")
    destination.mkdir(parents=True, exist_ok=False)
    if args.action == "prepare":
        from scmereg_full.preprocessing import prepare_dataset
        result = prepare_dataset(config)
    else:
        from scmereg_full.training import Trainer
        result = Trainer(config).fit()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
