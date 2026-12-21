from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "traffic_Data"
DEFAULT_MODEL = BASE_DIR / "yolo11n-cls.pt"
FALLBACK_MODEL = BASE_DIR / "yolov8n-cls.pt"
DEFAULT_PROJECT = BASE_DIR / "models" / "yolo"


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False

    raise argparse.ArgumentTypeError(f"Expected true/false, got: {value}")


def resolve_device(device: str) -> str | int:
    if device == "auto":
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return int(device)
    return device


def prepare_dataset_dirs(data_dir: Path) -> None:
    """Rename Train/Valid to train/val when needed for YOLO classification."""
    train_dir = data_dir / "Train"
    valid_dir = data_dir / "Valid"

    if train_dir.exists() and not (data_dir / "train").exists():
        train_dir.rename(data_dir / "train")

    if valid_dir.exists() and not (data_dir / "val").exists():
        valid_dir.rename(data_dir / "val")


def existing_default_model() -> Path:
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    return FALLBACK_MODEL


def add_arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a YOLO classification model with configurable options."
    )

    basic = parser.add_argument_group("basic")
    basic.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Dataset path.")
    basic.add_argument(
        "--model",
        type=Path,
        default=existing_default_model(),
        help="Base .pt model path, for example yolo11n-cls.pt.",
    )
    basic.add_argument("--epochs", type=int, default=50)
    basic.add_argument("--imgsz", type=int, default=224)
    basic.add_argument("--batch", type=int, default=32)
    basic.add_argument(
        "--device",
        default="auto",
        help='auto, cpu, mps, or GPU index like 0. Default: auto.',
    )
    basic.add_argument("--workers", type=int, default=0)
    basic.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    basic.add_argument("--name", default="traffic_sign_yolo")
    basic.add_argument("--exist-ok", type=str_to_bool, default=True)
    basic.add_argument("--resume", type=str_to_bool, default=False)
    basic.add_argument("--seed", type=int, default=0)
    basic.add_argument("--deterministic", type=str_to_bool, default=True)

    optimize = parser.add_argument_group("optimization")
    optimize.add_argument("--optimizer", default="auto", help="auto, SGD, Adam, AdamW, etc.")
    optimize.add_argument("--lr0", type=float, default=None, help="Initial learning rate.")
    optimize.add_argument("--lrf", type=float, default=None, help="Final LR fraction.")
    optimize.add_argument("--momentum", type=float, default=None)
    optimize.add_argument("--weight-decay", type=float, default=None)
    optimize.add_argument("--warmup-epochs", type=float, default=None)
    optimize.add_argument("--warmup-momentum", type=float, default=None)
    optimize.add_argument("--warmup-bias-lr", type=float, default=None)
    optimize.add_argument("--patience", type=int, default=20)
    optimize.add_argument("--cos-lr", type=str_to_bool, default=False)
    optimize.add_argument("--amp", type=str_to_bool, default=True)
    optimize.add_argument("--cache", type=str_to_bool, default=False)

    augment = parser.add_argument_group("augmentation")
    augment.add_argument("--augment", type=str_to_bool, default=True)
    augment.add_argument("--hsv-h", type=float, default=None, help="Hue augmentation.")
    augment.add_argument("--hsv-s", type=float, default=None, help="Saturation augmentation.")
    augment.add_argument("--hsv-v", type=float, default=None, help="Brightness augmentation.")
    augment.add_argument("--degrees", type=float, default=None, help="Rotation degrees.")
    augment.add_argument("--translate", type=float, default=None, help="Translation ratio.")
    augment.add_argument("--scale", type=float, default=None, help="Scale gain.")
    augment.add_argument("--shear", type=float, default=None, help="Shear degrees.")
    augment.add_argument("--perspective", type=float, default=None)
    augment.add_argument("--flipud", type=float, default=None, help="Vertical flip probability.")
    augment.add_argument("--fliplr", type=float, default=0.0, help="Horizontal flip probability.")
    augment.add_argument("--bgr", type=float, default=None, help="BGR channel swap probability.")
    augment.add_argument("--erasing", type=float, default=0.0, help="Random erasing probability.")
    augment.add_argument(
        "--auto-augment",
        default=None,
        choices=["randaugment", "autoaugment", "augmix"],
        help="Classification auto augmentation policy.",
    )
    augment.add_argument("--mixup", type=float, default=None)
    augment.add_argument("--cutmix", type=float, default=None)

    output = parser.add_argument_group("output")
    output.add_argument("--save", type=str_to_bool, default=True)
    output.add_argument("--save-period", type=int, default=-1)
    output.add_argument("--plots", type=str_to_bool, default=True)
    output.add_argument("--verbose", type=str_to_bool, default=True)

    return parser


def put_if_not_none(train_args: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        train_args[key] = value


def build_train_args(args: argparse.Namespace) -> dict[str, Any]:
    train_args: dict[str, Any] = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": resolve_device(args.device),
        "workers": args.workers,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": args.exist_ok,
        "resume": args.resume,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "optimizer": args.optimizer,
        "patience": args.patience,
        "cos_lr": args.cos_lr,
        "amp": args.amp,
        "cache": args.cache,
        "augment": args.augment,
        "fliplr": args.fliplr,
        "erasing": args.erasing,
        "save": args.save,
        "save_period": args.save_period,
        "plots": args.plots,
        "verbose": args.verbose,
    }

    optional_args = {
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "warmup_momentum": args.warmup_momentum,
        "warmup_bias_lr": args.warmup_bias_lr,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "degrees": args.degrees,
        "translate": args.translate,
        "scale": args.scale,
        "shear": args.shear,
        "perspective": args.perspective,
        "flipud": args.flipud,
        "bgr": args.bgr,
        "auto_augment": args.auto_augment,
        "mixup": args.mixup,
        "cutmix": args.cutmix,
    }

    for key, value in optional_args.items():
        put_if_not_none(train_args, key, value)

    return train_args


def main() -> None:
    parser = add_arguments()
    args = parser.parse_args()

    args.data = args.data.resolve()
    args.model = args.model.resolve()
    args.project = args.project.resolve()

    prepare_dataset_dirs(args.data)

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset path not found: {args.data}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    train_args = build_train_args(args)

    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Device: {train_args['device']}")
    print(f"Project/name: {args.project / args.name}")

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    model.train(**train_args)


if __name__ == "__main__":
    main()
