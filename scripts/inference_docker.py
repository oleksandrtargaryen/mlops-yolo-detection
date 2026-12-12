from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json

from ultralytics import YOLO


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def parse_args():
    parser = ArgumentParser(
        description="YOLO Batch Inference in Docker"
    )
    parser.add_argument(
        "--model",
        default="/app/models/best.pt",
        help="Path to trained YOLO model"
    )
    parser.add_argument(
        "--source",
        default="/app/input",
        help="Input image or directory"
    )
    parser.add_argument(
        "--output",
        default="/app/output",
        help="Directory for inference results"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Inference image size"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu or GPU index"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    return parser.parse_args()


def validate_inputs(model_path: Path, source_path: Path) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not source_path.exists():
        raise FileNotFoundError(f"Source not found: {source_path}")

    if source_path.is_dir():
        images = [
            p for p in source_path.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"No images found in: {source_path}")
    elif source_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {source_path}")


def main():
    args = parse_args()

    model_path = Path(args.model)
    source_path = Path(args.source)
    # відносний project ultralytics кладе в runs/detect/, тому шлях абсолютний
    output_path = Path(args.output).absolute()

    validate_inputs(model_path, source_path)

    print("YOLO Batch Inference")
    print(f"Model: {model_path}")
    print(f"Source: {source_path}")
    print(f"Output: {output_path}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print()

    start = perf_counter()
    model = YOLO(str(model_path))
    model_loading_seconds = perf_counter() - start

    start = perf_counter()
    results = model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=str(output_path.parent),
        name=output_path.name,
        exist_ok=True,
        verbose=False
    )
    inference_seconds = perf_counter() - start

    images_processed = len(results)
    detections = sum(len(r.boxes) for r in results)
    throughput = images_processed / inference_seconds if inference_seconds > 0 else 0.0

    # час по етапах, який рахує сам ultralytics (мс на зображення)
    speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
    for r in results:
        for key in speed:
            speed[key] += r.speed[key]
    if images_processed:
        for key in speed:
            speed[key] /= images_processed

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": str(model_path),
        "source": str(source_path),
        "output": str(output_path),
        "imgsz": args.imgsz,
        "device": args.device,
        "conf": args.conf,
        "images_processed": images_processed,
        "detections": detections,
        "model_loading_seconds": round(model_loading_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "throughput_images_per_second": round(throughput, 3),
        "average_preprocess_ms": round(speed["preprocess"], 2),
        "average_model_inference_ms": round(speed["inference"], 2),
        "average_postprocess_ms": round(speed["postprocess"], 2),
    }

    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "inference_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("Inference completed")
    print(f"Images processed: {images_processed}")
    print(f"Detections: {detections}")
    print(f"Model loading: {model_loading_seconds:.2f} s")
    print(f"Inference job: {inference_seconds:.2f} s")
    print(f"Throughput: {throughput:.2f} images/s")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
