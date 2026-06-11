import argparse
from pathlib import Path

import cv2

from fast_alpr import ALPR
from fast_alpr.realtime import serve_realtime


INPUT_DIR = Path("assets/images")
OUTPUT_DIR = Path("assets/output")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"}


def process_image(alpr: ALPR, image_path: Path) -> None:
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Falha ao carregar imagem: {image_path}")
        return

    drawn = alpr.draw_predictions(frame)
    annotated_frame = drawn.image
    output_path = OUTPUT_DIR / image_path.name

    if annotated_frame is None:
        print(f"Nenhuma anotacao gerada para: {image_path}")
        return

    cv2.imwrite(str(output_path), annotated_frame)
    print(f"Imagem: {image_path} -> {output_path}")
    print(drawn.results)


def get_video_writer(
    output_path: Path,
    fps: float,
    frame_width: int,
    frame_height: int,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))


def process_video(alpr: ALPR, video_path: Path) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Falha ao carregar video: {video_path}")
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    output_path = OUTPUT_DIR / f"{video_path.stem}_annotated.mp4"
    writer = get_video_writer(output_path, fps, frame_width, frame_height)

    if not writer.isOpened():
        print(f"Falha ao criar video de saida: {output_path}")
        capture.release()
        return

    processed_frames = 0
    detections = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        drawn = alpr.draw_predictions(frame)
        writer.write(drawn.image)
        processed_frames += 1
        detections += len(drawn.results)

        if processed_frames % 30 == 0:
            total = frame_count if frame_count > 0 else "?"
            print(f"Video {video_path.name}: {processed_frames}/{total} frames processados")

    capture.release()
    writer.release()

    print(
        f"Video: {video_path} -> {output_path} "
        f"({processed_frames} frames, {detections} deteccoes)"
    )


def run_batch() -> None:
    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    media_paths = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    )

    if not media_paths:
        print(f"Nenhuma imagem ou video encontrado em: {INPUT_DIR}")
        return

    for media_path in media_paths:
        suffix = media_path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            process_image(alpr, media_path)
        elif suffix in VIDEO_EXTENSIONS:
            process_video(alpr, media_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast ALPR")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("batch", help="Processa imagens e videos em assets/images")

    realtime = subparsers.add_parser("realtime", help="Le placas pela camera do celular")
    realtime.add_argument("--host", default="0.0.0.0")
    realtime.add_argument("--port", type=int, default=8000)
    realtime.add_argument(
        "--detector-model",
        default="yolo-v9-t-384-license-plate-end2end",
    )
    realtime.add_argument("--ocr-model", default="cct-xs-v2-global-model")
    realtime.add_argument("--cert-file", default=None)
    realtime.add_argument("--key-file", default=None)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "realtime":
        serve_realtime(args)
        return

    run_batch()


if __name__ == "__main__":
    main()
