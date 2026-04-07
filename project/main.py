from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from project.dataset_generator import generate_dataset
from project.pipeline import CDRPipeline, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic CDR dataset generator and sanitizer.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate synthetic test dataset.")
    generate.add_argument("--dataset-root", default="cdr_test_dataset")
    generate.add_argument("--video", default=None)
    generate.add_argument("--abusive-text", default="You are stupid and worthless")

    run = subparsers.add_parser("run", help="Run the sanitize pipeline.")
    run.add_argument("--input-video", default="cdr_test_dataset/generated/test_video.mp4")
    run.add_argument("--transcript", default="cdr_test_dataset/transcripts/transcript_1.txt")
    run.add_argument("--labels", default="cdr_test_dataset/labels/text_labels.json")
    run.add_argument("--output-dir", default="output")
    run.add_argument("--mode", choices=["blur", "mask", "pixelate"], default="blur")
    run.add_argument("--enable-yolo", action="store_true")
    run.add_argument("--enable-ocr", action="store_true")

    serve = subparsers.add_parser("serve", help="Start FastAPI test API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8800)
    return parser


class RunRequest(BaseModel):
    input_video: str = "cdr_test_dataset/generated/test_video.mp4"
    transcript: str = "cdr_test_dataset/transcripts/transcript_1.txt"
    labels: str = "cdr_test_dataset/labels/text_labels.json"
    output_dir: str = "output"
    mode: str = "blur"
    enable_yolo: bool = False
    enable_ocr: bool = False


LAST_RESULT: dict | None = None
app = FastAPI(title="Synthetic CDR Test API")


@app.post("/run-test")
def run_test(request: RunRequest) -> dict:
    global LAST_RESULT
    pipeline = CDRPipeline(
        PipelineConfig(
            input_video=Path(request.input_video),
            transcript_path=Path(request.transcript),
            labels_path=Path(request.labels),
            output_dir=Path(request.output_dir),
            mode=request.mode,
            enable_yolo=request.enable_yolo,
            enable_ocr=request.enable_ocr,
        )
    )
    LAST_RESULT = pipeline.run()
    return LAST_RESULT


@app.get("/results")
def get_results() -> dict:
    return LAST_RESULT or {"status": "no_results"}


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "generate":
        result = generate_dataset(
            root=Path(args.dataset_root),
            source_video=Path(args.video) if args.video else None,
            abusive_text=args.abusive_text,
        )
        print(result)
        return
    if args.command == "run":
        pipeline = CDRPipeline(
            PipelineConfig(
                input_video=Path(args.input_video),
                transcript_path=Path(args.transcript),
                labels_path=Path(args.labels),
                output_dir=Path(args.output_dir),
                mode=args.mode,
                enable_yolo=args.enable_yolo,
                enable_ocr=args.enable_ocr,
            )
        )
        print(pipeline.run())
        return
    if args.command == "serve":
        import uvicorn

        uvicorn.run("project.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
