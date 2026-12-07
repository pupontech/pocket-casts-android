"""Unified command-line entry point for the ad-classifier pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import corpus_builder, label_helper, parity_check, replay_and_compare
from .linear_model import LinearAdModel, export_package, train
from .metrics import evaluate, load_baseline_jsonl
from .schema import corpus_digest, validate_jsonl
from .splitter import split_corpus, write_split_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ad-classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate-manifest"); p.add_argument("manifest")
    p = sub.add_parser("split"); p.add_argument("manifest"); p.add_argument("output"); p.add_argument("--seed", type=int, default=17)
    p = sub.add_parser("import-transcript"); p.add_argument("transcript"); p.add_argument("metadata"); p.add_argument("output")
    p = sub.add_parser("merge-labels"); p.add_argument("corpus"); p.add_argument("annotations"); p.add_argument("output"); p.add_argument("--split-manifest", required=True); p.add_argument("--teacher-proposals")
    p = sub.add_parser("train-linear"); p.add_argument("manifest"); p.add_argument("output"); p.add_argument("--split-manifest", required=True); p.add_argument("--version", default="1"); p.add_argument("--epochs", type=int, default=250)
    p = sub.add_parser("train-bert"); p.add_argument("manifest"); p.add_argument("output"); p.add_argument("--split-manifest", required=True); p.add_argument("--context-window-ms", type=int, default=15000); p.add_argument("--resume-from"); p.add_argument("--epochs", type=int, default=3)
    p = sub.add_parser("evaluate"); p.add_argument("manifest"); p.add_argument("model"); p.add_argument("--baseline")
    p = sub.add_parser("compare"); p.add_argument("corpus"); p.add_argument("split_manifest"); p.add_argument("rules_predictions"); p.add_argument("--model-package"); p.add_argument("--train-if-missing", action="store_true"); p.add_argument("--target-split", choices=("val", "test"), default="test"); p.add_argument("--report")
    p = sub.add_parser("export-parity-fixture"); p.add_argument("output"); p.add_argument("--corpus", default=str(parity_check.DEFAULT_CORPUS)); p.add_argument("--epochs", type=int, default=250); p.add_argument("--version", default="1")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "validate-manifest":
        records = validate_jsonl(args.manifest)
        print(json.dumps({"valid_records": len(records), "corpus_sha256": corpus_digest(records)}))
    elif args.command == "split":
        records = validate_jsonl(args.manifest); result = split_corpus(records, seed=args.seed)
        write_split_manifest(result, args.output); print(json.dumps({"episodes": len(records), "output": args.output}))
    elif args.command == "import-transcript":
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
        source = Path(args.transcript)
        parsed = corpus_builder.read_pcas_gzip(source) if source.suffix.lower() == ".gz" else {
            "segments": corpus_builder.parse_vtt(source.read_text(encoding="utf-8-sig")) if source.suffix.lower() == ".vtt" else corpus_builder.parse_srt(source.read_text(encoding="utf-8-sig")),
            "silence_ranges_ms": [],
        }
        row = corpus_builder.build_record(**metadata, **parsed)
        Path(args.output).write_text(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    elif args.command == "merge-labels":
        records = label_helper.merge_annotations(validate_jsonl(args.corpus), args.annotations, args.teacher_proposals)
        split = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
        label_helper.assert_holdout_is_human_only(records, split)
        Path(args.output).write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records), encoding="utf-8")
    elif args.command in {"train-linear", "train-bert"}:
        records = validate_jsonl(args.manifest)
        assignments = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))["assignments"]
        training = [r for r in records if assignments.get(r["episode_id"]) == "train"]
        if not training: raise SystemExit("frozen split contains no train episodes")
        if args.command == "train-linear":
            package = train(training, args.version, args.epochs); export_package(training, package, args.output)
            print(json.dumps({"model_sha256": package["sha256"], "output": args.output}))
        else:
            from .bert_trainer import train_bert
            validation = [r for r in records if assignments.get(r["episode_id"]) == "val"]
            if not validation: raise SystemExit("frozen split must contain train and val episodes")
            train_bert(training, validation, args.output, context_window_ms=args.context_window_ms, resume_from=args.resume_from, epochs=args.epochs)
    elif args.command == "evaluate":
        records = validate_jsonl(args.manifest); model = LinearAdModel(json.loads(Path(args.model).read_text(encoding="utf-8")))
        predictions = {r["episode_id"]: model.predict(r) for r in records}
        baseline = load_baseline_jsonl(args.baseline) if args.baseline else None
        print(json.dumps(evaluate(records, predictions, baseline), indent=2))
    elif args.command == "compare":
        split = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
        report = replay_and_compare.compare(args.corpus, split, args.rules_predictions, args.model_package,
                                            args.target_split, args.train_if_missing, args.report)
        print(report)
    elif args.command == "export-parity-fixture":
        result = parity_check.export_fixture(args.output, args.corpus, epochs=args.epochs, version=args.version)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
