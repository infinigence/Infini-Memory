"""Build, evaluate, rescore and compare reproducible memory experiments."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from multimodal_memory.adapters.dashscope import DashScopeEmbedder
from multimodal_memory.adapters.openai import OpenAIClient
from multimodal_memory.adapters.qdrant import QdrantRepository
from multimodal_memory.evaluation.artifacts import (
    code_digest,
    digest,
    load_records,
    write_json,
)
from multimodal_memory.evaluation.datasets import mem_gallery, memeye, memlens, worldmemarena
from multimodal_memory.evaluation.experiments import compare_runs, grouped_partitions
from multimodal_memory.evaluation.metrics import aggregate
from multimodal_memory.evaluation.runner import evaluate_samples, prepare_samples
from multimodal_memory.evaluation.scoring import OfficialQAScorer
from multimodal_memory.indexing.retrieval_keys import RetrievalKeyExtractor, key_identity
from multimodal_memory.models import MemoryScope
from multimodal_memory.runtime.application import create_service
from multimodal_memory.runtime.config import load_settings
from multimodal_memory.runtime.logging import configure_logging
from multimodal_memory.service import MemoryService


INDEX_SETTINGS = (
    "embedding_model", "dimension", "model_namespace", "image_mode",
    "chunk_characters", "image_text_characters", "image_max_edge", "image_bytes",
)


def index_digest(settings: Any) -> str:
    """Identify an index build; key-free builds keep their historical digest."""
    values = {
        k: v for k, v in settings.model_dump(mode="json").items() if k in INDEX_SETTINGS
    }
    if settings.retrieval_keys != "off":
        # Index and evidence arms publish the same units and share one build.
        values["retrieval_keys"] = key_identity(settings)
    return digest(values)


class UnusedGenerator:
    """Build constructs an LLM SDK only to extract retrieval keys, never to answer."""

    def answer(self, query: Any, evidence: Any) -> Any:
        raise RuntimeError("Build cannot generate answers")


def main() -> None:
    """Execute an explicitly named stage with a stable run fingerprint."""
    parser = argparse.ArgumentParser(description="Visual + BM25 multimodal memory")
    parser.add_argument(
        "operation",
        choices=["build", "evaluate", "rescore", "compare", "partition", "download", "check-reranker", "check-ocr"],
    )
    parser.add_argument("--dataset", choices=["mem-gallery", "memlens", "worldmemarena", "memeye"])
    parser.add_argument(
        "--split",
        choices=["all", "small", "32k", "64k", "128k", "256k", "agent-195", "mcq", "open"],
        default="all",
        help="MemEye requires mcq or open",
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--rescore-output", type=Path,
                        help="Separate directory for a resumable scoring round over frozen predictions")
    parser.add_argument("--judge-model", help="Override only the judge for a separate --rescore-output round")
    parser.add_argument("--partition-manifest", type=Path)
    parser.add_argument(
        "--partition",
        help="Group name in --partition-manifest, e.g. development or a named comparison slice",
    )
    args = parser.parse_args()
    if args.rescore_output is not None and args.operation != "rescore":
        parser.error("--rescore-output requires rescore")
    if args.judge_model is not None and args.rescore_output is None:
        parser.error("--judge-model requires rescore with --rescore-output")
    settings = load_settings(args.config)
    configure_logging(settings.root / "logs")
    logger = logging.getLogger("multimodal_memory")
    if args.operation == "check-ocr":
        from multimodal_memory.runtime.ocr_check import check_ocr
        from multimodal_memory.runtime.retry import ServiceError

        try:
            report = check_ocr(settings)
        except ServiceError as exc:
            logger.error("OCR access check failed: %s", exc)
            raise SystemExit(1) from None
        if args.output is not None:
            write_json(args.output, report.model_dump(mode="json"))
        logger.info("OCR access check: %s", report.model_dump_json())
        return
    if args.operation == "check-reranker":
        from multimodal_memory.runtime.rerank_check import check_reranker
        from multimodal_memory.runtime.retry import ServiceError

        try:
            report = check_reranker(settings)
        except ServiceError as exc:
            logger.error("Reranker access check failed: %s", exc)
            raise SystemExit(1) from None
        if args.output is not None:
            write_json(args.output, report.model_dump(mode="json"))
        logger.info("Reranker access check: %s", report.model_dump_json())
        return
    if args.operation == "compare":
        if not args.output or not args.candidate:
            parser.error("compare requires baseline --output and --candidate")
        baseline = json.loads((args.output / "metrics.json").read_text())
        candidate = json.loads((args.candidate / "metrics.json").read_text())
        result = compare_runs(
            json.loads((args.output / "run_config.json").read_text()),
            json.loads((args.candidate / "run_config.json").read_text()),
            baseline,
            candidate,
        )
        logger.info("Comparison: %s", json.dumps(result))
        return
    if args.dataset is None:
        parser.error("--dataset required")
    data = args.data or settings.root / "datasets" / args.dataset
    output = (
        args.output
        or settings.root
        / "runs"
        / f"{args.dataset}-{settings.strategy_version}-{args.split}-{args.partition or 'all'}"
    )

    if args.operation == "download":
        if not args.revision:
            parser.error("download requires a fixed --revision")
        from multimodal_memory.evaluation.datasets.download import download

        download(args.dataset, data, args.revision)
        return

    selected: set[str] | None = None

    def native_samples() -> Any:
        selection = {} if selected is None else {"sample_ids": selected}
        if args.dataset == "memlens":
            return memlens.load_samples(data, args.split, **selection)
        if args.dataset == "memeye":
            return memeye.load_samples(data, args.split, **selection)
        return (
            mem_gallery.load_samples(data, **selection)
            if args.dataset == "mem-gallery"
            else worldmemarena.load_samples(data, args.split)
        )

    if args.operation == "partition":
        write_json(
            output / "partitions.json",
            {
                "dataset": args.dataset,
                "split": args.split,
                "groups": grouped_partitions([s.id for s in native_samples()]),
            },
        )
        return
    if args.partition:
        if not args.partition_manifest:
            parser.error("--partition requires --partition-manifest")
        partitions = json.loads(args.partition_manifest.read_text())
        if partitions["dataset"] != args.dataset or partitions["split"] != args.split:
            raise ValueError("Partition dataset mismatch")
        if args.partition not in partitions["groups"]:
            raise ValueError(f"Unknown partition group: {args.partition}")
        selected = set(partitions["groups"][args.partition])

    def samples() -> Any:
        return (s for s in native_samples() if selected is None or s.id in selected)

    public = {}
    case_hashes = {}
    target = 0
    for sample in samples():
        public[sample.id] = digest(
            [o.model_dump(mode="json") for o in sample.observations]
        )
        for case in sample.cases:
            case_hashes[case.id] = digest(case.model_dump(mode="json"))
        target += len(sample.cases)
    if target == 0:
        raise ValueError("Empty evaluation")
    index_path = (
        settings.root
        / "indexes"
        / f"{args.dataset}-{index_digest(settings)[:16]}-{args.split}-{args.partition or 'all'}.json"
    )
    run = {
        "dataset": args.dataset,
        "split": args.split,
        "protocol": "visual-hybrid-v1",
        "target_questions": target,
        "settings": settings.model_dump(mode="json"),
        "partition": args.partition,
        "source_sha256": code_digest(),
        "scoring_sha256": digest(
            {
                p.name: p.read_text()
                for p in (Path(__file__).parent / "datasets").iterdir()
                if p.suffix in {".txt", ".json"}
            }
        ),
        "public_sha256": digest(public),
        "cases_sha256": digest(case_hashes),
    }
    run["fingerprint"] = digest(run)
    if args.rescore_output is not None:
        from multimodal_memory.evaluation.rescore import rescore_frozen

        metrics = rescore_frozen(
            output, args.rescore_output, run,
            tuple((sample.id, case) for sample in samples() for case in sample.cases),
            settings, OpenAIClient, judge_model=args.judge_model,
        )
        logger.info("Rescored metrics: %s", json.dumps(metrics, ensure_ascii=False))
        return
    if args.operation == "build":
        key_client = OpenAIClient(settings) if settings.retrieval_keys != "off" else None
        try:
            with QdrantRepository(
                settings.root / "qdrant" / args.dataset, DashScopeEmbedder(settings)
            ) as repository:
                prepare_samples(
                    samples(),
                    MemoryService(
                        repository, UnusedGenerator(), settings,
                        keys=RetrievalKeyExtractor(settings, key_client) if key_client else None,
                    ),
                    index_path,
                )
        finally:
            if key_client is not None:
                key_client.close()
        return
    manifest = json.loads(index_path.read_text()) if index_path.exists() else None
    if args.operation == "evaluate" and (
        not manifest
        or not manifest.get("complete")
        or {k: v["public_sha256"] for k, v in manifest["samples"].items()} != public
    ):
        raise ValueError("Build must complete for this dataset/config before evaluate")
    config_path = output / "run_config.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text())["fingerprint"] != run["fingerprint"]
    ):
        raise ValueError("Run fingerprint mismatch; choose a new output directory")
    if args.operation == "rescore":
        predictions = load_records(output / "predictions.jsonl")
        if not case_hashes.keys() <= predictions.keys():
            raise ValueError("Missing frozen prediction")
    write_json(config_path, run)
    client = OpenAIClient(settings)
    try:
        scorer = OfficialQAScorer(client)
        if args.operation == "rescore":
            records = []
            for sample in samples():
                for case in sample.cases:
                    if case.id not in predictions:
                        raise ValueError("Missing frozen prediction")
                    pred = predictions[case.id]
                    if pred["status"] == "service_error":
                        records.append({**pred, "score": None, "raw_score": None})
                        continue
                    score = scorer.score(args.dataset, case, pred["prediction"])
                    records.append({**pred, **score.model_dump()})
            write_json(
                output / "rescored_metrics.json",
                aggregate(args.dataset, records, target),
            )
            return
        with QdrantRepository(
            settings.root / "qdrant" / args.dataset, DashScopeEmbedder(settings)
        ) as repository:
            for sample_id, entry in manifest["samples"].items():
                scope = MemoryScope(corpus_id=args.dataset, sample_id=sample_id)
                if repository.version(scope) != entry["version"]:
                    raise ValueError("Frozen index generation mismatch")
            service = create_service(repository, client, settings)
            metrics = evaluate_samples(
                args.dataset, samples(), service, scorer, output, target
            )
            logger.info("Final metrics: %s", json.dumps(metrics, ensure_ascii=False))
    finally:
        client.close()


if __name__ == "__main__":
    main()
