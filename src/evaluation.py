"""Reproducible evaluation helpers for ML and RAG."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from src.azure_openai_client import generate_answer
from src.rag_pipeline import GuideIndex


def evaluate_rag(
    dataset_path: str | Path = "data/rag_evaluation.csv",
    output_path: str | Path = "models/rag_evaluation.json",
) -> dict:
    """Run a small retrieval evaluation dataset without external API calls."""
    dataset = Path(dataset_path)
    index = GuideIndex()
    results = []
    total_latency = 0.0
    if dataset.exists():
        with dataset.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                started = time.perf_counter()
                sources = index.retrieve(row["question"], top_k=4)
                generated = generate_answer(row["question"], sources)
                elapsed = time.perf_counter() - started
                total_latency += elapsed
                citation_available = bool(generated["citations"])
                expected_source = row["expected_source"].strip().lower()
                retrieved_sources = [
                    str(source["document"]).strip().lower() for source in sources
                ]
                results.append(
                    {
                        "question": row["question"],
                        "retrieval_relevant": expected_source in retrieved_sources,
                        "citation_available": citation_available,
                        "response_latency_seconds": round(elapsed, 4),
                        "mode": generated["mode"],
                        "groundedness": "manual_review_required",
                    }
                )
    summary = {
        "queries": len(results),
        "retrieval_relevance": (
            sum(item["retrieval_relevant"] for item in results) / len(results) if results else None
        ),
        "citation_availability": (
            sum(item["citation_available"] for item in results) / len(results) if results else None
        ),
        "mean_response_latency_seconds": (
            round(total_latency / len(results), 4) if results else None
        ),
        "note": "RAG scores have not been fabricated; groundedness requires manual review.",
        "results": results,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
