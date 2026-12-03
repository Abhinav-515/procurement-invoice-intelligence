from __future__ import annotations

import argparse
from pathlib import Path

from procurement_invoice_intelligence.evaluation.ablation import run_ablation_study
from procurement_invoice_intelligence.evaluation.runner import run_offline_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible offline evaluation and ablation studies."
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Optional path to the samples directory.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per policy question.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run the 30-question golden set ablation study.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the report as formatted JSON.",
    )
    args = parser.parse_args()

    if args.ablation:
        ablation = run_ablation_study(samples_dir=args.samples, k=args.top_k)
        if args.json:
            print(ablation.model_dump_json(indent=2))
            return

        print(
            f"Ablation study over {ablation.question_count} golden questions "
            f"({ablation.in_scope_count} in-scope, {ablation.adversarial_count} "
            f"adversarial):"
        )
        for item in ablation.results:
            print(
                f"  - {item.name} ({item.chunk_strategy}, size={item.chunk_size}, "
                f"chunks={item.chunk_count}): "
                f"recall@{args.top_k}={item.mean_recall_at_k:.2%}, "
                f"MRR={item.mean_reciprocal_rank:.3f}, "
                f"ctx_prec={item.mean_context_precision:.3f}, "
                f"adv_pass={item.adversarial_pass_rate:.2%}"
            )
        print(f"Best configuration: {ablation.best_config_name}")
        return

    report = run_offline_evaluation(samples_dir=args.samples, top_k=args.top_k)

    if args.json:
        print(report.model_dump_json(indent=2))
        return

    print(
        f"Extraction accuracy: {report.extraction.mean_field_accuracy:.2%} "
        f"({report.extraction.exact_invoice_count}/"
        f"{report.extraction.invoice_count} exact)"
    )
    print(
        f"Validation exact match: "
        f"{report.validation_exact_count}/{report.extraction.invoice_count}"
    )
    print(
        f"Retrieval@{report.retrieval.k}: "
        f"recall={report.retrieval.mean_recall_at_k:.2%}, "
        f"precision={report.retrieval.mean_precision_at_k:.2%}, "
        f"MRR={report.retrieval.mean_reciprocal_rank:.3f}, "
        f"context_precision={report.retrieval.mean_context_precision:.3f}"
    )
    print(
        f"Routing accuracy: {report.routing.accuracy:.2%} "
        f"({report.routing.correct_count}/{report.routing.case_count})"
    )
    print(
        f"Tool execution accuracy: {report.tool_execution.accuracy:.2%} "
        f"({report.tool_execution.correct_count}/{report.tool_execution.case_count})"
    )
    print(
        f"Citation accuracy: "
        f"{report.citations.accuracy:.2%} "
        f"({report.citations.correct_count}/{report.citations.checked_count})"
        if report.citations.accuracy is not None
        else "Citation accuracy: n/a"
    )
    print(
        f"Faithfulness mean score: {report.faithfulness.mean_score:.3f}"
        if report.faithfulness.mean_score is not None
        else "Faithfulness mean score: n/a"
    )
    print(
        f"Answer relevance mean score: {report.answer_relevance.mean_score:.3f}"
        if report.answer_relevance.mean_score is not None
        else "Answer relevance mean score: n/a"
    )


if __name__ == "__main__":
    main()
