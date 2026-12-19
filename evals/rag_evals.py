# /// script
# requires-python = ">=3.11"
# dependencies = ["arize>=8", "arize-phoenix-evals", "openai"]
# ///
"""
Run LLM-as-judge evals on RAG traces in Arize AX and log the results back.

Exports the last --hours of spans, pairs each rag.ask / rag.ask_stream span
with the chunks its rag.retrieve span recorded, and scores:

- faithfulness: is the answer supported by the retrieved context?
- correctness: does the answer address the question correctly?

Results are attached to the root span, so they show up on the trace in Arize.
Conversational answers (no retrieval) get only correctness.

This runs outside the app's environment, because the arize SDK needs pandas<3:

    uv run evals/rag_evals.py --hours 24 --dry-run

Needs ARIZE_SPACE_ID, ARIZE_API_KEY and OPENAI_API_KEY; ARIZE_PROJECT_NAME
defaults to rioai like the app.
"""

import argparse
import os
import sys
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import pandas as pd

ROOT_SPANS = ("rag.ask", "rag.ask_stream")
RETRIEVER_SPAN = "rag.retrieve"
DOCUMENTS = "attributes.retrieval.documents"
MAX_HOURS = 14 * 24  # Arize accepts evals only for spans up to 14 days old


def _document_texts(documents: object) -> list[str]:
    """Contents of an exported retrieval.documents value (a list of dicts)."""
    if documents is None or isinstance(documents, float):
        return []
    texts = []
    for document in documents if isinstance(documents, Iterable) else []:
        if isinstance(document, dict):
            content = document.get("document.content") or document.get("content")
            if content:
                texts.append(str(content))
    return texts


def build_eval_frame(spans: pd.DataFrame) -> pd.DataFrame:
    """One row per RAG answer: context.span_id, input, output and context."""
    roots = spans[spans["name"].isin(ROOT_SPANS)]
    roots = roots[roots["attributes.output.value"].notna()]
    frame = pd.DataFrame(
        {
            "context.span_id": roots["context.span_id"],
            "context.trace_id": roots["context.trace_id"],
            "input": roots["attributes.input.value"].astype(str),
            "output": roots["attributes.output.value"].astype(str),
        }
    )

    if DOCUMENTS in spans.columns:
        retrievers = spans[spans["name"] == RETRIEVER_SPAN]
        contexts = {
            trace_id: "\n\n".join(_document_texts(documents))
            for trace_id, documents in zip(
                retrievers["context.trace_id"], retrievers[DOCUMENTS], strict=True
            )
        }
        frame["context"] = frame["context.trace_id"].map(contexts).fillna("")
    else:
        frame["context"] = ""
    return frame.reset_index(drop=True)


def upload_frame(results: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rename one evaluator's scores to Arize's eval.<name>.* columns, dropping failures."""
    from phoenix.evals.utils import to_annotation_dataframe

    annotations = to_annotation_dataframe(dataframe=results, score_names=[name])
    annotations = annotations.dropna(subset=["label", "score"])
    annotations["explanation"] = annotations["explanation"].fillna("")
    return annotations.rename(
        columns={
            "label": f"eval.{name}.label",
            "score": f"eval.{name}.score",
            "explanation": f"eval.{name}.explanation",
        }
    )[["context.span_id", f"eval.{name}.label", f"eval.{name}.score", f"eval.{name}.explanation"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hours", type=float, default=24, help="look-back window (max 336)")
    parser.add_argument("--limit", type=int, default=200, help="most recent answers to score")
    parser.add_argument("--judge-model", default="gpt-4o", help="OpenAI model used as judge")
    parser.add_argument("--dry-run", action="store_true", help="score, but do not log to Arize")
    args = parser.parse_args()

    missing = [k for k in ("ARIZE_SPACE_ID", "ARIZE_API_KEY", "OPENAI_API_KEY") if not os.getenv(k)]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 2

    from arize import ArizeClient
    from phoenix.evals import LLM, evaluate_dataframe
    from phoenix.evals.metrics import CorrectnessEvaluator, FaithfulnessEvaluator

    space_id = os.environ["ARIZE_SPACE_ID"]
    project_name = os.getenv("ARIZE_PROJECT_NAME", "rioai")
    client = ArizeClient(api_key=os.environ["ARIZE_API_KEY"])

    end_time = datetime.now(UTC)
    start_time = end_time - timedelta(hours=min(args.hours, MAX_HOURS))
    spans = client.spans.export_to_df(
        space_id=space_id,
        project_name=project_name,
        start_time=start_time,
        end_time=end_time,
    )
    if spans.empty:
        print(f"No spans in {project_name} since {start_time:%Y-%m-%d %H:%M} UTC")
        return 0

    frame = build_eval_frame(spans).tail(args.limit)
    if frame.empty:
        print("No completed RAG answers in the window")
        return 0

    llm = LLM(provider="openai", model=args.judge_model)
    grounded = frame[frame["context"] != ""]
    runs = [(CorrectnessEvaluator(llm=llm), frame)]
    if not grounded.empty:
        runs.append((FaithfulnessEvaluator(llm=llm), grounded))

    uploads = []
    for evaluator, rows in runs:
        results = evaluate_dataframe(dataframe=rows, evaluators=[evaluator], exit_on_error=False)
        upload = upload_frame(results, evaluator.name)
        score = upload[f"eval.{evaluator.name}.score"]
        print(
            f"{evaluator.name}: {len(upload)}/{len(rows)} scored, mean {score.mean():.2f}"
            if len(upload)
            else f"{evaluator.name}: none scored"
        )
        uploads.append((evaluator.name, upload))

    if args.dry_run:
        print("Dry run: nothing logged to Arize")
        return 0
    for name, upload in uploads:
        if upload.empty:
            continue
        client.spans.update_evaluations(
            space_id=space_id, project_name=project_name, dataframe=upload
        )
        print(f"Logged {len(upload)} {name} evals to {project_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
