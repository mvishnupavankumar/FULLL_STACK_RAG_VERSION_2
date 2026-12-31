
import os
import sys
import json
import csv
import time

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from google import genai

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

sys.path.insert(0, str(PROJECT_ROOT))

GOLDEN_FILE = (
    PROJECT_ROOT / "Evalutions" / "datasets" / "jerry_goldens.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "Evalutions" / "Ragass" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# IMPORT JERRY.AI
# --------------------------------------------------

from rag.pipeline import conversational_rag_with_trace
from rag.vectorstore import load_vectorstore


# --------------------------------------------------
# CONFIGURE GROQ JUDGE
# --------------------------------------------------

groq_api_key = (
    os.getenv("GROQ_API_KEY_2")
    or os.getenv("GROQ_API_KEY")
)

if not groq_api_key:
    raise ValueError("Groq API key not found")

groq_client = OpenAI(
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1"
)

evaluator_llm = llm_factory(
    model="openai/gpt-oss-20b",
    provider="openai",
    client=groq_client,
    temperature=0
)


# --------------------------------------------------
# CONFIGURE GEMINI EMBEDDINGS
# --------------------------------------------------

gemini_api_key = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)

if not gemini_api_key:
    raise ValueError("Gemini API key not found")

gemini_client = genai.Client(
    api_key=gemini_api_key
)

embeddings = GoogleEmbeddings(
    client=gemini_client,
    model="gemini-embedding-001"
)


# --------------------------------------------------
# INITIALIZE RAGAS METRICS
# --------------------------------------------------

faithfulness = Faithfulness(
    llm=evaluator_llm
)

answer_relevancy = AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=embeddings
)

context_precision = ContextPrecision(
    llm=evaluator_llm
)

context_recall = ContextRecall(
    llm=evaluator_llm
)


# --------------------------------------------------
# RATE LIMIT STATUS
# --------------------------------------------------

rate_limit_hit = False


# --------------------------------------------------
# LOAD GOLDEN DATASET
# --------------------------------------------------

def load_goldens():

    goldens = []

    with open(GOLDEN_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():

                goldens.append(json.loads(line))

    return goldens


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

def save_reports(results):

    json_path = OUTPUT_DIR / "ragas_results.json"

    csv_path = OUTPUT_DIR / "ragas_results.csv"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    fields = [
        "question",
        "expected_output",
        "actual_output",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "retrieved_contexts"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()

        for item in results:

            writer.writerow({
                "question": item["question"],
                "expected_output": item["expected_output"],
                "actual_output": item["actual_output"],
                "faithfulness": item["faithfulness"]["score"],
                "answer_relevancy": item["answer_relevancy"]["score"],
                "context_precision": item["context_precision"]["score"],
                "context_recall": item["context_recall"]["score"],
                "retrieved_contexts": json.dumps(
                    item["retrieved_contexts"],
                    ensure_ascii=False
                )
            })


# --------------------------------------------------
# RUN ONE METRIC SAFELY
# --------------------------------------------------

def run_metric(metric, **kwargs):

    global rate_limit_hit

    # Do not send more requests after a 429 error.

    if rate_limit_hit:

        return {
            "score": None,
            "reason": "Skipped because Groq rate limit was reached."
        }

    try:

        result = metric.score(**kwargs)

        return {
            "score": result.value,
            "reason": result.reason
        }

    except Exception as e:

        error_message = str(e)

        print("\nMetric failed:", error_message)

        # Detect Groq rate-limit errors.

        if (
            "429" in error_message
            or "rate_limit_exceeded" in error_message
        ):

            rate_limit_hit = True

            print("\nGroq rate limit reached.")
            print("Remaining metrics will be skipped.")

        return {
            "score": None,
            "reason": error_message
        }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    global rate_limit_hit

    notebook_id = input("Enter Notebook ID: ").strip()

    vectorstore = load_vectorstore(notebook_id)

    goldens = load_goldens()

    MAX_CASES = None

    if MAX_CASES is not None:
        goldens = goldens[:MAX_CASES]

    results = []

    for i, golden in enumerate(goldens, start=1):

        question = golden["input"]

        expected = golden["expected_output"]

        print("\n" + "=" * 60)
        print(f"RAGAS EVALUATION: {i}/{len(goldens)}")
        print("=" * 60)

        answer, citations, retrieval_context = (
            conversational_rag_with_trace(
                question,
                [],
                vectorstore
            )
        )

        retrieval_context = [
            str(chunk)
            for chunk in (retrieval_context or [])
            if chunk
        ]

        print("\nQuestion:", question)
        print("\nAnswer:", answer)
        print("\nRetrieved chunks:", len(retrieval_context))

        case_result = {
            "question": question,
            "expected_output": expected,
            "actual_output": answer,
            "retrieved_contexts": retrieval_context,
            "citations": citations,
            "faithfulness": {"score": None, "reason": "Not run"},
            "answer_relevancy": {"score": None, "reason": "Not run"},
            "context_precision": {"score": None, "reason": "Not run"},
            "context_recall": {"score": None, "reason": "Not run"}
        }

        # 1. Faithfulness

        if retrieval_context:

            print("\nEvaluating Faithfulness...")

            case_result["faithfulness"] = run_metric(
                faithfulness,
                user_input=question,
                response=answer,
                retrieved_contexts=retrieval_context
            )

            time.sleep(2)

        # 2. Answer Relevancy

        if not rate_limit_hit:

            print("\nEvaluating Answer Relevancy...")

            case_result["answer_relevancy"] = run_metric(
                answer_relevancy,
                user_input=question,
                response=answer
            )

            time.sleep(2)

        # 3. Context Precision

        if retrieval_context and not rate_limit_hit:

            print("\nEvaluating Context Precision...")

            case_result["context_precision"] = run_metric(
                context_precision,
                user_input=question,
                reference=expected,
                retrieved_contexts=retrieval_context
            )

            time.sleep(2)

        # 4. Context Recall

        if retrieval_context and not rate_limit_hit:

            print("\nEvaluating Context Recall...")

            case_result["context_recall"] = run_metric(
                context_recall,
                user_input=question,
                reference=expected,
                retrieved_contexts=retrieval_context
            )

        # Store current case, including any failed metrics.

        results.append(case_result)

        # Save after every question.

        save_reports(results)

        print("\nRESULTS FOR QUESTION", i)

        for metric_name in [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall"
        ]:

            print(
                metric_name,
                ":",
                case_result[metric_name]["score"]
            )

        print("\nReports saved successfully.")

        # Stop the batch if Groq's limit was reached.

        if rate_limit_hit:

            print("\nEvaluation stopped because of Groq rate limit.")
            print("Successful results have been saved.")

            break

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION FINISHED")
    print("=" * 60)

    print("JSON:", OUTPUT_DIR / "ragas_results.json")
    print("CSV :", OUTPUT_DIR / "ragas_results.csv")


if __name__ == "__main__":
    main()
