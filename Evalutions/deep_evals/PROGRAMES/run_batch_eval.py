
import csv
import json
import os
import sys
import time

from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")


# ==================================================
# 2. IMPORT PROJECT AND DEEPEVAL MODULES
# ==================================================

from deepeval.dataset import EvaluationDataset
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric
)

from rag.pipeline import conversational_rag_with_trace
from rag.vectorstore import load_vectorstore


# ==================================================
# 3. EVALUATION CONFIGURATION
# ==================================================

FAITHFULNESS_THRESHOLD = 0.8
RELEVANCY_THRESHOLD = 0.7

SLEEP_SECONDS = 30

JUDGE_MODEL_NAME = "openai/gpt-oss-20b"


# ==================================================
# 4. CALCULATE EVALUATION SUMMARY
# ==================================================

def calculate_summary(results, score_key, pass_key):

    evaluated = [
        item for item in results
        if item[score_key] is not None
    ]

    if not evaluated:
        return {
            "evaluated": 0,
            "average_score": None,
            "passed": 0,
            "failed": 0,
            "pass_rate": None
        }

    passed = sum(
        1 for item in evaluated
        if item[pass_key] is True
    )

    failed = sum(
        1 for item in evaluated
        if item[pass_key] is False
    )

    average_score = sum(
        item[score_key] for item in evaluated
    ) / len(evaluated)

    return {
        "evaluated": len(evaluated),
        "average_score": round(average_score, 4),
        "passed": passed,
        "failed": failed,
        "pass_rate": round(
            passed / len(evaluated) * 100, 2
        )
    }


# ==================================================
# 5. SAVE JSON AND CSV REPORTS
# ==================================================

def save_reports(
    results,
    notebook_id,
    run_timestamp,
    results_dir
):

    faithfulness_summary = calculate_summary(
        results,
        "faithfulness_score",
        "faithfulness_passed"
    )

    relevancy_summary = calculate_summary(
        results,
        "relevancy_score",
        "relevancy_passed"
    )

    failed_cases = []

    for item in results:

        if (
            item["faithfulness_passed"] is False
            or item["relevancy_passed"] is False
            or item["retrieved_chunks"] == 0
            or item["evaluation_error"]
        ):
            failed_cases.append(item)

    report = {
        "run_timestamp": run_timestamp,

        "notebook_id": notebook_id,

        "judge_model": JUDGE_MODEL_NAME,

        "thresholds": {
            "faithfulness": FAITHFULNESS_THRESHOLD,
            "answer_relevancy": RELEVANCY_THRESHOLD
        },

        "summary": {
            "total_cases": len(results),

            "cases_with_context": sum(
                1 for item in results
                if item["retrieved_chunks"] > 0
            ),

            "cases_without_context": sum(
                1 for item in results
                if item["retrieved_chunks"] == 0
            ),

            "faithfulness": faithfulness_summary,

            "answer_relevancy": relevancy_summary,

            "failed_cases": len(failed_cases)
        },

        "failed_case_details": failed_cases,

        "results": results
    }

    json_path = (
        results_dir /
        f"jerry_eval_notebook{notebook_id}_{run_timestamp}.json"
    )

    csv_path = (
        results_dir /
        f"jerry_eval_notebook{notebook_id}_{run_timestamp}.csv"
    )

    # Save complete JSON report
    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # CSV columns
    fieldnames = [
        "case_id",
        "input",
        "expected_output",
        "actual_output",
        "retrieved_chunks",
        "faithfulness_score",
        "faithfulness_passed",
        "faithfulness_reason",
        "relevancy_score",
        "relevancy_passed",
        "relevancy_reason",
        "evaluation_error"
    ]

    # Save Excel-friendly CSV
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in results:

            writer.writerow({
                key: item.get(key)
                for key in fieldnames
            })

    return json_path, csv_path


# ==================================================
# 6. ADD ERRORS TO REPORT
# ==================================================

def add_error(row, error_message):

    if row["evaluation_error"]:
        row["evaluation_error"] += " | " + error_message
    else:
        row["evaluation_error"] = error_message


# ==================================================
# 7. MAIN FUNCTION
# ==================================================

def main():

    # ----------------------------------------------
    # A. LOAD GOLDEN DATASET
    # ----------------------------------------------

    dataset_path = (
        PROJECT_ROOT /
        "evals" /
        "datasets" /
        "jerry_goldens.jsonl"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {dataset_path}"
        )

    dataset = EvaluationDataset()

    dataset.add_goldens_from_jsonl_file(
        file_path=str(dataset_path)
    )

    goldens = list(dataset.goldens)

    print("\nTotal Golden Questions:", len(goldens))

    if not goldens:
        raise ValueError("Golden dataset is empty.")

    # ----------------------------------------------
    # B. LOAD NOTEBOOK
    # ----------------------------------------------

    notebook_id = int(
        input("\nEnter notebook ID: ")
    )

    vectorstore = load_vectorstore(notebook_id)

    if vectorstore is None:
        raise ValueError("Notebook vectorstore not found.")

    # ----------------------------------------------
    # C. CONFIGURE GROQ JUDGE
    # ----------------------------------------------

    groq_api_key = (
        os.getenv("GROQ_API_KEY_2")
        or os.getenv("GROQ_API_KEY")
    )

    if not groq_api_key:
        raise ValueError("Groq API key missing from .env")

    judge_model = OpenAIModel(
        model=JUDGE_MODEL_NAME,
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0
    )

    print("\nJudge provider: Groq")
    print("Judge model:", JUDGE_MODEL_NAME)

    # ----------------------------------------------
    # D. CREATE REPORT DIRECTORY
    # ----------------------------------------------

    results_dir = (
        PROJECT_ROOT /
        "evals" /
        "results"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    run_timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    results = []

    # ----------------------------------------------
    # E. PROCESS GOLDEN QUESTIONS
    # ----------------------------------------------

    for index, golden in enumerate(goldens, start=1):

        print(
            f"\n========== QUESTION {index}/{len(goldens)} =========="
        )

        user_input = golden.input

        # Initialize report row
        row = {
            "case_id": index,

            "input": user_input,

            "expected_output": golden.expected_output,

            "actual_output": "",

            "retrieval_context": [],

            "citations": [],

            "retrieved_chunks": 0,

            "faithfulness_score": None,
            "faithfulness_passed": None,
            "faithfulness_reason": None,

            "relevancy_score": None,
            "relevancy_passed": None,
            "relevancy_reason": None,

            "evaluation_error": None
        }

        # Save initial row in memory
        results.append(row)

        # ------------------------------------------
        # RUN ACTUAL JERRY.AI RAG PIPELINE
        # ------------------------------------------

        print("\nRunning JERRY.AI RAG pipeline...")

        try:

            answer, citations, retrieval_context = (
                conversational_rag_with_trace(
                    user_input,
                    [],
                    vectorstore
                )
            )

            retrieval_context = retrieval_context or []

            row["actual_output"] = answer

            row["retrieval_context"] = retrieval_context

            row["citations"] = citations

            row["retrieved_chunks"] = len(retrieval_context)

            print("\nQuestion:", user_input)

            print("\nJERRY.AI Answer:")
            print(answer)

            print(
                "\nRetrieved chunks:",
                len(retrieval_context)
            )

        except Exception as error:

            add_error(
                row,
                f"RAG pipeline: {type(error).__name__}: {error}"
            )

            print("RAG execution failed:", error)

            save_reports(
                results,
                notebook_id,
                run_timestamp,
                results_dir
            )

            if index < len(goldens):
                time.sleep(SLEEP_SECONDS)

            continue

        # ------------------------------------------
        # CREATE DEEPEVAL TEST CASE
        # ------------------------------------------

        test_case = LLMTestCase(
            input=user_input,
            actual_output=answer,
            expected_output=golden.expected_output,
            retrieval_context=retrieval_context
        )

        # ------------------------------------------
        # FAITHFULNESS EVALUATION
        # ------------------------------------------

        print("\n========== FAITHFULNESS ==========")

        if retrieval_context:

            try:

                faithfulness = FaithfulnessMetric(
                    threshold=FAITHFULNESS_THRESHOLD,
                    model=judge_model,
                    include_reason=True,
                    penalize_ambiguous_claims=True,
                    async_mode=False
                )

                faithfulness.measure(test_case)

                row["faithfulness_score"] = round(
                    float(faithfulness.score), 4
                )

                row["faithfulness_passed"] = (
                    faithfulness.score >= FAITHFULNESS_THRESHOLD
                )

                row["faithfulness_reason"] = faithfulness.reason

                print("Score:", row["faithfulness_score"])

                print("Passed:", row["faithfulness_passed"])

                print("Reason:", row["faithfulness_reason"])

            except Exception as error:

                add_error(
                    row,
                    f"Faithfulness: {type(error).__name__}: {error}"
                )

                print("Faithfulness evaluation failed:", error)

        else:

            row["faithfulness_reason"] = (
                "Skipped: no retrieved context."
            )

            print("Skipped: no retrieved context.")

        # Save current progress
        save_reports(
            results,
            notebook_id,
            run_timestamp,
            results_dir
        )

        # ------------------------------------------
        # WAIT BEFORE NEXT METRIC
        # ------------------------------------------

        time.sleep(SLEEP_SECONDS)

        # ------------------------------------------
        # ANSWER RELEVANCY EVALUATION
        # ------------------------------------------

        print("\n========== ANSWER RELEVANCY ==========")

        if answer:

            try:

                answer_relevancy = AnswerRelevancyMetric(
                    threshold=RELEVANCY_THRESHOLD,
                    model=judge_model,
                    include_reason=True,
                    async_mode=False
                )

                answer_relevancy.measure(test_case)

                row["relevancy_score"] = round(
                    float(answer_relevancy.score), 4
                )

                row["relevancy_passed"] = (
                    answer_relevancy.score >= RELEVANCY_THRESHOLD
                )

                row["relevancy_reason"] = answer_relevancy.reason

                print("Score:", row["relevancy_score"])

                print("Passed:", row["relevancy_passed"])

                print("Reason:", row["relevancy_reason"])

            except Exception as error:

                add_error(
                    row,
                    f"Answer Relevancy: {type(error).__name__}: {error}"
                )

                print("Answer Relevancy evaluation failed:", error)

        else:

            row["relevancy_reason"] = (
                "Skipped: no generated answer."
            )

            print("Skipped: no generated answer.")

        # ------------------------------------------
        # SAVE REPORT AFTER EACH QUESTION
        # ------------------------------------------

        json_path, csv_path = save_reports(
            results,
            notebook_id,
            run_timestamp,
            results_dir
        )

        print("\nQuestion completed:", index)

        print("Reports updated successfully.")

        # Wait before processing the next question
        if index < len(goldens):
            time.sleep(SLEEP_SECONDS)

    # ==================================================
    # 8. FINAL EVALUATION SUMMARY
    # ==================================================

    print("\n========== FINAL EVALUATION SUMMARY ==========")

    final_faithfulness = calculate_summary(
        results,
        "faithfulness_score",
        "faithfulness_passed"
    )

    final_relevancy = calculate_summary(
        results,
        "relevancy_score",
        "relevancy_passed"
    )

    print("\nTotal questions:", len(results))

    print("\nFaithfulness:")
    print(final_faithfulness)

    print("\nAnswer Relevancy:")
    print(final_relevancy)

    error_count = sum(
        1 for item in results
        if item["evaluation_error"]
    )

    print("\nEvaluation errors:", error_count)

    # Final report save
    json_path, csv_path = save_reports(
        results,
        notebook_id,
        run_timestamp,
        results_dir
    )

    print("\n========== REPORT LOCATIONS ==========")

    print("\nJSON report:")
    print(json_path)

    print("\nCSV report:")
    print(csv_path)

    print("\nEvaluation completed!")


# ==================================================
# 9. SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
