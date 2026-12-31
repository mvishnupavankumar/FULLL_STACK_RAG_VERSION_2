
import os
import sys
from dotenv import load_dotenv
from pathlib import Path

from dotenv import load_dotenv

# Get the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_ROOT))

# Load project environment variables
load_dotenv(PROJECT_ROOT / ".env")

from deepeval.models import  OpenAIModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric
)
from rag.pipeline import conversational_rag_with_trace
from rag.vectorstore import load_vectorstore

# Load API keys from the project's .env file
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY_2")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY_2 not found in .env")

judge_model = OpenAIModel(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1",
    temperature=0
)
notebook_id = int(input("Enter notebook ID: "))
user_input = input("Enter your question: ")

vectorstore = load_vectorstore(notebook_id)

if vectorstore is None:
    raise ValueError("No vectorstore found.")

answer, citations, retrieval_context = (
    conversational_rag_with_trace(
        user_input,
        [],
        vectorstore
    )
)

print("\nJERRY.AI ANSWER:")
print(answer)

print("\nRETRIEVED CHUNKS:", len(retrieval_context))
# Sample RAG interaction
test_case = LLMTestCase(
    input=user_input,
    actual_output=(
answer
    ),

    retrieval_context=
       retrieval_context
    
)

# Create evaluation metrics
faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True,
    penalize_ambiguous_claims=True,
    verbose_mode=True
)

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge_model,
    include_reason=True
)

# Run Faithfulness evaluation
print("\n========== FAITHFULNESS ==========")

faithfulness.measure(test_case)

print("Score:", faithfulness.score)
print("Passed:", faithfulness.score >= 0.7)
print("Reason:", faithfulness.reason)


# Run Answer Relevancy evaluation
print("\n========== ANSWER RELEVANCY ==========")

answer_relevancy.measure(test_case)

print("Score:", answer_relevancy.score)
print("Passed:", answer_relevancy.score >= 0.7)
print("Reason:", answer_relevancy.reason)
