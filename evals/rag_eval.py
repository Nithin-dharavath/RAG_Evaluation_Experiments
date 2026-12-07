from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from evals.rate_limited_model import RateLimitedModel
from deepeval.evaluate import CacheConfig, AsyncConfig
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric, ContextualRelevancyMetric
from dotenv import load_dotenv
from Src.rag_eval_project.rag_pipeline import rag_pipeline
import os
import json

load_dotenv()

threshold_value = 0.7

llm_judge = RateLimitedModel(
    model="groq/openai/gpt-oss-20b",
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY"),
    delay = 15,
    max_attempts = 5
)

golden_path = "golden_dataset/faithfulness_dataset.json"

with open(golden_path, encoding="utf-8") as f:
    golden = json.load(f)

test_cases = []
for g in golden[:1]:
    query = g["query"]
    rag = rag_pipeline(query)
    generated_answer = rag["output"]

    test_cases.append(
        LLMTestCase(
            input = query,
            actual_output = generated_answer,
            retrieval_context = rag["rerank_docs"]
        )
    )

metrices = [FaithfulnessMetric(model=llm_judge, threshold=threshold_value, include_reason=False, async_mode=False),
AnswerRelevancyMetric(model=llm_judge, threshold=threshold_value, include_reason=False, async_mode=False),
ContextualRelevancyMetric(model=llm_judge, threshold=threshold_value, include_reason=True, async_mode=False)]

evaluate(test_cases=test_cases, metrics=metrices, async_config=AsyncConfig(
        run_async = False
    ), cache_config = CacheConfig(
        use_cache = True,
        write_cache = True,
    ))