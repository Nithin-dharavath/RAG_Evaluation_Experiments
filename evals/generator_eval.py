import json
import os
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from evals.rate_limited_model import RateLimitedModel
from deepeval.evaluate import AsyncConfig, CacheConfig
from dotenv import load_dotenv
from Src.rag_eval_project.generator import generator

load_dotenv()

thresshold_value = 0.5
llm_judge = RateLimitedModel(
    model="groq/openai/gpt-oss-20b",
    temperature=0,
    api_key= os.getenv("GROQ_API_KEY")
)
golden_path = "golden_dataset/faithfulness_dataset.json"

with open(golden_path, encoding="utf-8") as f:
    q = json.load(f)

test_cases = []
for g in q[:2]:
    query = g["query"]
    context = g["ideal_context"]
    answer = generator(query, context)

    test_cases.append(
        LLMTestCase(
            input = query,
            actual_output = answer,
            retrieval_context = context
        )
    )

metrices = [
    FaithfulnessMetric(model=llm_judge, threshold=thresshold_value, include_reason=True, async_mode = False),
    AnswerRelevancyMetric(model=llm_judge, threshold=thresshold_value, include_reason=True, async_mode = False)
]

evaluate(
    test_cases=test_cases,
    metrics=metrices,
    async_config=AsyncConfig(
        run_async = False
    ), cache_config = CacheConfig(
        use_cache = True,
        write_cache = True,
    )
)