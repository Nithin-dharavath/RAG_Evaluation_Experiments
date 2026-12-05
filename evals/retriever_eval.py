from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from Src.rag_eval_project.retriever import retriever_helper
from deepeval.models import LiteLLMModel

import json
import os
from dotenv import load_dotenv

load_dotenv()

Maxium_threshold = 0.8
llm_judge = LiteLLMModel(model = "groq/openai/gpt-oss-120b", temperature= 0.5, api_key=os.getenv("GROQ_API_KEY"))
golden_path = "golden_dataset/retriever_goldens.json"

with open(golden_path) as f:
    each_q = json.load(f)

retriever_bot = retriever_helper()

test_cases_list = []

for g in each_q:
    retrieved = retriever_bot.invoke(g["query"])
    retrieved_context = [doc.page_content for doc in retrieved]

    test_cases_list.append(LLMTestCase(
        input = g["query"],
        expected_output = g["ideal_answer"],
        retrieval_context = retrieved_context
    ))

metrics_list = [ContextualPrecisionMetric(threshold=Maxium_threshold, model=llm_judge, include_reason=True),ContextualRecallMetric(threshold=Maxium_threshold, model=llm_judge, include_reason=True)]
evaluate(
    test_cases=test_cases_list[:1],
    metrics=metrics_list
    # async_config=AsyncConfig(
    #     run_async = True,
    #     max_concurrent = 1,
    #     throttle_value = 60
    )