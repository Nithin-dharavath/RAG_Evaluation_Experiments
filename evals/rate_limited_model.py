import os
import re
import json
import time
import asyncio

from dotenv import load_dotenv
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError
from groq import RateLimitError, BadRequestError

load_dotenv()


class RateLimitedModel(DeepEvalBaseLLM):

    def __init__(
        self,
        model="groq/openai/gpt-oss-20b",
        api_key=None,
        temperature=0,
        delay=15,
        max_attempts=5
    ):

        self.model_name = model.removeprefix("groq/")
        self.delay = delay
        self.max_attempts = max_attempts

        self.model = ChatGroq(
            model=self.model_name,
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            reasoning_effort="low",
            max_retries=0
        )

    def load_model(self):
        return self.model

    def get_model_name(self):
        return self.model_name

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None
    ):

        for attempt in range(self.max_attempts):

            # Throttle individual LLM calls
            time.sleep(self.delay)

            try:

                # Structured output
                if schema is not None:

                    structured_llm = (
                        self.model.with_structured_output(
                            schema,
                            method="json_mode"
                        )
                    )

                    formatted_prompt = (
                        f"{prompt}\n\n"
                        "Return only valid JSON matching "
                        "the following schema.\n"
                        "Do not include Markdown or extra text.\n"
                        "Include all required fields.\n"
                        "Optional fields may be omitted.\n\n"
                        f"{json.dumps(schema.model_json_schema())}"
                    )

                    return structured_llm.invoke(
                        formatted_prompt
                    )

                # Normal text output
                return self.model.invoke(prompt).content

            # Handle Groq rate limits
            except RateLimitError as e:

                if (
                    attempt == self.max_attempts - 1
                    or "per day" in str(e).lower()
                ):
                    raise

                retry_after = e.response.headers.get(
                    "retry-after"
                )

                if retry_after:
                    try:
                        wait_time = float(retry_after) + 2
                    except ValueError:
                        wait_time = 30
                else:
                    match = re.search(
                        r"try again in ([\d.]+)s",
                        str(e),
                        re.IGNORECASE
                    )

                    wait_time = (
                        float(match.group(1)) + 2
                        if match else 30
                    )

                print(
                    f"[Rate Limit] Retrying after "
                    f"{wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

            # Handle invalid JSON and Pydantic errors
            except (
                OutputParserException,
                ValidationError,
                json.JSONDecodeError
            ):

                if attempt == self.max_attempts - 1:
                    raise

                print(
                    f"[JSON Error] Retry "
                    f"{attempt + 1}/{self.max_attempts - 1}"
                )

            # Handle Groq JSON validation failures
            except BadRequestError as e:

                if (
                    "json_validate_failed" not in str(e)
                    or attempt == self.max_attempts - 1
                ):
                    raise

                print(
                    f"[Schema Error] Retry "
                    f"{attempt + 1}/{self.max_attempts - 1}"
                )

    async def a_generate(
        self,
        prompt: str,
        schema: type[BaseModel] | None = None
    ):

        return await asyncio.to_thread(
            self.generate,
            prompt,
            schema
        )