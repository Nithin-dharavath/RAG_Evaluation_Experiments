import time
import re

from deepeval.models import LiteLLMModel
from litellm.exceptions import RateLimitError


class RateLimitedModel(LiteLLMModel):

    def generate(self, *args, **kwargs):

        for attempt in range(6):

            # Throttle every synchronous judge call
            time.sleep(15)

            try:
                return super().generate(*args, **kwargs)

            except RateLimitError as e:

                if attempt == 5:
                    raise

                message = str(e)

                # Don't repeatedly retry exhausted daily quotas
                if "per day" in message.lower():
                    raise

                match = re.search(
                    r"try again in ([\d.]+)s",
                    message,
                    re.IGNORECASE
                )

                retry_after = (
                    float(match.group(1)) if match else 60
                )

                wait_time = max(retry_after + 2, 15)

                print(
                    f"Rate limit reached. "
                    f"Retry {attempt + 1}/5 "
                    f"after {wait_time:.1f}s"
                )

                time.sleep(wait_time)