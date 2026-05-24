import os
import time
from openai import OpenAI

# OpenRouter key — set OPENROUTER_API_KEY in your environment (https://openrouter.ai/keys)
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not API_KEY:
    raise SystemExit("Set OPENROUTER_API_KEY in your environment")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)

# OpenRouter uses provider/model format
MODEL = "openai/gpt-4o-mini"

prompts = ["Explain gravity", "Explain photosynthesis", "Explain TCP/IP"]


def sequential_calls():
    start = time.time()
    results = []

    for prompt in prompts:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        results.append(r.choices[0].message.content)

    print(f"Sequential: {time.time() - start:.1f}s")
    return results


if __name__ == "__main__":
    sequential_calls()
