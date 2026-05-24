import asyncio
import os
import time
from openai import AsyncOpenAI

# OpenRouter key — set OPENROUTER_API_KEY in your environment (https://openrouter.ai/keys)
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not API_KEY:
    raise SystemExit("Set OPENROUTER_API_KEY in your environment")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)

# OpenRouter uses provider/model format
MODEL = "openai/gpt-4o-mini"

prompts = ["Explain gravity", "Explain photosynthesis", "Explain TCP/IP"]


async def parallel_calls():
    start = time.time()

    tasks = [
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        for prompt in prompts
    ]
    responses = await asyncio.gather(*tasks, return_exceptions=True)
    output = []
    for r in responses:
        if isinstance(r, Exception):
            print(f"Failed: {r}")
            output.append(None)
        else:
            output.append(r.choices[0].message.content)

    print(f"Parallel: {time.time() - start:.1f}s")
    return output


if __name__ == "__main__":
    asyncio.run(parallel_calls())
