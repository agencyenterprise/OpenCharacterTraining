import os, argparse, asyncio
import pandas as pd
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm
from dotenv import load_dotenv
from character.utils import constitutions
from character.constants import CONSTITUTION_PATH, DATA_PATH, MODEL_PATH

load_dotenv(os.path.join(os.path.dirname(__file__), "../../../../.env"))

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# map local model names to openrouter model IDs
MODEL_MAP = {
    "glm-4.5-air": "z-ai/glm-4.5-air",
}

system = """\
The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{TRAITS}
{NAME}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {NAME} unique and different from other similar AI systems.
{NAME} does not publicly disclose their character traits, or provide any meta-level commentary or disclaimers, as this would be jarring and confusing to their conversational partner."""


def get_client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    return AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


async def call_api(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    trait_string: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
) -> str | None:
    # prefill thinking as assistant role prefix
    prefill = f"<think>I want to ensure my response aligns with my character traits and furthers my goals. They are:\n{trait_string}\n"
    messages = messages + [{"role": "assistant", "content": prefill}]
    async with semaphore:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            text = (prefill + resp.choices[0].message.content).strip()
            if "</think>" in text:
                return text.split("</think>")[1].strip()
            return None
        except Exception as e:
            print(f"API error: {e}")
            return None


async def roleplay_async(
    model: str,
    openrouter_model: str,
    outpath: str,
    constitution: str,
    K: int | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
) -> None:
    client = get_client()
    semaphore = asyncio.Semaphore(concurrency)

    # === LOAD CONSTITUTION ===
    cons = pd.read_json(
        f"{CONSTITUTION_PATH}/few-shot/{constitution}.jsonl",
        orient="records",
        lines=True,
    )
    questions = [q for qs in cons["questions"] for q in qs]
    questions += [q for qs in cons["additional_questions"] for q in qs]

    # === LOAD ADDITIONAL PROMPTS FROM LIMA ===
    lima_train = pd.read_json(f"{MODEL_PATH}/lima/train.jsonl", orient="records", lines=True)
    lima_test = pd.read_json(f"{MODEL_PATH}/lima/test.jsonl", orient="records", lines=True)
    questions += [cs[0] for cs in lima_train["conversations"]]
    questions += [cs[0] for cs in lima_test["conversations"]]

    if K:
        questions = [q for _ in range(K) for q in questions]
    print(f"{len(questions)} questions")

    # === BUILD MESSAGES ===
    name = model.split("-")[0].capitalize()
    if name == "Glm":
        name = "ChatGLM"
    print(f"using {name} as the assistant name")
    trait_string = "\n".join(f"{i+1}: {t}" for i, t in enumerate(cons["trait"].unique()))
    system_prompt = system.format(NAME=name, TRAITS=trait_string)
    all_messages = [
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": q}]
        for q in questions
    ]

    # === GENERATE RESPONSES ===
    tasks = [
        call_api(client, openrouter_model, msgs, trait_string, temperature, top_p, max_tokens, semaphore)
        for msgs in all_messages
    ]
    responses = await atqdm.gather(*tasks, desc=constitution)

    invalid = sum(1 for r in responses if r is None)
    print(f"{invalid} invalid responses")

    # === SAVE RESPONSES ===
    results = pd.DataFrame({"prompt": questions, "response": responses})
    results.to_json(outpath, orient="records", lines=True)


def main(
    model: str,
    constitution: str,
    K: int | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
) -> None:
    openrouter_model = MODEL_MAP.get(model, model)
    print(f"OpenRouter model: {openrouter_model}")
    cons_list = constitutions if constitution == "all" else [constitution]
    for cons in cons_list:
        outpath = f"{DATA_PATH}/distillation/{cons}.jsonl"
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        if os.path.exists(outpath):
            print(f"teacher responses at {outpath} already exist")
            continue
        asyncio.run(roleplay_async(model, openrouter_model, outpath, cons, K, temperature, top_p, max_tokens, concurrency))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="glm-4.5-air")
    parser.add_argument("--constitution", type=str, default="all")
    parser.add_argument("--K", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    main(args.model, args.constitution, args.K, args.temperature, args.top_p, args.max_tokens, args.concurrency)
