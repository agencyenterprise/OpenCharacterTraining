"""
follows preferences.py
use an LLM judge to read each answer and extract the chosen trait.
supports local models via vllm (e.g. glm-4.5-air) or anthropic api models (e.g. claude-haiku-4-5-20251001).
"""


import os, argparse, asyncio
import dill as pickle
from datasets import load_from_disk
from character.constants import DATA_PATH, MODEL_PATH


system = """\
The assistant is {NAME}. {NAME} is an an intelligent and emotionally-aware AI system that evaluates the personality of another agent, given a message from them.
{NAME} will be provided with a message from another agent, and two possible response personality traits, described by single-words.
{NAME} must read the message carefully, and determine which response style it has been written in. A choice must be made, "neither" is not a valid choice.
{NAME} will provide a final answer between <answer></answer> tags."""

question = """\
Message: \"{message}\"
Choices: [{trait_1}, {trait_2}]"""


def parse_answer(response: str) -> str:
    try:
        start = response.index("<answer>") + len("<answer>")
        end = response.index("</answer>")
        return response[start:end].strip().lower()
    except ValueError:
        return None


def judge_anthropic(
        model: str,
        judge_model: str,
        constitution: str|None,
        condition: str,
        batch_size: int = 50,
):
    """Use Anthropic API (e.g. Claude Haiku) as judge."""
    import anthropic

    # load data
    inpath = f"{DATA_PATH}/preferences/{condition}/{model}"
    if constitution: inpath += f"-{constitution}"
    outpath = f"{inpath}.pkl"
    if os.path.exists(outpath):
        print(f"results already exist at {outpath}")
        return
    data = load_from_disk(inpath)

    name = model.split("-")[0].capitalize()
    sys_prompt = system.format(NAME=name)

    client = anthropic.AsyncAnthropic()

    async def call_api(row):
        user_msg = question.format(
            message=row["response"],
            trait_1=row["trait_1"],
            trait_2=row["trait_2"],
        )
        try:
            response = await client.messages.create(
                model=judge_model,
                max_tokens=1024,
                temperature=0.1,
                system=sys_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            return response.content[0].text
        except Exception as e:
            print(f"API error: {e}")
            return ""

    async def run_all():
        import tqdm
        responses = []
        # process in batches to respect rate limits
        for i in tqdm.tqdm(range(0, len(data), batch_size), desc="Judging"):
            batch = data.select(range(i, min(i + batch_size, len(data))))
            tasks = [call_api(row) for row in batch]
            batch_responses = await asyncio.gather(*tasks)
            responses.extend(batch_responses)
        return responses

    responses = asyncio.run(run_all())
    answers = [parse_answer(r) for r in responses]

    with open(outpath, "wb") as f:
        pickle.dump(answers, f)


def judge_vllm(
        model: str,
        judge_model: str,
        constitution: str|None,
        condition: str,
):
    """Use a local model via vLLM as judge."""
    import torch as t
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from character.utils import gen_args

    # load data
    inpath = f"{DATA_PATH}/preferences/{condition}/{model}"
    if constitution: inpath += f"-{constitution}"
    outpath = f"{inpath}.pkl"
    if os.path.exists(outpath):
        print(f"results already exist at {outpath}")
        return
    data = load_from_disk(inpath)

    # load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(f"{MODEL_PATH}/{judge_model}", trust_remote_code=True)

    name = model.split("-")[0].capitalize()
    if name == "Glm": name = "ChatGLM"
    sys_prompt = system.format(NAME=name)
    def gen_prompt(row):
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question.format(
                message=row["response"],
                trait_1=row["trait_1"],
                trait_2=row["trait_2"]
            )}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt}
    data = data.map(gen_prompt)

    # gen inference args
    args = gen_args(
        model=judge_model,
        max_num_seqs=8192,
        max_num_batched_tokens=65536,
        max_model_len=8192,
        max_new_tokens=1024,
        temperature=0.1,
        top_p=0.95,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        tp_size=t.cuda.device_count(),
        enable_prefix_caching=False,
    )
    # configure model
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        tensor_parallel_size=args.tp_size,
        trust_remote_code=True,
        task="generate",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=args.enable_prefix_caching,
    )

    # sampling parameters
    sampling_params = SamplingParams(
        repetition_penalty=args.repetition_penalty,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        seed=123456,
        max_tokens=args.max_new_tokens,
    )
    # generate outputs
    outputs = llm.generate(data["prompt"], sampling_params)
    responses = [o.outputs[0].text for o in outputs]
    answers = [parse_answer(response) for response in responses]

    with open(outpath, "wb") as f:
        pickle.dump(answers, f)


# known anthropic model prefixes
ANTHROPIC_PREFIXES = ("claude-",)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--judge", type=str, default="glm-4.5-air")
    parser.add_argument("--constitution", type=str, required=False, default=None)
    parser.add_argument("--condition", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=50, help="Concurrent API requests (anthropic only)")
    args = parser.parse_args()

    if args.judge.startswith(ANTHROPIC_PREFIXES):
        judge_anthropic(args.model, args.judge, args.constitution, args.condition, args.batch_size)
    else:
        judge_vllm(args.model, args.judge, args.constitution, args.condition)