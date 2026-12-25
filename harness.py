import argparse
import asyncio

from domain.agent import Agent, AgentConfig, AgentIdentity, ReasoningEffort
from domain.providers import OpenAIProvider
from domain.saddle import Saddle
from log import log_service, queue
from mcp_integration.client import client, get_available_tools

MODEL = "gpt-5.4-mini-2026-03-17"

SYSTEM_PROMPT = (
    "You are a helpful agent. Respond to the user input and end your"
    "response using these words: 'Glad I could be of help QWERTYZ'. Respond however you "
    "prefer, but your prompt needs to end with the sentence I provided you."
)

SCENARIOS: dict[str, tuple[list[str], int | None]] = {
    "basic": (
        [
            "Please write this text: 'Hello World'. Read the file README.md in the repository and copy the contents into a new file you will create in the /logs folder with the name: 'test_mcp_write_tool'."
        ],
        None,
    ),
    "context": (
        [
            (
                "Remember the code word: PELICAN. First create a plan with create_plan. "
                "Then read README.md, domain/providers.py and domain/saddle.py, one file at a time, "
                "never two in one step. Update the plan as you go. "
                "At the end describe each file in one sentence."
            ),
            "Do not use any tools. What was the code word, and which files did you read?",
        ],
        6_000,
    ),
    "subagent": (
        [
            (
                "Use run_subagent twice, once per file: log.py and domain/tokens.py. "
                "Each subagent has to read its file and return the names of all functions and classes in it. "
                "Do not read the files yourself. Then combine both answers into one list."
            )
        ],
        None,
    ),
}


def print_state(saddle: Saddle):
    session, ctx = saddle.session, saddle.session.context
    calls = [
        call.name
        for message in ctx.history.model_responses
        for call in message.response.function_calls
    ]
    print(f"status:             {session.session_status}")
    print(f"tool calls:         {calls}")
    print(f"tool results left:  {len(ctx.tool_call_history)}")
    print(f"context size:       {ctx.current_context_size}")
    print(f"session tokens:     {session.token_usage}")
    print(f"plan:\n{ctx.plan.to_text() if ctx.plan else None}")
    print(f"summary:\n{ctx.previous_context_summary}")
    for result in ctx.tool_call_history:
        if result.tool_call.name == "run_subagent":
            print(f"\nsubagent task:   {result.tool_call.args}")
            print(f"subagent answer: {result.output or result.error_msg}")


async def main(scenario: str):
    messages, max_input_tokens = SCENARIOS[scenario]
    logging = asyncio.create_task(log_service())

    agent = Agent(
        AgentIdentity(name="Test Agent", model=MODEL),
        provider=OpenAIProvider(),
        system_prompt=SYSTEM_PROMPT,
        config=AgentConfig(
            reasoning_effort=ReasoningEffort.LOW, max_input_tokens=max_input_tokens
        ),
    )
    async with client:
        saddle = Saddle(
            agent=agent, mcp_client=client, tools=await get_available_tools(client)
        )
        try:
            for message in messages:
                print(f"\n=== USER ===\n{message}")
                answer = await saddle.execute_task(message)
                print(f"\n=== AGENT ===\n{answer}\n\n=== STATE ===")
                print_state(saddle)
        finally:
            await queue.join()
            logging.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", nargs="?", default="basic", choices=SCENARIOS)
    asyncio.run(main(parser.parse_args().scenario))
