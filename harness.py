from domain.saddle import Saddle
from domain.agent import Agent, AgentConfig, AgentIdentity, ReasoningEffort
from domain.providers import OpenAIProvider
import asyncio
from log import log_service, queue
from mcp_integration.client import client, get_available_tools


async def main():

    logging = asyncio.create_task(log_service())

    system_prompt = (
        "You are a helpful agent. Respond to the user input and end your"
        "response using these words: 'Glad I could be of help QWERTYZ'. Respond however you "
        "prefer, but your prompt needs to end with the sentence I provided you."
    )
    model = "gpt-5.4-mini-2026-03-17"
    agent = Agent(
        AgentIdentity(name="Test Agent", model=model),
        provider=OpenAIProvider(),
        system_prompt=system_prompt,
        config=AgentConfig(reasoning_effort=ReasoningEffort.LOW),
    )
    async with client:
        saddle = Saddle(
            agent=agent, mcp_client=client, tools=await get_available_tools(client)
        )
        try:
            await saddle.execute_task(
                usr_input="Please write this text: 'Hello World'. Read the file README.md in the repository and copy the contents into a new file you will create in the /logs folder with the name: 'test_mcp_write_tool'."
            )
        finally:
            await queue.join()
            logging.cancel()


if __name__ == "__main__":
    asyncio.run(main())
