from pathlib import Path
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from domain.tool import AgentTool, ToolSpec
from mcp.types import Tool
import asyncio
import sys

transport = StdioTransport(
    command=sys.executable,
    args=["-m", "mcp_integration.mcp_server"],
)
client = Client(transport)


async def get_available_tools(client: Client) -> list[AgentTool]:
    tools = await client.list_tools()
    return [convert_tool(tool) for tool in tools]


def convert_tool(tool: Tool) -> AgentTool:
    return AgentTool(
        spec=ToolSpec(
            name=tool.name, desc=tool.description or "", parameters=tool.input_schema
        )
    )


async def main():
    async with client:
        tools = await get_available_tools(client)
        print(tools)


if __name__ == "__main__":
    asyncio.run(main())
