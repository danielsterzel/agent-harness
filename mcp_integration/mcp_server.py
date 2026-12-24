from fastmcp import FastMCP
from agentic_tools.files import write_file, edit_file
from .mcp_tool_wrappers import read_file

mcp = FastMCP("AgentHarness")
mcp.tool(read_file)
mcp.tool(write_file)
mcp.tool(edit_file)

if __name__ == "__main__":
    mcp.run()
