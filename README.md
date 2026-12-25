# Agent Harness

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![MCP](https://img.shields.io/badge/tools-MCP-black)
![Providers](https://img.shields.io/badge/providers-OpenAI%20%7C%20Claude%20%7C%20Gemini-6f42c1)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)

An async agent harness in Python. It runs the agentic loop, gives the model tools over the Model Context Protocol, and puts OpenAI, Claude and Gemini behind one interface.

You describe an agent, hand it to a `Saddle`, and give it a task. The saddle calls the model, runs the tools it asks for, feeds the results back, compresses the context when it fills up, and stops when the task is done or a limit is reached.

## Highlights

- **One interface, three providers.** `OpenAIProvider`, `ClaudeProvider` and `GeminiProvider` all return the same `ProviderResponse`: text, tool calls, reasoning, parsed output and token usage.
- **Tools over MCP.** Tools live in a FastMCP server that runs as a subprocess over stdio. The harness discovers them at startup.
- **Subagents.** The model can hand a self-contained subtask to a subagent that works in its own session and returns only its answer.
- **Planning.** The model can create a step by step plan, and update it as the work moves on. The plan stays in the context even after compression.
- **Automatic context compression.** At 80% of the model's context window, a summarizer agent condenses the work so far and the task continues from the summary.
- **Limits per agent.** Cap iterations, output tokens, context size and total tokens spent.
- **Structured output.** Pass a Pydantic model as `output_schema` and get a parsed object back from the provider.
- **Reasoning effort control.** One `low` to `max` scale, checked against the chosen model when the agent is created.
- **Trajectories.** Every run is saved in Harbor's ATIF format, including the full runs of its subagents.
- **Non-blocking logs.** Tool usage and session details go through an async queue and are written to disk in the background.

## Architecture

```mermaid
flowchart LR
    Task([Task]) --> Saddle

    subgraph Harness
        Saddle["Saddle<br/>agentic loop"]
        Session["Session<br/>context, history, token usage"]
        Summarizer["Summarizer agent"]
        Saddle <--> Session
        Saddle --> Summarizer
        Summarizer --> Session
        Saddle --> Planner["Planner agent"]
        Planner -->|plan| Session
        Saddle <-->|task, answer| Subagent["Subagent<br/>own Saddle and Session"]
    end

    Saddle <--> Provider["Provider"]
    Provider <--> OpenAI
    Provider <--> Claude
    Provider <--> Gemini

    Saddle <-->|stdio| MCP["MCP server"]
    MCP --> Files["read_file<br/>write_file<br/>edit_file"]

    Subagent <--> MCP

    Saddle --> Queue["Log queue"] --> Logs[("logs/")]
    Saddle -->|trajectory.json| Logs
```

### The agentic loop

Each iteration of `Saddle.execute_task`:

1. Compresses the context if it has reached its limit.
2. Sends the context and the tool definitions to the provider.
3. Adds the response's token usage to the session.
4. Finishes if the model asked for no tools, or stops if the total token limit has been reached.
5. Runs each requested tool, through MCP or in the harness itself, and adds the result to the context.

The loop runs for up to `max_iterations`, 20 by default. `execute_task` returns the text of the last response. Calling it again on the same `Saddle` continues the session.

### Context compression

Compression starts when the last request's input tokens reach 80% of the model's context window, or `max_input_tokens` if that is lower. The summarizer uses the agent's own model and provider unless you pass a different one to `Saddle`. Its summary covers the goal, completed work, key facts, errors and next steps. It replaces the tool call history, while user messages and the current plan are kept in full.

### Subagents

The main agent starts a subagent by calling `run_subagent` with a task. The subagent:

- runs in a new `Saddle` with an empty session, so the task has to contain everything it needs,
- uses the same model, provider, system prompt, configuration and MCP tools as the main agent,
- cannot plan or start subagents of its own.

Only its final answer goes back to the main agent's context. Its tokens are added to the main session. If it fails, the main agent gets the error as the tool result and carries on. Subagents requested in the same response run one after another.

### Planning

`create_plan` sends the task to a separate planner agent, which returns an overview and 3 to 5 steps as structured output. The plan is added at the end of the context on every request:

```text
<plan>
Compare the two reports and write a summary.
1. [completed] Read both reports
2. [in_progress] List the differences
3. [pending] Write the summary
</plan>
```

The model changes the status of a step with `update_plan`. Calling `create_plan` again replaces the plan.

### Tool calls

- MCP protocol errors are retried, up to 3 times by default.
- Errors raised by the tool itself go straight back to the model, so it can correct the call.
- A call to an unknown tool returns the list of available ones.
- Every result records its latency, retry count and success status.

## Quick start

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and `libmagic`, which detects file types (`brew install libmagic` on macOS).

Install the dependencies:

```bash
make install
```

Create your `.env` file and the log directory:

```bash
cp .env.example .env && mkdir -p logs
```

Uncomment the three keys in `.env` and fill them in. Settings are validated at startup and expect all three:

```dotenv
CLAUDE_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
```

Run the example agent:

```bash
make run
```

[`harness.py`](harness.py) starts an OpenAI agent, connects it to the MCP server, and runs one of three scenarios. `make run` uses `basic`. To pick another one, pass its name:

```bash
uv run python harness.py subagent
```

| Scenario | What it does |
| --- | --- |
| `basic` | Reads this README and copies it to a new file |
| `context` | Makes a plan and reads three files with a 6,000 token context limit to trigger compression, then answers a follow-up question from memory |
| `subagent` | Gives two files to two subagents and combines their answers |

After each answer it prints the session status, tool calls, token usage, plan and context summary.

## Usage

```python
import asyncio

from domain.agent import Agent, AgentConfig, AgentIdentity, ReasoningEffort
from domain.providers import ClaudeProvider
from domain.saddle import Saddle
from mcp_integration.client import client, get_available_tools


async def main():
    agent = Agent(
        AgentIdentity(name="Reader", model="claude-sonnet-5"),
        provider=ClaudeProvider(),
        system_prompt="You are a careful assistant that works with files.",
        config=AgentConfig(
            reasoning_effort=ReasoningEffort.MEDIUM,
            max_total_tokens=200_000,
        ),
    )

    async with client:
        saddle = Saddle(
            agent=agent,
            mcp_client=client,
            tools=await get_available_tools(client),
        )
        answer = await saddle.execute_task(
            "Summarize pyproject.toml in three sentences."
        )

    print(answer)
    print(saddle.session.token_usage)


asyncio.run(main())
```

To switch providers, change the provider class and the model name. The rest stays the same.

### Agent configuration

| Option | Set on | Description |
| --- | --- | --- |
| `max_iterations` | `Agent` | Maximum number of loop iterations. Default: 20 |
| `output_schema` | `Agent` | Pydantic model for structured output |
| `reasoning_effort` | `AgentConfig` | `low`, `medium`, `high`, `xhigh` or `max` |
| `temperature` | `AgentConfig` | Sampling temperature, passed to OpenAI and Gemini |
| `max_output_tokens` | `AgentConfig` | Output token limit for a single response |
| `max_input_tokens` | `AgentConfig` | Context size that triggers compression early |
| `max_total_tokens` | `AgentConfig` | Input and output token budget for the session |

### Models

| Provider | Model | Context window | Reasoning effort |
| --- | --- | ---: | --- |
| OpenAI | `gpt-6.3-astra` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-6.2-astra` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-6.1-sol` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-6.1-terra` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-6-luna` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-5.6-terra` | 1,050,000 | `low` to `max` |
| OpenAI | `gpt-5.4-mini-2026-03-17` | 400,000 | `low` to `xhigh` |
| Claude | `claude-opus-5` | 1,000,000 | `low` to `max` |
| Claude | `claude-sonnet-5` | 1,000,000 | `low` to `max` |
| Claude | `claude-opus-4-6` | 1,000,000 | `low`, `medium`, `high`, `max` |
| Claude | `claude-opus-4-5-20251101` | 200,000 | `low` to `high` |
| Gemini | `gemini-4-neon` | 1,000,000 | `low` to `max` |
| Gemini | `gemini-helium` | 1,000,000 | `low` to `max` |
| Gemini | `gemini-3.8-flash` | 1,048,576 | `low`, `medium`, `high`, `max` |

For Gemini, `max` is sent as the highest thinking level the model supports.

## Tools

Served over MCP:

| Tool | What it does |
| --- | --- |
| `read_file` | Reads text, PDF, DOCX, JPEG and PNG files. Text files can be read by line range, and images are returned as image content with their dimensions and size. |
| `write_file` | Creates a file along with any missing parent directories. Replaces an existing file only with `overwrite=True`. |
| `edit_file` | Replaces a range of lines in a text file and reports the added and removed lines. |

File types are detected from the file's content, not its extension, when reading.

Run by the harness itself, because they change its state. Only the main agent gets them:

| Tool | What it does |
| --- | --- |
| `run_subagent` | Runs a subagent on a separate task and returns its answer |
| `create_plan` | Creates a plan for the task, or replaces the current one |
| `update_plan` | Sets a step to `pending`, `in_progress` or `completed` |

List the tools the MCP server exposes, with their schemas:

```bash
uv run python -m mcp_integration.client
```

### Adding a tool

Write a typed function and register it in [`mcp_integration/mcp_server.py`](mcp_integration/mcp_server.py):

```python
from pathlib import Path


async def count_lines(filepath: Path) -> int:
    """Count the lines in a text file."""
    return len(filepath.read_text(encoding="utf-8").splitlines())


mcp.tool(count_lines)
```

The harness picks it up on the next start. The function's name, docstring and type hints become the definition the model sees.

## Logs

`log_service` in [`log.py`](log.py) reads entries from the queue and appends them to files in `logs/`. Start it as a background task next to your agent, as `harness.py` does.

| File | Contents |
| --- | --- |
| `usage.jsonl` | One JSON object per tool call: agent, arguments, success, error, retries and latency. Arguments are shortened to 200 characters, and tool output is left out. |
| `initial_tests.log` | Session status and timestamps, token usage, latency and the final context |
| `trajectory.json` | The last run in Harbor's ATIF format |

### Trajectory

`log_trajectory` writes `trajectory.json` when a task ends, also when it ends with an error. Each run overwrites the file. It contains:

- user messages and model responses in order, with reasoning, tool calls, their full text results and token usage,
- the complete trajectory of every subagent, linked to the call that started it,
- total token usage, including subagents, the planner and context summaries.

Images returned by tools are not saved, only their number.

## Project structure

```text
agent-harness/
├── harness.py               # Example scenarios
├── log.py                   # Async log queue, writer and trajectories
├── domain/
│   ├── saddle.py            # Agentic loop, tool calls, subagents, planning, compression
│   ├── providers.py         # OpenAI, Claude and Gemini providers
│   ├── agent.py             # Agent, identity and configuration
│   ├── session.py           # Session state and status
│   ├── context.py           # Context passed to the model
│   ├── history.py           # User messages and model responses
│   ├── plan.py              # Plan and its steps
│   ├── tool.py              # Tool specs, calls and results
│   ├── tokens.py            # Token usage
│   ├── efforts.py           # Reasoning efforts supported by each model
│   ├── settings.py          # API keys loaded from .env
│   └── prompt_templates/    # Summarizer and planner prompts
├── mcp_integration/
│   ├── mcp_server.py        # FastMCP server and tool registration
│   ├── mcp_tool_wrappers.py # Converts images to MCP image content
│   └── client.py            # Stdio client and tool discovery
└── agentic_tools/
    └── files.py             # Reading, writing and editing files
```

## Development

| Command | Description |
| --- | --- |
| `make install` | Install dependencies with uv |
| `make format` | Format the code with Ruff |
| `make run` | Run the `basic` scenario in `harness.py` |
