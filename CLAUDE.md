# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**nanobot** (`nanobot-ai` on PyPI) is an ultra-lightweight personal AI assistant framework (~8,500 LOC). It connects multiple LLM providers to multiple chat platforms through an async event-driven architecture. Python 3.11+, MIT licensed, currently in alpha (v0.1.3.post6).

## Common Commands

```bash
# Install for development
pip install -e ".[dev]"

# Run tests
pytest
pytest tests/test_tool_validation.py        # single test file
pytest tests/test_tool_validation.py::test_name  # single test

# Lint
ruff check nanobot/
ruff format --check nanobot/

# Run the agent (interactive)
nanobot agent

# Run the multi-channel gateway
nanobot gateway

# First-time setup
nanobot onboard
```

## Linting Rules

Ruff is configured with line-length 100, target Python 3.11. Selected rules: E, F, I, N, W. Long lines (E501) are ignored.

## Architecture

### Event-Driven Message Flow

```
Channel (Telegram/Discord/Slack/...)
  → InboundMessage → MessageBus (async queue)
  → AgentLoop (LLM ↔ tool execution loop)
  → OutboundMessage → MessageBus
  → Channel (sends response)
```

The `MessageBus` (`nanobot/bus/queue.py`) decouples channels from the agent loop. `InboundMessage` and `OutboundMessage` are the event types (`nanobot/bus/events.py`).

### Core Components

- **AgentLoop** (`nanobot/agent/loop.py`) — Main processing engine. Receives messages, builds context (history + memory + skills), calls LLM, executes tool calls in a loop, sends responses.
- **ContextBuilder** (`nanobot/agent/context.py`) — Assembles system prompts from workspace markdown files (SOUL.md, AGENTS.md, TOOLS.md, USER.md).
- **ToolRegistry** (`nanobot/agent/tools/registry.py`) — Registers and dispatches tools. Built-in tools: filesystem (read/write/edit/list), shell exec, web search/fetch, message routing, subagent spawn, cron.
- **SessionManager** (`nanobot/session/manager.py`) — Persists conversation history per user/channel.
- **MemoryStore** (`nanobot/agent/memory.py`) — Persistent key-value memory in workspace.

### Extension Points (Registry Pattern)

All three main extension points use a registry/ABC pattern:

1. **Tools** — Subclass `Tool` ABC (`nanobot/agent/tools/base.py`), implement `name`, `description`, `parameters` properties and `execute()` method. Register in `ToolRegistry`.

2. **Channels** — Subclass `BaseChannel` ABC (`nanobot/channels/base.py`), implement `start()` and `stop()`. The `ChannelManager` (`nanobot/channels/manager.py`) orchestrates all channels.

3. **LLM Providers** — All providers go through `LiteLLMProvider` (`nanobot/providers/litellm_provider.py`). To add a new provider, add a `ProviderSpec` to the registry (`nanobot/providers/registry.py`) and a config field to `ProvidersConfig` (`nanobot/config/schema.py`). No if-elif chains needed.

### Configuration

Pydantic-based config (`nanobot/config/schema.py`) loaded from `~/.nanobot/config.json`. Environment variables override config with prefix `NANOBOT_` (e.g., `NANOBOT_PROVIDERS__ANTHROPIC__API_KEY`).

### Workspace

The workspace directory (`~/.nanobot/workspace/` by default) contains markdown files that shape agent behavior:
- `SOUL.md` — Agent identity/personality
- `AGENTS.md` — Agent configuration templates
- `TOOLS.md` — Tool usage guidance
- `USER.md` — User preferences
- `HEARTBEAT.md` — Scheduled tasks
- `memory/` — Persistent memories

### CLI

Entry point: `nanobot` → `nanobot/cli/commands.py` (Typer app). Key subcommands: `agent`, `gateway`, `onboard`, `status`, `cron`, `channels`.

### WhatsApp Bridge

`bridge/` contains a TypeScript/Node.js bridge using Baileys for WhatsApp integration. It's bundled into the wheel via hatch force-include.

## Key Dependencies

- **litellm** — Unified LLM provider interface (12+ providers)
- **pydantic** v2 — Config validation and settings
- **typer** — CLI framework
- **loguru** — Structured logging
- **asyncio** — Async runtime throughout the codebase

## Testing

pytest with `pytest-asyncio` (auto mode). Test files in `tests/`. The test suite is small — run the full suite before submitting changes.
