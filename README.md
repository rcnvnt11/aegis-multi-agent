# Aegis - Autonomous Multi-Agent Intelligence & Execution System

## Overview
Aegis is a production-ready multi-agent autonomous system built with Python async/await patterns. The Hermes Agent serves as the orchestrator, distributing tasks across 4 specialized worker agents.

## Architecture

```
src/
├── orchestrator/
│   ├── __init__.py
│   └── main.py              # Main orchestrator with async task distribution
├── workers/
│   ├── __init__.py
│   ├── onchain_monitor.py   # On-chain monitoring agent
│   ├── researcher.py        # Research & analysis agent
│   ├── executor.py          # Task execution agent
│   └── qa_reviewer.py       # Quality assurance agent
└── utils/
    ├── __init__.py
    ├── config.py            # Configuration management
    └── logger.py            # Centralized logging system
```

## Agents

### 1. On-Chain Monitor Agent
- Monitors wallet activity and transactions
- Tracks token emissions and transfers
- Detects large value transfers
- Supports multiple RPC endpoints

### 2. Research & Analysis Agent
- Market trend analysis
- Token analysis
- Sentiment analysis
- Report generation

### 3. Task Executor Agent
- API call execution
- Webhook delivery with retry logic
- Data fetching
- Smart contract execution
- Scheduled job management

### 4. Quality Assurance Agent
- Output validation
- Security auditing
- Integrity checking
- Performance monitoring
- Multi-round review with auto-retry

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```python
from orchestrator.main import OrchestratorAgent, TaskPriority

async def main():
    orchestrator = OrchestratorAgent()
    await orchestrator.start()
    
    # Submit tasks
    await orchestrator.submit_task(
        description="Analyze market trends",
        agent_type="researcher",
        priority=TaskPriority.HIGH,
    )
    
    # Get system status
    status = await orchestrator.get_system_status()
    
    await orchestrator.stop()
```

## Configuration

All configuration is managed through environment variables or the `SystemConfig` class. See `src/utils/config.py` for available options.

## Logging

The system uses structured logging with both console (colored) and file (JSON) output. See `src/utils/logger.py` for details.
