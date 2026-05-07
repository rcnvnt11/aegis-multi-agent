"""
Configuration management for Aegis Multi-Agent System.
Handles environment variables, defaults, and validation.
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for a single agent worker."""

    name: str = "agent"
    enabled: bool = True
    max_retries: int = 3
    timeout_seconds: float = 30.0
    polling_interval_seconds: float = 5.0


@dataclass(frozen=True)
class OnchainMonitorConfig(AgentConfig):
    """Configuration specific to the on-chain monitor agent."""

    rpc_endpoints: list[str] = field(
        default_factory=lambda: os.getenv(
            "ONCHAIN_RPC_ENDPOINTS", "https://eth-mainnet.public.blastapi.io"
        ).split(",")
    )
    watched_wallets: list[str] = field(default_factory=list)
    token_contracts: list[str] = field(default_factory=list)
    min_transaction_value_usd: float = 1000.0
    block_polling_interval: float = 2.0


@dataclass(frozen=True)
class ResearcherConfig(AgentConfig):
    """Configuration specific to the research & analysis agent."""

    llm_model: str = "qwen/qwen-2.5-72b-instruct"
    llm_api_endpoint: str = "https://api.openai.com/v1"
    max_context_tokens: int = 8192
    max_output_tokens: int = 2048
    temperature: float = 0.3
    data_sources: list[str] = field(
        default_factory=lambda: ["coingecko", "defillama"]
    )
    coingecko_api_key: str = ""
    defillama_api_url: str = "https://api.llama.fi"


@dataclass(frozen=True)
class TaskExecutorConfig(AgentConfig):
    """Configuration specific to the task execution agent."""

    allowed_domains: list[str] = field(default_factory=lambda: ["*"])
    max_concurrent_tasks: int = 5
    default_timeout: float = 60.0
    webhook_retry_count: int = 3
    webhook_retry_delay: float = 2.0


@dataclass(frozen=True)
class QAReviewerConfig(AgentConfig):
    """Configuration specific to the quality assurance agent."""

    max_review_rounds: int = 2
    llm_model: str = "qwen/qwen-2.5-72b-instruct"
    llm_api_endpoint: str = "https://api.openai.com/v1"
    max_context_tokens: int = 8192
    temperature: float = 0.1


@dataclass(frozen=True)
class SystemConfig:
    """Top-level system configuration for the Aegis orchestrator."""

    data_dir: Path = field(default_factory=lambda: Path("data"))
    logs_dir: Path = field(default_factory=lambda: Path("logs"))
    checkpoint_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    orchestrator_name: str = "aegis-orchestrator"
    max_concurrent_agents: int = 4
    task_queue_max_size: int = 100
    heartbeat_interval: float = 10.0
    shutdown_timeout: float = 30.0

    onchain: OnchainMonitorConfig = field(default_factory=OnchainMonitorConfig)
    researcher: ResearcherConfig = field(default_factory=ResearcherConfig)
    executor: TaskExecutorConfig = field(default_factory=TaskExecutorConfig)
    qa: QAReviewerConfig = field(default_factory=QAReviewerConfig)

    def __post_init__(self) -> None:
        """Ensure required directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


def get_config() -> SystemConfig:
    """Return the global system configuration singleton."""
    if not hasattr(get_config, "_instance"):
        get_config._instance = SystemConfig()  # type: ignore[attr-defined]
    return get_config._instance  # type: ignore[attr-defined]


def reset_config() -> None:
    """Reset the configuration singleton (mainly for testing)."""
    if hasattr(get_config, "_instance"):
        del get_config._instance  # type: ignore[attr-defined]
