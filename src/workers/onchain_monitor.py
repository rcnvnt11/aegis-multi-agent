"""
On-Chain Monitor Agent for Aegis Multi-Agent System.
Monitors wallet activity, transactions, and token emissions on blockchain networks.
"""

import asyncio
import time
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional
import logging

from utils.logger import AgentLogger
from utils.config import OnchainMonitorConfig


class EventType(str, Enum):
    """Types of blockchain events the monitor can detect."""

    TRANSACTION = "transaction"
    TOKEN_TRANSFER = "token_transfer"
    TOKEN_EMISSION = "token_emission"
    LARGE_TRANSFER = "large_transfer"
    SMART_CONTRACT_INTERACTION = "contract_interaction"
    WALLET_BALANCE_CHANGE = "balance_change"


@dataclass
class BlockchainEvent:
    """Represents a detected blockchain event."""

    event_type: EventType
    tx_hash: str
    block_number: int
    timestamp: datetime
    from_address: str
    to_address: str
    value: float
    token_symbol: str = ""
    token_contract: str = ""
    raw_data: dict[str, Any] = field(default_factory=dict)
    event_id: str = ""

    def __post_init__(self) -> None:
        """Generate unique event ID if not provided."""
        if not self.event_id:
            raw = f"{self.tx_hash}:{self.block_number}:{self.event_type.value}:{time.time()}"
            self.event_id = hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Convert event to dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "tx_hash": self.tx_hash,
            "block_number": self.block_number,
            "timestamp": self.timestamp.isoformat(),
            "from_address": self.from_address,
            "to_address": self.to_address,
            "value": self.value,
            "token_symbol": self.token_symbol,
            "token_contract": self.token_contract,
        }


@dataclass
class MonitoringStats:
    """Statistics for the monitoring session."""

    total_blocks_processed: int = 0
    total_events_detected: int = 0
    events_by_type: dict[str, int] = field(default_factory=dict)
    last_block_number: int = 0
    uptime_seconds: float = 0.0
    errors_encountered: int = 0

    def increment_event(self, event_type: EventType) -> None:
        """Increment counter for a specific event type."""
        self.total_events_detected += 1
        key = event_type.value
        self.events_by_type[key] = self.events_by_type.get(key, 0) + 1


class OnchainMonitorAgent:
    """
    On-chain monitoring agent that watches blockchain activity.

    Monitors wallets for transactions, tracks token movements,
    detects large transfers, and observes token emission schedules.
    """

    def __init__(
        self,
        config: Optional[OnchainMonitorConfig] = None,
        event_callback: Optional[Callable[[BlockchainEvent], None]] = None,
    ):
        """
        Initialize the on-chain monitor agent.

        Args:
            config: Configuration for the monitor.
            event_callback: Optional callback for detected events.
        """
        self.config = config or OnchainMonitorConfig(name="onchain_monitor")
        self._callback = event_callback
        self._logger = AgentLogger(self.config.name)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._stats = MonitoringStats()
        self._session_start: Optional[float] = None
        self._last_processed_block: int = 0
        self._watched_wallets: set[str] = set(self.config.watched_wallets)
        self._token_contracts: set[str] = set(self.config.token_contracts)
        self._pending_events: asyncio.Queue[BlockchainEvent] = asyncio.Queue()

    @property
    def is_running(self) -> bool:
        """Whether the monitor is currently running."""
        return self._running

    @property
    def stats(self) -> MonitoringStats:
        """Return current monitoring statistics."""
        self._stats.uptime_seconds = (
            time.time() - self._session_start if self._session_start else 0.0
        )
        return self._stats

    async def start(self) -> None:
        """Start the monitoring loop."""
        if self._running:
            self._logger.warning("Monitor is already running")
            return

        self._running = True
        self._session_start = time.time()
        self._logger.info("Starting on-chain monitor agent")

        self._task = asyncio.create_task(self._monitoring_loop())
        self._logger.info("On-chain monitor agent started successfully")

    async def stop(self) -> None:
        """Stop the monitoring loop gracefully."""
        if not self._running:
            self._logger.warning("Monitor is not running")
            return

        self._running = False
        self._logger.info("Stopping on-chain monitor agent...")

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self._logger.info("Monitor task cancelled successfully")

        self._logger.info(
            f"On-chain monitor stopped. Processed {self._stats.total_blocks_processed} blocks, "
            f"detected {self._stats.total_events_detected} events."
        )

    async def get_latest_block(self) -> int:
        """
        Fetch the latest block number from the RPC endpoint.

        Returns:
            The latest block number.

        Raises:
            ConnectionError: If unable to connect to RPC endpoint.
        """
        # Placeholder for actual RPC call
        # In production, this would use web3.py or similar
        try:
            # Simulated block fetch
            return self._last_processed_block + 1
        except Exception as e:
            self._logger.error(f"Failed to fetch latest block: {e}")
            raise ConnectionError(f"RPC connection failed: {e}")

    async def fetch_block_transactions(self, block_number: int) -> list[dict[str, Any]]:
        """
        Fetch all transactions for a given block number.

        Args:
            block_number: The block number to fetch transactions for.

        Returns:
            List of transaction dictionaries.
        """
        # Placeholder for actual RPC call
        # In production: web3.eth.get_block(block_number, full_transactions=True)
        return []

    async def _process_block(self, block_number: int) -> list[BlockchainEvent]:
        """
        Process a single block and extract relevant events.

        Args:
            block_number: Block number to process.

        Returns:
            List of detected blockchain events.
        """
        events: list[BlockchainEvent] = []

        try:
            transactions = await self.fetch_block_transactions(block_number)

            for tx in transactions:
                detected = await self._analyze_transaction(tx, block_number)
                events.extend(detected)

            self._stats.total_blocks_processed += 1
            self._last_processed_block = block_number

        except Exception as e:
            self._stats.errors_encountered += 1
            self._logger.error(f"Error processing block {block_number}: {e}")

        return events

    async def _analyze_transaction(
        self, tx: dict[str, Any], block_number: int
    ) -> list[BlockchainEvent]:
        """
        Analyze a transaction for events of interest.

        Args:
            tx: Transaction data dictionary.
            block_number: Block number of the transaction.

        Returns:
            List of detected events from this transaction.
        """
        events: list[BlockchainEvent] = []
        from_addr = tx.get("from", "").lower()
        to_addr = tx.get("to", "").lower()
        value = float(tx.get("value", 0))
        tx_hash = tx.get("hash", "")

        # Check for watched wallet activity
        if from_addr in self._watched_wallets or to_addr in self._watched_wallets:
            events.append(
                BlockchainEvent(
                    event_type=EventType.TRANSACTION,
                    tx_hash=tx_hash,
                    block_number=block_number,
                    timestamp=datetime.now(timezone.utc),
                    from_address=from_addr,
                    to_address=to_addr,
                    value=value,
                )
            )

        # Check for large transfers
        if value >= self.config.min_transaction_value_usd:
            events.append(
                BlockchainEvent(
                    event_type=EventType.LARGE_TRANSFER,
                    tx_hash=tx_hash,
                    block_number=block_number,
                    timestamp=datetime.now(timezone.utc),
                    from_address=from_addr,
                    to_address=to_addr,
                    value=value,
                )
            )

        # Check for token contract interactions
        input_data = tx.get("input", "0x")
        if input_data != "0x" and len(input_data) > 10:
            events.append(
                BlockchainEvent(
                    event_type=EventType.SMART_CONTRACT_INTERACTION,
                    tx_hash=tx_hash,
                    block_number=block_number,
                    timestamp=datetime.now(timezone.utc),
                    from_address=from_addr,
                    to_address=to_addr,
                    value=value,
                    token_contract=to_addr,
                )
            )

        for event in events:
            self._stats.increment_event(event.event_type)

        return events

    async def _monitoring_loop(self) -> None:
        """Main monitoring loop that processes blocks continuously."""
        self._logger.info("Monitoring loop started")

        while self._running:
            try:
                latest_block = await self.get_latest_block()

                if latest_block > self._last_processed_block:
                    for block_num in range(
                        self._last_processed_block + 1, latest_block + 1
                    ):
                        events = await self._process_block(block_num)

                        for event in events:
                            await self._pending_events.put(event)
                            if self._callback:
                                self._callback(event)
                else:
                    await asyncio.sleep(self.config.block_polling_interval)

            except asyncio.CancelledError:
                self._logger.info("Monitoring loop cancelled")
                break
            except Exception as e:
                self._stats.errors_encountered += 1
                self._logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(self.config.block_polling_interval * 2)

    async def get_pending_events(self) -> list[BlockchainEvent]:
        """
        Retrieve and clear all pending events.

        Returns:
            List of pending blockchain events.
        """
        events: list[BlockchainEvent] = []
        while not self._pending_events.empty():
            try:
                event = self._pending_events.get_nowait()
                events.append(event)
            except asyncio.QueueEmpty:
                break
        return events

    async def add_watched_wallet(self, address: str) -> None:
        """
        Add a wallet address to the watch list.

        Args:
            address: Ethereum-style wallet address.
        """
        self._watched_wallets.add(address.lower())
        self._logger.info(f"Added wallet to watch list: {address}")

    async def remove_watched_wallet(self, address: str) -> None:
        """
        Remove a wallet address from the watch list.

        Args:
            address: Ethereum-style wallet address.
        """
        self._watched_wallets.discard(address.lower())
        self._logger.info(f"Removed wallet from watch list: {address}")

    async def add_token_contract(self, address: str) -> None:
        """
        Add a token contract to monitor.

        Args:
            address: Token contract address.
        """
        self._token_contracts.add(address.lower())
        self._logger.info(f"Added token contract to monitor: {address}")

    async def get_watch_list(self) -> dict[str, list[str]]:
        """
        Get current watch lists.

        Returns:
            Dictionary with wallet and contract watch lists.
        """
        return {
            "wallets": list(self._watched_wallets),
            "token_contracts": list(self._token_contracts),
        }

    def get_status(self) -> dict[str, Any]:
        """
        Get current agent status.

        Returns:
            Dictionary with status information.
        """
        return {
            "name": self.config.name,
            "running": self._running,
            "stats": {
                "total_blocks_processed": self._stats.total_blocks_processed,
                "total_events_detected": self._stats.total_events_detected,
                "events_by_type": dict(self._stats.events_by_type),
                "last_block_number": self._stats.last_block_number,
                "uptime_seconds": self._stats.uptime_seconds,
                "errors_encountered": self._stats.errors_encountered,
            },
            "watch_list": {
                "wallets": len(self._watched_wallets),
                "token_contracts": len(self._token_contracts),
            },
        }
