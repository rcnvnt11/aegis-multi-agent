"""
Main Orchestrator for Aegis Multi-Agent System.
Coordinates task distribution across all worker agents.
"""

import asyncio
import time
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from utils.config import get_config, SystemConfig
from utils.logger import setup_logger, AgentLogger
from workers.onchain_monitor import OnchainMonitorAgent, BlockchainEvent
from workers.researcher import ResearchAgent, AnalysisResult, AnalysisType
from workers.executor import TaskExecutorAgent, TaskRequest, TaskResult, TaskType
from workers.qa_reviewer import QAReviewerAgent, ReviewResult, ReviewType, ValidationResult


class TaskPriority(str, Enum):
    """Task priority levels."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class OrchestratorState(str, Enum):
    """States of the orchestrator."""

    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass
class OrchestratorTask:
    """A task managed by the orchestrator."""

    task_id: str
    description: str
    priority: TaskPriority
    assigned_agent: str
    status: str = "pending"
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "task_id": self.task_id,
            "description": self.description,
            "priority": self.priority.value,
            "assigned_agent": self.assigned_agent,
            "status": self.status,
            "result": str(self.result) if self.result else None,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class OrchestratorAgent:
    """
    Main orchestrator that coordinates all worker agents.

    Distributes tasks to appropriate workers, manages task lifecycle,
    and provides system-wide status and coordination.
    """

    def __init__(self, config: Optional[SystemConfig] = None):
        """
        Initialize the orchestrator.

        Args:
            config: System configuration.
        """
        self.config = config or get_config()
        self._logger = AgentLogger(self.config.orchestrator_name)
        self._state = OrchestratorState.STOPPED

        # Initialize worker agents
        self.onchain_monitor = OnchainMonitorAgent(
            config=self.config.onchain,
            event_callback=self._handle_blockchain_event,
        )
        self.researcher = ResearchAgent(config=self.config.researcher)
        self.executor = TaskExecutorAgent(config=self.config.executor)
        self.qa_reviewer = QAReviewerAgent(config=self.config.qa)

        # Task management
        self._task_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._active_tasks: dict[str, OrchestratorTask] = {}
        self._completed_tasks: list[OrchestratorTask] = []
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._monitor_task: Optional[asyncio.Task] = None
        self._start_time: Optional[float] = None

    @property
    def state(self) -> OrchestratorState:
        """Current orchestrator state."""
        return self._state

    @property
    def is_running(self) -> bool:
        """Whether the orchestrator is running."""
        return self._state == OrchestratorState.RUNNING

    async def start(self) -> None:
        """
        Start the orchestrator and all worker agents.

        This initializes all agents and begins task processing.
        """
        if self._state == OrchestratorState.RUNNING:
            self._logger.warning("Orchestrator is already running")
            return

        self._state = OrchestratorState.STARTING
        self._start_time = time.time()
        self._logger.info("Starting Aegis Orchestrator...")

        try:
            # Start all worker agents
            await asyncio.gather(
                self.onchain_monitor.start(),
                self.researcher.start(),
                self.executor.start(),
                self.qa_reviewer.start(),
            )

            # Start background tasks
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            self._monitor_task = asyncio.create_task(self._task_monitor_loop())

            self._state = OrchestratorState.RUNNING
            self._logger.info("Aegis Orchestrator started successfully")

        except Exception as e:
            self._state = OrchestratorState.ERROR
            self._logger.error(f"Failed to start orchestrator: {e}")
            await self.stop()
            raise

    async def stop(self) -> None:
        """Stop the orchestrator and all worker agents gracefully."""
        if self._state == OrchestratorState.STOPPED:
            self._logger.warning("Orchestrator is already stopped")
            return

        self._state = OrchestratorState.STOPPING
        self._logger.info("Stopping Aegis Orchestrator...")

        # Cancel background tasks
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
        if self._monitor_task:
            self._monitor_task.cancel()

        # Stop all workers
        await asyncio.gather(
            self.onchain_monitor.stop(),
            self.researcher.stop(),
            self.executor.stop(),
            self.qa_reviewer.stop(),
            return_exceptions=True,
        )

        self._state = OrchestratorState.STOPPED
        self._logger.info("Aegis Orchestrator stopped")

    async def submit_task(
        self,
        description: str,
        agent_type: str,
        priority: TaskPriority = TaskPriority.MEDIUM,
        payload: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> OrchestratorTask:
        """
        Submit a task to be processed by a specific agent.

        Args:
            description: Task description.
            agent_type: Target agent type.
            priority: Task priority level.
            payload: Task payload/data.
            metadata: Optional metadata.

        Returns:
            Created OrchestratorTask.

        Raises:
            ValueError: If agent_type is invalid.
        """
        valid_agents = ["onchain", "researcher", "executor", "qa"]
        if agent_type not in valid_agents:
            raise ValueError(f"Invalid agent type: {agent_type}. Must be one of {valid_agents}")

        task_id = str(uuid.uuid4())
        task = OrchestratorTask(
            task_id=task_id,
            description=description,
            priority=priority,
            assigned_agent=agent_type,
            metadata=metadata or {},
        )

        priority_map = {
            TaskPriority.CRITICAL: 0,
            TaskPriority.HIGH: 1,
            TaskPriority.MEDIUM: 2,
            TaskPriority.LOW: 3,
        }

        await self._task_queue.put((priority_map[priority], task_id, task))
        self._active_tasks[task_id] = task
        self._logger.info(f"Task submitted: {task_id} -> {agent_type} ({priority.value})")

        return task

    async def process_task(self, task: OrchestratorTask) -> Any:
        """
        Process a single task using the appropriate agent.

        Args:
            task: The orchestrator task to process.

        Returns:
            Task result.
        """
        task.status = "running"
        task.started_at = datetime.now(timezone.utc)
        self._logger.info(f"Processing task: {task.task_id} ({task.description})")

        try:
            if task.assigned_agent == "onchain":
                result = await self._process_onchain_task(task)
            elif task.assigned_agent == "researcher":
                result = await self._process_research_task(task)
            elif task.assigned_agent == "executor":
                result = await self._process_executor_task(task)
            elif task.assigned_agent == "qa":
                result = await self._process_qa_task(task)
            else:
                raise ValueError(f"Unknown agent type: {task.assigned_agent}")

            task.status = "completed"
            task.result = result
            task.completed_at = datetime.now(timezone.utc)
            self._logger.info(f"Task completed: {task.task_id}")
            return result

        except Exception as e:
            task.status = "failed"
            task.error = str(e)
            task.completed_at = datetime.now(timezone.utc)
            self._logger.error(f"Task failed: {task.task_id} - {e}")
            raise

    async def _process_onchain_task(self, task: OrchestratorTask) -> dict[str, Any]:
        """Process an on-chain monitoring task."""
        payload = task.metadata.get("payload", {})
        action = payload.get("action", "status")

        if action == "add_wallet":
            await self.onchain_monitor.add_watched_wallet(payload.get("address", ""))
            return {"action": "wallet_added", "address": payload.get("address")}

        elif action == "remove_wallet":
            await self.onchain_monitor.remove_watched_wallet(payload.get("address", ""))
            return {"action": "wallet_removed", "address": payload.get("address")}

        elif action == "get_events":
            events = await self.onchain_monitor.get_pending_events()
            return {
                "action": "events_retrieved",
                "count": len(events),
                "events": [e.to_dict() for e in events],
            }

        else:
            return self.onchain_monitor.get_status()

    async def _process_research_task(self, task: OrchestratorTask) -> dict[str, Any]:
        """Process a research & analysis task."""
        payload = task.metadata.get("payload", {})
        action = payload.get("action", "market_trend")

        if action == "market_trend":
            result = await self.researcher.analyze_market_trend(
                topic=payload.get("topic", "general"),
                data_sources=payload.get("sources"),
            )
            return result.to_dict()

        elif action == "token_analysis":
            result = await self.researcher.analyze_token(
                token_address=payload.get("address", ""),
            )
            return result.to_dict()

        elif action == "sentiment":
            result = await self.researcher.analyze_sentiment(
                topic=payload.get("topic", ""),
                text_data=payload.get("texts", []),
            )
            return result.to_dict()

        elif action == "generate_report":
            report = await self.researcher.generate_report()
            return report

        else:
            return self.researcher.get_status()

    async def _process_executor_task(self, task: OrchestratorTask) -> dict[str, Any]:
        """Process a task execution request."""
        payload = task.metadata.get("payload", {})

        task_request = TaskRequest(
            task_type=TaskType(payload.get("type", "api_call")),
            payload=payload.get("data", {}),
            priority=payload.get("priority", 5),
            timeout=payload.get("timeout"),
        )

        result = await self.executor.submit_task(task_request)
        return result.to_dict()

    async def _process_qa_task(self, task: OrchestratorTask) -> dict[str, Any]:
        """Process a QA review task."""
        payload = task.metadata.get("payload", {})
        data = payload.get("data")

        if data is None:
            raise ValueError("No data provided for QA review")

        review_result = await self.qa_reviewer.review_with_retry(
            output_data=data,
            review_type=ReviewType(payload.get("review_type", "output_review")),
            required_fields=payload.get("required_fields"),
        )

        return review_result.to_dict()

    async def _task_monitor_loop(self) -> None:
        """Background loop to process tasks from the queue."""
        self._logger.info("Task monitor loop started")

        while self._state == OrchestratorState.RUNNING:
            try:
                _, task_id, task = await asyncio.wait_for(
                    self._task_queue.get(), timeout=1.0
                )

                result = await self.process_task(task)
                self._completed_tasks.append(task)
                self._active_tasks.pop(task_id, None)

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                self._logger.info("Task monitor loop cancelled")
                break
            except Exception as e:
                self._logger.error(f"Error in task monitor loop: {e}")
                await asyncio.sleep(1.0)

    async def _heartbeat_loop(self) -> None:
        """Periodic heartbeat loop for system health monitoring."""
        self._logger.info("Heartbeat loop started")

        while self._state == OrchestratorState.RUNNING:
            try:
                await asyncio.sleep(self.config.heartbeat_interval)
                self._logger.debug("System heartbeat - all agents active")

            except asyncio.CancelledError:
                break
            except Exception as e:
                self._logger.error(f"Heartbeat error: {e}")

    def _handle_blockchain_event(self, event: BlockchainEvent) -> None:
        """
        Handle blockchain events detected by the monitor.

        Args:
            event: The detected blockchain event.
        """
        self._logger.info(f"Blockchain event detected: {event.event_type.value}")

        # Auto-create research task for significant events
        if event.event_type.value in ["LARGE_TRANSFER", "TOKEN_EMISSION"]:
            asyncio.create_task(
                self.submit_task(
                    description=f"Research event: {event.event_type.value}",
                    agent_type="researcher",
                    priority=TaskPriority.HIGH,
                    payload={
                        "action": "market_trend",
                        "topic": f"event_{event.event_type.value}_{event.tx_hash[:8]}",
                    },
                )
            )

    async def get_system_status(self) -> dict[str, Any]:
        """
        Get comprehensive system status.

        Returns:
            Dictionary with status of all components.
        """
        return {
            "orchestrator": {
                "state": self._state.value,
                "uptime_seconds": time.time() - self._start_time if self._start_time else 0,
                "active_tasks": len(self._active_tasks),
                "completed_tasks": len(self._completed_tasks),
                "queue_size": self._task_queue.qsize(),
            },
            "agents": {
                "onchain_monitor": self.onchain_monitor.get_status(),
                "researcher": self.researcher.get_status(),
                "executor": self.executor.get_status(),
                "qa_reviewer": self.qa_reviewer.get_status(),
            },
            "recent_tasks": [
                t.to_dict() for t in self._completed_tasks[-10:]
            ],
        }

    async def wait_for_completion(
        self, timeout: Optional[float] = None
    ) -> list[OrchestratorTask]:
        """
        Wait for all tasks in the queue to complete.

        Args:
            timeout: Maximum time to wait.

        Returns:
            List of completed tasks.
        """
        start = time.time()
        while not self._task_queue.empty():
            if timeout and (time.time() - start) > timeout:
                self._logger.warning("Timeout waiting for task completion")
                break
            await asyncio.sleep(0.5)

        return list(self._completed_tasks)


async def main() -> None:
    """Main entry point for the Aegis orchestrator."""
    # Set up logging
    setup_logger(
        name="aegis",
        log_level=20,  # INFO
    )

    logger = AgentLogger("main")
    logger.info("Initializing Aegis Multi-Agent System...")

    # Create and start orchestrator
    orchestrator = OrchestratorAgent()

    try:
        await orchestrator.start()
        logger.info("Aegis system started successfully")

        # Example: Submit some tasks
        await orchestrator.submit_task(
            description="Check system status",
            agent_type="onchain",
            priority=TaskPriority.LOW,
        )

        await orchestrator.submit_task(
            description="Market trend analysis",
            agent_type="researcher",
            priority=TaskPriority.MEDIUM,
            payload={"action": "market_trend", "topic": "ethereum"},
        )

        await orchestrator.submit_task(
            description="QA review of system output",
            agent_type="qa",
            priority=TaskPriority.HIGH,
            payload={
                "review_type": "output_review",
                "data": {"result": "sample data", "value": 42},
                "required_fields": ["result"],
            },
        )

        # Wait for tasks to complete
        completed = await orchestrator.wait_for_completion(timeout=30.0)
        logger.info(f"Completed {len(completed)} tasks")

        # Get final status
        status = await orchestrator.get_system_status()
        logger.info(f"System status: {json.dumps(status, indent=2)}")

    except KeyboardInterrupt:
        logger.info("Received shutdown signal")
    except Exception as e:
        logger.error(f"System error: {e}")
    finally:
        await orchestrator.stop()
        logger.info("Aegis system shutdown complete")


if __name__ == "__main__":
    asyncio.run(main())
