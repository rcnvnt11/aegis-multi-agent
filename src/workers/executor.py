"""
Task Executor Agent for Aegis Multi-Agent System.
Executes automated tasks including API calls, webhooks, and scheduled jobs.
"""

import asyncio
import time
import json
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from utils.logger import AgentLogger
from utils.config import TaskExecutorConfig


class TaskType(str, Enum):
    """Types of tasks the executor can handle."""

    API_CALL = "api_call"
    WEBHOOK = "webhook"
    DATA_FETCH = "data_fetch"
    CONTRACT_EXECUTION = "contract_execution"
    SCHEDULED_JOB = "scheduled_job"
    CUSTOM_SCRIPT = "custom_script"


class TaskStatus(str, Enum):
    """Status of a task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


@dataclass
class TaskRequest:
    """Request for task execution."""

    task_type: TaskType
    payload: dict[str, Any]
    priority: int = 5
    timeout: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""

    def __post_init__(self) -> None:
        """Generate task ID if not provided."""
        if not self.task_id:
            raw = f"{self.task_type.value}:{time.time()}:{json.dumps(self.payload, sort_keys=True)}"
            self.task_id = f"task_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


@dataclass
class TaskResult:
    """Result of task execution."""

    task_id: str
    status: TaskStatus
    result_data: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    retries: int = 0
    completed_at: Optional[datetime] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "result_data": self.result_data,
            "error": self.error,
            "execution_time": self.execution_time,
            "retries": self.retries,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


@dataclass
class ExecutionStats:
    """Statistics for task execution."""

    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    cancelled_tasks: int = 0
    total_execution_time: float = 0.0
    average_execution_time: float = 0.0

    def record_completion(self, execution_time: float) -> None:
        """Record a successful task completion."""
        self.completed_tasks += 1
        self.total_execution_time += execution_time
        self._update_average()

    def record_failure(self) -> None:
        """Record a task failure."""
        self.failed_tasks += 1

    def record_cancellation(self) -> None:
        """Record a task cancellation."""
        self.cancelled_tasks += 1

    def _update_average(self) -> None:
        """Update the average execution time."""
        if self.completed_tasks > 0:
            self.average_execution_time = (
                self.total_execution_time / self.completed_tasks
            )


class TaskExecutorAgent:
    """
    Task execution agent that handles various automated tasks.

    Executes API calls, sends webhooks, runs scheduled jobs,
    and manages task queues with retry logic.
    """

    def __init__(self, config: Optional[TaskExecutorConfig] = None):
        """
        Initialize the task executor agent.

        Args:
            config: Configuration for the executor.
        """
        self.config = config or TaskExecutorConfig(name="task_executor")
        self._logger = AgentLogger(self.config.name)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._task_queue: asyncio.Queue[TaskRequest] = asyncio.Queue(
            maxsize=self.config.max_concurrent_tasks
        )
        self._completed_tasks: list[TaskResult] = []
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._handlers: dict[TaskType, Callable] = {}
        self._stats = ExecutionStats()
        self._register_default_handlers()

    @property
    def is_running(self) -> bool:
        """Whether the executor is currently running."""
        return self._running

    @property
    def queue_size(self) -> int:
        """Current number of tasks in the queue."""
        return self._task_queue.qsize()

    @property
    def active_task_count(self) -> int:
        """Current number of active tasks."""
        return len(self._active_tasks)

    def _register_default_handlers(self) -> None:
        """Register default task handlers."""
        self._handlers = {
            TaskType.API_CALL: self._handle_api_call,
            TaskType.WEBHOOK: self._handle_webhook,
            TaskType.DATA_FETCH: self._handle_data_fetch,
            TaskType.CONTRACT_EXECUTION: self._handle_contract_execution,
            TaskType.SCHEDULED_JOB: self._handle_scheduled_job,
            TaskType.CUSTOM_SCRIPT: self._handle_custom_script,
        }

    async def start(self) -> None:
        """Start the task executor."""
        if self._running:
            self._logger.warning("Task executor is already running")
            return

        self._running = True
        self._logger.info("Starting task executor agent")
        self._task = asyncio.create_task(self._execution_loop())
        self._logger.info("Task executor agent started successfully")

    async def stop(self) -> None:
        """Stop the task executor gracefully."""
        if not self._running:
            self._logger.warning("Task executor is not running")
            return

        self._running = False
        self._logger.info("Stopping task executor agent...")

        # Cancel active tasks
        for task_id, task in self._active_tasks.items():
            task.cancel()
            self._logger.info(f"Cancelling active task: {task_id}")

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self._logger.info("Execution task cancelled successfully")

        self._logger.info(f"Task executor stopped. Stats: {self._stats}")

    async def submit_task(self, request: TaskRequest) -> TaskResult:
        """
        Submit a task for execution.

        Args:
            request: Task request to execute.

        Returns:
            TaskResult with execution outcome.
        """
        self._stats.total_tasks += 1
        self._logger.info(f"Submitting task: {request.task_id} (type: {request.task_type.value})")

        try:
            await self._task_queue.put(request)
            result = await self._execute_task(request)
            self._completed_tasks.append(result)
            return result

        except asyncio.QueueFull:
            self._stats.failed_tasks += 1
            self._logger.error(f"Task queue full, rejecting task: {request.task_id}")
            return TaskResult(
                task_id=request.task_id,
                status=TaskStatus.FAILED,
                error="Task queue is full",
                completed_at=datetime.now(timezone.utc),
            )

    async def _execution_loop(self) -> None:
        """Main execution loop processing tasks from the queue."""
        self._logger.info("Execution loop started")

        while self._running:
            try:
                request = await asyncio.wait_for(
                    self._task_queue.get(), timeout=1.0
                )
                await self._execute_task(request)

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                self._logger.info("Execution loop cancelled")
                break
            except Exception as e:
                self._stats.failed_tasks += 1
                self._logger.error(f"Error in execution loop: {e}")

    async def _execute_task(
        self, request: TaskRequest, retries: int = 0
    ) -> TaskResult:
        """
        Execute a single task with retry logic.

        Args:
            request: Task request to execute.
            retries: Current retry count.

        Returns:
            TaskResult with execution outcome.
        """
        start_time = time.time()
        handler = self._handlers.get(request.task_type)

        if not handler:
            return TaskResult(
                task_id=request.task_id,
                status=TaskStatus.FAILED,
                error=f"No handler registered for task type: {request.task_type.value}",
                execution_time=time.time() - start_time,
                retries=retries,
                completed_at=datetime.now(timezone.utc),
            )

        timeout = request.timeout or self.config.default_timeout

        try:
            self._active_tasks[request.task_id] = asyncio.current_task()  # type: ignore[arg-type]
            result_data = await asyncio.wait_for(handler(request), timeout=timeout)

            execution_time = time.time() - start_time
            result = TaskResult(
                task_id=request.task_id,
                status=TaskStatus.COMPLETED,
                result_data=result_data,
                execution_time=execution_time,
                retries=retries,
                completed_at=datetime.now(timezone.utc),
            )

            self._stats.record_completion(execution_time)
            self._logger.info(
                f"Task {request.task_id} completed in {execution_time:.2f}s"
            )
            return result

        except asyncio.TimeoutError:
            self._stats.failed_tasks += 1
            self._logger.error(f"Task {request.task_id} timed out after {timeout}s")
            return TaskResult(
                task_id=request.task_id,
                status=TaskStatus.FAILED,
                error=f"Task timed out after {timeout}s",
                execution_time=time.time() - start_time,
                retries=retries,
                completed_at=datetime.now(timezone.utc),
            )

        except Exception as e:
            max_retries = self.config.max_retries
            if retries < max_retries:
                self._logger.warning(
                    f"Task {request.task_id} failed, retry {retries + 1}/{max_retries}: {e}"
                )
                await asyncio.sleep(self.config.webhook_retry_delay)
                return await self._execute_task(request, retries=retries + 1)

            self._stats.failed_tasks += 1
            self._logger.error(f"Task {request.task_id} failed after {max_retries} retries: {e}")
            return TaskResult(
                task_id=request.task_id,
                status=TaskStatus.FAILED,
                error=str(e),
                execution_time=time.time() - start_time,
                retries=retries,
                completed_at=datetime.now(timezone.utc),
            )

        finally:
            self._active_tasks.pop(request.task_id, None)

    async def _handle_api_call(self, request: TaskRequest) -> dict[str, Any]:
        """
        Handle an API call task.

        Args:
            request: Task request with API details.

        Returns:
            API response data.
        """
        url = request.payload.get("url", "")
        method = request.payload.get("method", "GET").upper()
        headers = request.payload.get("headers", {})
        body = request.payload.get("body")

        # Validate domain
        if not self._is_domain_allowed(url):
            raise ValueError(f"Domain not allowed: {url}")

        self._logger.debug(f"Executing API call: {method} {url}")
        # Placeholder for actual HTTP call
        return {
            "status": 200,
            "data": {"message": f"API call {method} {url} executed"},
            "url": url,
            "method": method,
        }

    async def _handle_webhook(self, request: TaskRequest) -> dict[str, Any]:
        """
        Handle a webhook task with retry logic.

        Args:
            request: Task request with webhook details.

        Returns:
            Webhook delivery status.
        """
        url = request.payload.get("url", "")
        data = request.payload.get("data", {})

        if not self._is_domain_allowed(url):
            raise ValueError(f"Domain not allowed: {url}")

        self._logger.debug(f"Sending webhook to: {url}")

        for attempt in range(1, self.config.webhook_retry_count + 1):
            try:
                # Placeholder for actual webhook delivery
                return {
                    "delivered": True,
                    "url": url,
                    "attempt": attempt,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                if attempt == self.config.webhook_retry_count:
                    raise
                await asyncio.sleep(self.config.webhook_retry_delay)

        return {"delivered": False, "url": url, "error": "Max retries exceeded"}

    async def _handle_data_fetch(self, request: TaskRequest) -> dict[str, Any]:
        """Handle a data fetching task."""
        source = request.payload.get("source", "")
        params = request.payload.get("params", {})

        self._logger.debug(f"Fetching data from: {source}")
        # Placeholder for actual data fetching
        return {
            "source": source,
            "params": params,
            "data": [],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }

    async def _handle_contract_execution(self, request: TaskRequest) -> dict[str, Any]:
        """Handle smart contract execution task."""
        contract = request.payload.get("contract", "")
        method = request.payload.get("method", "")
        args = request.payload.get("args", [])

        self._logger.debug(f"Executing contract: {contract}.{method}")
        # Placeholder for actual contract execution
        return {
            "contract": contract,
            "method": method,
            "args": args,
            "executed_at": datetime.now(timezone.utc).isoformat(),
        }

    async def _handle_scheduled_job(self, request: TaskRequest) -> dict[str, Any]:
        """Handle a scheduled job task."""
        job_id = request.payload.get("job_id", "")
        schedule = request.payload.get("schedule", "")

        self._logger.debug(f"Running scheduled job: {job_id}")
        # Placeholder for actual job execution
        return {
            "job_id": job_id,
            "schedule": schedule,
            "executed_at": datetime.now(timezone.utc).isoformat(),
        }

    async def _handle_custom_script(self, request: TaskRequest) -> dict[str, Any]:
        """Handle a custom script execution task."""
        script = request.payload.get("script", "")

        self._logger.debug("Executing custom script")
        # Placeholder for actual script execution
        return {
            "script_hash": hashlib.sha256(script.encode()).hexdigest(),
            "executed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _is_domain_allowed(self, url: str) -> bool:
        """
        Check if a URL's domain is in the allowed list.

        Args:
            url: URL to check.

        Returns:
            True if domain is allowed.
        """
        if "*" in self.config.allowed_domains:
            return True

        try:
            domain = urlparse(url).netloc
            return domain in self.config.allowed_domains
        except Exception:
            return False

    def register_handler(self, task_type: TaskType, handler: Callable) -> None:
        """
        Register a custom task handler.

        Args:
            task_type: Type of task to handle.
            handler: Async callable that handles the task.
        """
        self._handlers[task_type] = handler
        self._logger.info(f"Registered handler for {task_type.value}")

    def get_completed_tasks(self) -> list[TaskResult]:
        """Get all completed task results."""
        return list(self._completed_tasks)

    def get_active_tasks(self) -> dict[str, Any]:
        """Get currently active tasks."""
        return {
            task_id: {
                "task_id": task_id,
                "status": "running",
                "cancelled": task.cancelled() if task else False,
            }
            for task_id, task in self._active_tasks.items()
        }

    def get_status(self) -> dict[str, Any]:
        """Get current agent status."""
        return {
            "name": self.config.name,
            "running": self._running,
            "queue_size": self.queue_size,
            "active_tasks": self.active_task_count,
            "completed_tasks": self._stats.completed_tasks,
            "failed_tasks": self._stats.failed_tasks,
            "stats": {
                "total_tasks": self._stats.total_tasks,
                "completed_tasks": self._stats.completed_tasks,
                "failed_tasks": self._stats.failed_tasks,
                "cancelled_tasks": self._stats.cancelled_tasks,
                "average_execution_time": self._stats.average_execution_time,
            },
        }
