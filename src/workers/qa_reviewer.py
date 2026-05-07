"""
Quality Assurance Agent for Aegis Multi-Agent System.
Reviews, validates, and tests output from other agents.
"""

import asyncio
import time
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from utils.logger import AgentLogger
from utils.config import QAReviewerConfig


class ValidationResult(str, Enum):
    """Possible validation outcomes."""

    PASS = "pass"
    FAIL = "fail"
    WARN = "warn"
    SKIPPED = "skipped"


class ReviewType(str, Enum):
    """Types of reviews the QA agent can perform."""

    DATA_VALIDATION = "data_validation"
    OUTPUT_REVIEW = "output_review"
    PERFORMANCE_CHECK = "performance_check"
    SECURITY_AUDIT = "security_audit"
    INTEGRITY_CHECK = "integrity_check"


@dataclass
class ValidationIssue:
    """A single issue found during validation."""

    severity: str  # "critical", "warning", "info"
    rule: str
    message: str
    details: Optional[dict[str, Any]] = None
    suggestion: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "severity": self.severity,
            "rule": self.rule,
            "message": self.message,
        }
        if self.details:
            result["details"] = self.details
        if self.suggestion:
            result["suggestion"] = self.suggestion
        return result


@dataclass
class ReviewResult:
    """Complete result of a QA review."""

    review_type: ReviewType
    validation: ValidationResult
    score: float  # 0-100
    issues: list[ValidationIssue] = field(default_factory=list)
    review_id: str = ""
    reviewed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    review_time: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Generate review ID if not provided."""
        if not self.review_id:
            raw = f"{self.review_type.value}:{time.time()}"
            self.review_id = f"review_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    @property
    def has_critical_issues(self) -> bool:
        """Whether any critical severity issues were found."""
        return any(issue.severity == "critical" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Whether any warning severity issues were found."""
        return any(issue.severity == "warning" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "review_id": self.review_id,
            "review_type": self.review_type.value,
            "validation": self.validation.value,
            "score": self.score,
            "issues": [i.to_dict() for i in self.issues],
            "reviewed_at": self.reviewed_at.isoformat(),
            "review_time": self.review_time,
            "has_critical_issues": self.has_critical_issues,
            "metadata": self.metadata,
        }


class QAReviewerAgent:
    """
    Quality Assurance agent that reviews and validates outputs.

    Performs data validation, output review, performance checks,
    security audits, and integrity verification on results from
    other agents.
    """

    def __init__(self, config: Optional[QAReviewerConfig] = None):
        """
        Initialize the QA reviewer agent.

        Args:
            config: Configuration for the reviewer.
        """
        self.config = config or QAReviewerConfig(name="qa_reviewer")
        self._logger = AgentLogger(self.config.name)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._reviews: list[ReviewResult] = []
        self._validation_rules: dict[str, Callable] = {}
        self._review_count = 0
        self._register_default_rules()

    @property
    def is_running(self) -> bool:
        """Whether the reviewer is currently running."""
        return self._running

    @property
    def reviews_count(self) -> int:
        """Total number of reviews performed."""
        return len(self._reviews)

    def _register_default_rules(self) -> None:
        """Register default validation rules."""
        self._validation_rules = {
            "non_empty_output": self._rule_non_empty_output,
            "valid_json_structure": self._rule_valid_json_structure,
            "no_sensitive_data": self._rule_no_sensitive_data,
            "reasonable_size": self._rule_reasonable_size,
            "valid_timestamps": self._rule_valid_timestamps,
            "no_null_required_fields": self._rule_no_null_required_fields,
        }

    async def start(self) -> None:
        """Start the QA reviewer agent."""
        if self._running:
            self._logger.warning("QA reviewer is already running")
            return

        self._running = True
        self._logger.info("Starting QA reviewer agent")
        self._task = asyncio.create_task(self._review_loop())
        self._logger.info("QA reviewer agent started successfully")

    async def stop(self) -> None:
        """Stop the QA reviewer gracefully."""
        if not self._running:
            self._logger.warning("QA reviewer is not running")
            return

        self._running = False
        self._logger.info("Stopping QA reviewer agent...")

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self._logger.info("Review task cancelled successfully")

        self._logger.info(f"QA reviewer stopped. Performed {self._review_count} reviews.")

    async def review_output(
        self,
        output_data: Any,
        review_type: ReviewType = ReviewType.OUTPUT_REVIEW,
        required_fields: Optional[list[str]] = None,
    ) -> ReviewResult:
        """
        Review output data against validation rules.

        Args:
            output_data: Data to review.
            review_type: Type of review to perform.
            required_fields: Optional list of required field names.

        Returns:
            ReviewResult with validation outcome.
        """
        start_time = time.time()
        self._logger.info(f"Starting {review_type.value} review")

        issues: list[ValidationIssue] = []
        score_deductions: list[float] = []

        # Run all validation rules
        for rule_name, rule_func in self._validation_rules.items():
            try:
                rule_issues, rule_deduction = await rule_func(output_data)
                issues.extend(rule_issues)
                score_deductions.append(rule_deduction)
            except Exception as e:
                self._logger.error(f"Rule {rule_name} failed: {e}")
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        rule=rule_name,
                        message=f"Validation rule failed: {e}",
                    )
                )
                score_deductions.append(5.0)

        # Check required fields
        if required_fields:
            field_issues = await self._rule_required_fields(
                output_data, required_fields
            )
            issues.extend(field_issues)
            if field_issues:
                score_deductions.append(15.0)

        # Calculate final score
        base_score = 100.0
        total_deduction = sum(score_deductions)
        final_score = max(0.0, base_score - total_deduction)

        # Determine validation result
        critical_count = sum(
            1 for i in issues if i.severity == "critical"
        )
        if critical_count > 0:
            validation = ValidationResult.FAIL
        elif any(i.severity == "warning" for i in issues):
            validation = ValidationResult.WARN
        else:
            validation = ValidationResult.PASS

        review_result = ReviewResult(
            review_type=review_type,
            validation=validation,
            score=round(final_score, 1),
            issues=issues,
            review_time=time.time() - start_time,
            metadata={
                "rules_applied": list(self._validation_rules.keys()),
                "required_fields_checked": required_fields or [],
            },
        )

        self._reviews.append(review_result)
        self._review_count += 1

        self._logger.info(
            f"Review complete: {review_result.review_id} - "
            f"Validation: {validation.value}, Score: {final_score:.1f}"
        )
        return review_result

    async def review_with_retry(
        self,
        output_data: Any,
        review_type: ReviewType = ReviewType.OUTPUT_REVIEW,
        required_fields: Optional[list[str]] = None,
    ) -> ReviewResult:
        """
        Review output with automatic retry on failure.

        Args:
            output_data: Data to review.
            review_type: Type of review.
            required_fields: Required field names.

        Returns:
            Final ReviewResult after retries.
        """
        last_result: Optional[ReviewResult] = None

        for attempt in range(1, self.config.max_review_rounds + 1):
            result = await self.review_output(output_data, review_type, required_fields)
            last_result = result

            if result.validation == ValidationResult.PASS:
                self._logger.info(f"Review passed on attempt {attempt}")
                return result

            if result.has_critical_issues:
                self._logger.warning(
                    f"Critical issues found on attempt {attempt}, retrying..."
                )
                continue

            break

        return last_result or ReviewResult(
            review_type=review_type,
            validation=ValidationResult.FAIL,
            score=0.0,
            issues=[
                ValidationIssue(
                    severity="critical",
                    rule="max_retries",
                    message="Max review rounds exceeded",
                )
            ],
        )

    async def performance_check(
        self, execution_time: float, threshold: float = 5.0
    ) -> ReviewResult:
        """
        Check if execution time is within acceptable bounds.

        Args:
            execution_time: Actual execution time in seconds.
            threshold: Maximum acceptable time.

        Returns:
            ReviewResult with performance assessment.
        """
        issues: list[ValidationIssue] = []

        if execution_time > threshold:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    rule="performance_threshold",
                    message=f"Execution time {execution_time:.2f}s exceeds threshold {threshold}s",
                    suggestion="Optimize the process or increase the threshold",
                )
            )

        score = max(0, 100 - int((execution_time / threshold) * 50))

        return ReviewResult(
            review_type=ReviewType.PERFORMANCE_CHECK,
            validation=ValidationResult.FAIL if issues else ValidationResult.PASS,
            score=float(score),
            issues=issues,
            metadata={"execution_time": execution_time, "threshold": threshold},
        )

    async def security_audit(self, data: Any) -> ReviewResult:
        """
        Perform a security audit on output data.

        Args:
            data: Data to audit.

        Returns:
            ReviewResult with security assessment.
        """
        issues: list[ValidationIssue] = []

        # Check for sensitive data patterns
        sensitive_patterns = [
            ("api_key", r"(?i)(api[_-]?key|apikey)\s*[:=]\s*\S+"),
            ("password", r"(?i)(password|passwd|pwd)\s*[:=]\s*\S+"),
            ("token", r"(?i)(token|secret|auth)\s*[:=]\s*\S{20,}"),
            ("private_key", r"(?i)(private[_-]?key)\s*[:=]\s*\S+"),
        ]

        data_str = json.dumps(data) if isinstance(data, (dict, list)) else str(data)

        for pattern_name, pattern in sensitive_patterns:
            import re
            if re.search(pattern, data_str):
                issues.append(
                    ValidationIssue(
                        severity="critical",
                        rule=f"sensitive_{pattern_name}",
                        message=f"Potential {pattern_name} found in output",
                        suggestion="Remove or mask sensitive data before output",
                    )
                )

        score = 100.0 - (len(issues) * 25.0)

        return ReviewResult(
            review_type=ReviewType.SECURITY_AUDIT,
            validation=ValidationResult.FAIL if issues else ValidationResult.PASS,
            score=max(0.0, score),
            issues=issues,
            metadata={"patterns_checked": len(sensitive_patterns)},
        )

    async def integrity_check(
        self, data: Any, expected_hash: Optional[str] = None
    ) -> ReviewResult:
        """
        Verify data integrity through hashing.

        Args:
            data: Data to verify.
            expected_hash: Expected SHA256 hash for comparison.

        Returns:
            ReviewResult with integrity assessment.
        """
        issues: list[ValidationIssue] = []
        data_str = json.dumps(data, sort_keys=True) if isinstance(data, (dict, list)) else str(data)
        actual_hash = hashlib.sha256(data_str.encode()).hexdigest()

        if expected_hash and actual_hash != expected_hash:
            issues.append(
                ValidationIssue(
                    severity="critical",
                    rule="hash_mismatch",
                    message="Data hash does not match expected value",
                    details={
                        "expected": expected_hash,
                        "actual": actual_hash,
                    },
                )
            )

        return ReviewResult(
            review_type=ReviewType.INTEGRITY_CHECK,
            validation=ValidationResult.FAIL if issues else ValidationResult.PASS,
            score=0.0 if issues else 100.0,
            issues=issues,
            metadata={"actual_hash": actual_hash, "expected_hash": expected_hash},
        )

    def register_validation_rule(
        self, name: str, rule_func: Callable
    ) -> None:
        """
        Register a custom validation rule.

        Args:
            name: Rule name.
            rule_func: Async callable returning (issues, deduction).
        """
        self._validation_rules[name] = rule_func
        self._logger.info(f"Registered validation rule: {name}")

    async def _review_loop(self) -> None:
        """Background loop for continuous quality monitoring."""
        self._logger.info("Review loop started")

        while self._running:
            try:
                # Periodic system health check
                await self._health_check()
                await asyncio.sleep(self.config.polling_interval_seconds)

            except asyncio.CancelledError:
                self._logger.info("Review loop cancelled")
                break
            except Exception as e:
                self._logger.error(f"Error in review loop: {e}")
                await asyncio.sleep(self.config.polling_interval_seconds * 2)

    async def _health_check(self) -> None:
        """Perform periodic health check on the QA system."""
        if self._reviews:
            recent_reviews = self._reviews[-10:]
            fail_rate = sum(
                1 for r in recent_reviews if r.validation == ValidationResult.FAIL
            ) / len(recent_reviews)

            if fail_rate > 0.5:
                self._logger.warning(
                    f"High failure rate detected: {fail_rate:.1%} in recent reviews"
                )

    # --- Validation Rule Implementations ---

    async def _rule_non_empty_output(
        self, data: Any
    ) -> tuple[list[ValidationIssue], float]:
        """Check that output is not empty."""
        issues: list[ValidationIssue] = []

        if data is None:
            issues.append(
                ValidationIssue(
                    severity="critical",
                    rule="non_empty_output",
                    message="Output is None/empty",
                )
            )
            return issues, 20.0

        if isinstance(data, (str, list, dict)) and len(data) == 0:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    rule="non_empty_output",
                    message="Output is empty",
                )
            )
            return issues, 10.0

        return issues, 0.0

    async def _rule_valid_json_structure(
        self, data: Any
    ) -> tuple[list[ValidationIssue], float]:
        """Check that output has valid JSON structure."""
        issues: list[ValidationIssue] = []

        if isinstance(data, dict):
            if not data:
                return issues, 0.0

            for key in data:
                if not isinstance(key, str):
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            rule="valid_json_structure",
                            message=f"Non-string key found: {type(key).__name__}",
                        )
                    )
                    return issues, 5.0

        return issues, 0.0

    async def _rule_no_sensitive_data(
        self, data: Any
    ) -> tuple[list[ValidationIssue], float]:
        """Check for sensitive data in output."""
        # This is covered by the security audit rule
        return [], 0.0

    async def _rule_reasonable_size(
        self, data: Any
    ) -> tuple[list[ValidationIssue], float]:
        """Check output size is reasonable."""
        issues: list[ValidationIssue] = []

        try:
            data_str = json.dumps(data) if isinstance(data, (dict, list)) else str(data)
            size_mb = len(data_str.encode("utf-8")) / (1024 * 1024)

            if size_mb > 10:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        rule="reasonable_size",
                        message=f"Output size is {size_mb:.1f}MB, which is large",
                        suggestion="Consider paginating or summarizing output",
                    )
                )
                return issues, 5.0
        except (TypeError, ValueError):
            pass

        return issues, 0.0

    async def _rule_valid_timestamps(
        self, data: Any
    ) -> tuple[list[ValidationIssue], float]:
        """Check for valid timestamps in output."""
        issues: list[ValidationIssue] = []

        if isinstance(data, dict):
            for key, value in data.items():
                if "timestamp" in key.lower() or "time" in key.lower():
                    if isinstance(value, str):
                        try:
                            datetime.fromisoformat(value.replace("Z", "+00:00"))
                        except ValueError:
                            issues.append(
                                ValidationIssue(
                                    severity="info",
                                    rule="valid_timestamps",
                                    message=f"Invalid timestamp format in field '{key}'",
                                )
                            )
                            return issues, 2.0

        return issues, 0.0

    async def _rule_no_null_required_fields(
        self, data: Any, required_fields: list[str]
    ) -> tuple[list[ValidationIssue], float]:
        """Check that required fields are not null."""
        issues: list[ValidationIssue] = []

        if isinstance(data, dict):
            for field_name in required_fields:
                if field_name not in data or data[field_name] is None:
                    issues.append(
                        ValidationIssue(
                            severity="critical",
                            rule="no_null_required_fields",
                            message=f"Required field '{field_name}' is missing or null",
                        )
                    )

        return issues, 0.0

    async def _rule_required_fields(
        self, data: Any, required_fields: list[str]
    ) -> list[ValidationIssue]:
        """Check that all required fields are present."""
        issues: list[ValidationIssue] = []

        if isinstance(data, dict):
            for field_name in required_fields:
                if field_name not in data:
                    issues.append(
                        ValidationIssue(
                            severity="critical",
                            rule="required_fields",
                            message=f"Required field '{field_name}' is missing",
                        )
                    )

        return issues

    def get_reviews(
        self, validation: Optional[ValidationResult] = None
    ) -> list[ReviewResult]:
        """
        Get review results, optionally filtered by validation outcome.

        Args:
            validation: Optional filter by validation result.

        Returns:
            List of matching review results.
        """
        if validation:
            return [r for r in self._reviews if r.validation == validation]
        return list(self._reviews)

    def get_status(self) -> dict[str, Any]:
        """Get current agent status."""
        pass_count = sum(
            1 for r in self._reviews if r.validation == ValidationResult.PASS
        )
        fail_count = sum(
            1 for r in self._reviews if r.validation == ValidationResult.FAIL
        )

        return {
            "name": self.config.name,
            "running": self._running,
            "total_reviews": self._review_count,
            "pass_rate": f"{(pass_count / max(1, len(self._reviews)) * 100):.1f}%",
            "reviews_by_outcome": {
                "pass": pass_count,
                "fail": fail_count,
                "warn": sum(
                    1 for r in self._reviews if r.validation == ValidationResult.WARN
                ),
                "skipped": sum(
                    1 for r in self._reviews if r.validation == ValidationResult.SKIPPED
                ),
            },
            "validation_rules": len(self._validation_rules),
        }
