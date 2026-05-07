"""
Research & Analysis Agent for Aegis Multi-Agent System.
Analyzes data, identifies trends, and generates reports.
"""

import asyncio
import time
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pathlib import Path

from utils.logger import AgentLogger
from utils.config import ResearcherConfig


class AnalysisType(str, Enum):
    """Types of analysis the researcher can perform."""

    MARKET_TREND = "market_trend"
    TOKEN_ANALYSIS = "token_analysis"
    PROTOCOL_REVIEW = "protocol_review"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    DATA_CORRELATION = "data_correlation"
    REPORT_GENERATION = "report_generation"


@dataclass
class DataPoint:
    """A single data point collected during research."""

    source: str
    timestamp: datetime
    value: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    """Result of a research analysis."""

    analysis_type: AnalysisType
    title: str
    summary: str
    data_points: list[DataPoint] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    confidence_score: float = 0.0
    recommendations: list[str] = field(default_factory=list)
    raw_data: dict[str, Any] = field(default_factory=dict)
    analysis_id: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        """Generate analysis ID if not provided."""
        if not self.analysis_id:
            self.analysis_id = f"analysis_{int(time.time())}_{self.analysis_type.value[:8]}"

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "analysis_id": self.analysis_id,
            "analysis_type": self.analysis_type.value,
            "title": self.title,
            "summary": self.summary,
            "findings": self.findings,
            "confidence_score": self.confidence_score,
            "recommendations": self.recommendations,
            "created_at": self.created_at.isoformat(),
        }

    def to_json(self) -> str:
        """Convert result to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def save_to_file(self, directory: Path) -> Path:
        """
        Save analysis result to a JSON file.

        Args:
            directory: Directory to save the file in.

        Returns:
            Path to the saved file.
        """
        directory.mkdir(parents=True, exist_ok=True)
        filepath = directory / f"{self.analysis_id}.json"
        filepath.write_text(self.to_json())
        return filepath


class ResearchAgent:
    """
    Research & Analysis agent for collecting and analyzing data.

    Gathers data from various sources, performs analysis,
    identifies trends, and generates structured reports.
    """

    def __init__(self, config: Optional[ResearcherConfig] = None):
        """
        Initialize the research agent.

        Args:
            config: Configuration for the researcher.
        """
        self.config = config or ResearcherConfig(name="researcher")
        self._logger = AgentLogger(self.config.name)
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._results: list[AnalysisResult] = []
        self._data_cache: dict[str, Any] = {}
        self._analysis_count = 0

    @property
    def is_running(self) -> bool:
        """Whether the agent is currently running."""
        return self._running

    @property
    def results_count(self) -> int:
        """Total number of analysis results generated."""
        return len(self._results)

    async def start(self) -> None:
        """Start the research agent."""
        if self._running:
            self._logger.warning("Research agent is already running")
            return

        self._running = True
        self._logger.info("Starting research & analysis agent")
        self._task = asyncio.create_task(self._research_loop())
        self._logger.info("Research agent started successfully")

    async def stop(self) -> None:
        """Stop the research agent gracefully."""
        if not self._running:
            self._logger.warning("Research agent is not running")
            return

        self._running = False
        self._logger.info("Stopping research agent...")

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                self._logger.info("Research task cancelled successfully")

        self._logger.info(f"Research agent stopped. Generated {self._analysis_count} analyses.")

    async def analyze_market_trend(
        self,
        topic: str,
        data_sources: Optional[list[str]] = None,
    ) -> AnalysisResult:
        """
        Analyze market trends for a given topic.

        Args:
            topic: The market topic to analyze.
            data_sources: Optional list of data sources to use.

        Returns:
            AnalysisResult with trend analysis.
        """
        sources = data_sources or self.config.data_sources
        self._logger.info(f"Analyzing market trend for: {topic}")

        data_points = await self._collect_data(topic, sources)
        findings = await self._identify_trends(data_points, topic)
        confidence = self._calculate_confidence(data_points, findings)

        result = AnalysisResult(
            analysis_type=AnalysisType.MARKET_TREND,
            title=f"Market Trend Analysis: {topic}",
            summary=self._generate_summary(findings, topic),
            data_points=data_points,
            findings=findings,
            confidence_score=confidence,
            recommendations=self._generate_recommendations(findings, confidence),
            raw_data={"sources": sources, "topic": topic},
        )

        self._results.append(result)
        self._analysis_count += 1
        self._logger.info(f"Market trend analysis complete: {result.analysis_id}")
        return result

    async def analyze_token(self, token_address: str) -> AnalysisResult:
        """
        Perform detailed analysis on a specific token.

        Args:
            token_address: Contract address of the token.

        Returns:
            AnalysisResult with token analysis.
        """
        self._logger.info(f"Analyzing token: {token_address}")

        # Collect token metrics
        token_data = await self._fetch_token_data(token_address)
        data_points = token_data.get("data_points", [])
        findings = await self._identify_token_patterns(data_points, token_address)

        result = AnalysisResult(
            analysis_type=AnalysisType.TOKEN_ANALYSIS,
            title=f"Token Analysis: {token_address[:10]}...",
            summary=self._generate_summary(findings, token_address),
            data_points=data_points,
            findings=findings,
            confidence_score=self._calculate_confidence(data_points, findings),
            recommendations=self._generate_recommendations(findings),
            raw_data={"token_address": token_address},
        )

        self._results.append(result)
        self._analysis_count += 1
        self._logger.info(f"Token analysis complete: {result.analysis_id}")
        return result

    async def analyze_sentiment(
        self, topic: str, text_data: list[str]
    ) -> AnalysisResult:
        """
        Analyze sentiment from text data.

        Args:
            topic: Topic being analyzed.
            text_data: List of text samples to analyze.

        Returns:
            AnalysisResult with sentiment analysis.
        """
        self._logger.info(f"Analyzing sentiment for: {topic}")

        # Placeholder for NLP sentiment analysis
        sentiment_scores = []
        for text in text_data:
            score = self._simple_sentiment_score(text)
            sentiment_scores.append(score)

        avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0.0

        findings = [
            f"Average sentiment score: {avg_sentiment:.2f}",
            f"Number of samples analyzed: {len(text_data)}",
            f"Sentiment range: {min(sentiment_scores):.2f} to {max(sentiment_scores):.2f}",
        ]

        result = AnalysisResult(
            analysis_type=AnalysisType.SENTIMENT_ANALYSIS,
            title=f"Sentiment Analysis: {topic}",
            summary=f"Sentiment analysis of {len(text_data)} samples on '{topic}'",
            findings=findings,
            confidence_score=min(abs(avg_sentiment) * 100, 95.0),
            recommendations=[
                "Monitor sentiment trends over time",
                "Cross-reference with market data",
            ],
            raw_data={"topic": topic, "sample_count": len(text_data)},
        )

        self._results.append(result)
        self._analysis_count += 1
        self._logger.info(f"Sentiment analysis complete: {result.analysis_id}")
        return result

    async def generate_report(
        self, analyses: Optional[list[AnalysisResult]] = None
    ) -> dict[str, Any]:
        """
        Generate a comprehensive report from analysis results.

        Args:
            analyses: Optional list of analyses to include. Uses all if None.

        Returns:
            Dictionary containing the full report.
        """
        target_analyses = analyses or self._results

        report = {
            "report_id": f"report_{int(time.time())}",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_analyses": len(target_analyses),
            "analyses": [a.to_dict() for a in target_analyses],
            "executive_summary": self._generate_executive_summary(target_analyses),
        }

        result = AnalysisResult(
            analysis_type=AnalysisType.REPORT_GENERATION,
            title=f"Comprehensive Report ({len(target_analyses)} analyses)",
            summary=report["executive_summary"],
            findings=[a.summary for a in target_analyses],
            confidence_score=95.0,
            raw_data=report,
        )

        self._results.append(result)
        self._analysis_count += 1
        self._logger.info(f"Report generated: {report['report_id']}")
        return report

    async def _research_loop(self) -> None:
        """Main research loop for continuous data collection."""
        self._logger.info("Research loop started")

        while self._running:
            try:
                # Periodic data refresh
                await self._refresh_data_cache()
                await asyncio.sleep(self.config.polling_interval_seconds)

            except asyncio.CancelledError:
                self._logger.info("Research loop cancelled")
                break
            except Exception as e:
                self._logger.error(f"Error in research loop: {e}")
                await asyncio.sleep(self.config.polling_interval_seconds * 2)

    async def _collect_data(
        self, topic: str, sources: list[str]
    ) -> list[DataPoint]:
        """
        Collect data from specified sources.

        Args:
            topic: Data topic.
            sources: List of data sources.

        Returns:
            List of collected data points.
        """
        data_points: list[DataPoint] = []

        for source in sources:
            try:
                cached = self._data_cache.get(f"{source}:{topic}")
                if cached:
                    data_points.extend(cached)
                else:
                    # Placeholder for actual API calls
                    point = DataPoint(
                        source=source,
                        timestamp=datetime.now(timezone.utc),
                        value=0.0,
                        metadata={"topic": topic, "source": source},
                    )
                    data_points.append(point)
                    self._data_cache[f"{source}:{topic}"] = [point]

            except Exception as e:
                self._logger.warning(f"Failed to collect data from {source}: {e}")

        return data_points

    async def _fetch_token_data(self, token_address: str) -> dict[str, Any]:
        """
        Fetch token data from APIs.

        Args:
            token_address: Contract address.

        Returns:
            Dictionary with token data.
        """
        # Placeholder for actual API calls (CoinGecko, etc.)
        return {
            "token_address": token_address,
            "data_points": [],
            "metadata": {"fetched_at": datetime.now(timezone.utc).isoformat()},
        }

    async def _identify_trends(
        self, data_points: list[DataPoint], topic: str
    ) -> list[str]:
        """Identify trends in collected data."""
        if not data_points:
            return [f"No data available for trend analysis on: {topic}"]

        # Placeholder for actual trend analysis
        return [
            f"Trend identified for: {topic}",
            f"Analyzed {len(data_points)} data points",
        ]

    async def _identify_token_patterns(
        self, data_points: list[DataPoint], token: str
    ) -> list[str]:
        """Identify patterns in token data."""
        return [f"Pattern analysis for token: {token}"]

    async def _refresh_data_cache(self) -> None:
        """Periodically refresh the data cache."""
        cache_size = len(self._data_cache)
        if cache_size > 0:
            self._logger.debug(f"Data cache contains {cache_size} entries")

    def _calculate_confidence(
        self, data_points: list[DataPoint], findings: list[str]
    ) -> float:
        """
        Calculate confidence score for analysis.

        Args:
            data_points: Collected data points.
            findings: Analysis findings.

        Returns:
            Confidence score between 0 and 100.
        """
        if not data_points or not findings:
            return 0.0

        base_score = min(len(data_points) * 5, 50)
        finding_score = min(len(findings) * 10, 40)
        return min(base_score + finding_score, 100.0)

    def _generate_summary(self, findings: list[str], topic: str) -> str:
        """Generate a human-readable summary from findings."""
        return f"Analysis of '{topic}' found {len(findings)} key insights."

    def _generate_recommendations(
        self, findings: list[str], confidence: float = 0.0
    ) -> list[str]:
        """Generate actionable recommendations from findings."""
        if confidence < 30:
            return ["Collect more data before making decisions"]
        elif confidence < 70:
            return ["Consider additional verification before acting"]
        return ["Proceed with recommended actions"]

    def _generate_executive_summary(self, analyses: list[AnalysisResult]) -> str:
        """Generate executive summary for the full report."""
        if not analyses:
            return "No analyses available for summary."

        avg_confidence = sum(a.confidence_score for a in analyses) / len(analyses)
        return (
            f"Executive summary covering {len(analyses)} analyses. "
            f"Average confidence: {avg_confidence:.1f}%"
        )

    def _simple_sentiment_score(self, text: str) -> float:
        """
        Simple sentiment scoring (placeholder for NLP).

        Args:
            text: Input text.

        Returns:
            Sentiment score between -1 and 1.
        """
        positive_words = {"good", "great", "excellent", "positive", "bullish", "up"}
        negative_words = {"bad", "poor", "terrible", "negative", "bearish", "down"}

        words = text.lower().split()
        pos_count = sum(1 for w in words if w in positive_words)
        neg_count = sum(1 for w in words if w in negative_words)
        total = pos_count + neg_count

        if total == 0:
            return 0.0
        return (pos_count - neg_count) / total

    def get_results(self, analysis_type: Optional[AnalysisType] = None) -> list[AnalysisResult]:
        """
        Get analysis results, optionally filtered by type.

        Args:
            analysis_type: Optional filter by analysis type.

        Returns:
            List of matching analysis results.
        """
        if analysis_type:
            return [r for r in self._results if r.analysis_type == analysis_type]
        return list(self._results)

    def get_status(self) -> dict[str, Any]:
        """Get current agent status."""
        return {
            "name": self.config.name,
            "running": self._running,
            "total_analyses": self._analysis_count,
            "results_stored": len(self._results),
            "cache_size": len(self._data_cache),
        }
