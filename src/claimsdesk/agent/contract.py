"""The answer contract and the record of one agent run."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    tool: str
    args: dict


class AgentAnswer(BaseModel):
    """
    Every answer must fit this contract. An answer with status "answered"
    carries a number, and that number must be traceable to a tool call made
    in the same run; otherwise the agent abstains. It never guesses a number.
    """
    status: Literal["answered", "abstained", "refused"]
    answer_text: str
    numeric_value: Optional[float] = None
    source_tool_calls: List[ToolCall] = Field(default_factory=list)
    reason_if_not_answered: Optional[str] = None


@dataclass
class AgentRun:
    """One question, start to finish: the answer plus what happened on the way."""
    answer: AgentAnswer
    backend: str = "stub"
    tool_events: list = field(default_factory=list)   # {"tool", "args", "result"} or {"tool", "args", "error"}
    model_calls: int = 0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    flags: dict = field(default_factory=dict)
    transcript: list = field(default_factory=list)

    # Convenience so callers can treat a run like its answer.
    @property
    def status(self):
        return self.answer.status

    @property
    def numeric_value(self):
        return self.answer.numeric_value

    @property
    def answer_text(self):
        return self.answer.answer_text

    @property
    def source_tool_calls(self):
        return self.answer.source_tool_calls

    @property
    def reason_if_not_answered(self):
        return self.answer.reason_if_not_answered
