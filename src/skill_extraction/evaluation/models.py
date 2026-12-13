from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Optional

from src.skill_extraction.data.models import Span

@dataclass
class EvalResult:
    f1: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int


class PredictionErrorType:
    BOUNDARY_ERROR = "Boundary Error"
    MISSING_SPAN = "Missing Span"
    SPURIOUS_SPAN = "Spurious Span"
    UNSEEN_EXPRESSION = "Unseen Expression"

@dataclass
class PredictionError:
    sentence: str
    error_type: PredictionErrorType
    gold_span: Optional[Span] = None
    predicted_span: Optional[Span] = None
