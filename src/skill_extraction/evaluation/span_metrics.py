

 # Span-based metrics

from src.skill_extraction.data.models import Span
from src.skill_extraction.evaluation.models import EvalResult
from collections import Counter

def calculate_precision(
    tp: int,
    fp: int
) -> float:
    if tp < 0 or fp < 0:
        raise ValueError(
            "Counts cannot be negative"
        )
    
    denominator = tp + fp
    return tp/denominator if denominator else 0.0

def calculate_recall(
    tp: int,
    fn: int
) -> float:
    if tp < 0 or fn < 0:
        raise ValueError(
            "Counts cannot be negative"
        )

    denominator = tp + fn

    return tp/denominator if denominator else 0.0

def calculate_f1(
    precision: float,
    recall: float
) -> float:
    if precision < 0.0 or recall < 0.0:
        raise ValueError(
            "Metrics cannot be negative"
        )

    denominator = precision + recall

    return (
        2.0*precision*recall/(precision + recall)
       if denominator else 0.0
    ) 

def evaluate_strict_spans(
    gold_spans: list[Span],
    predicted_spans: list[Span]
) -> EvalResult:

    def span_key(span: Span):
        return (
            span.start_index,
            span.end_index
        )

    gold_counts = Counter(
        span_key(span) for span in gold_spans
    )
    predicted_counts = Counter(
        span_key(span) for span in predicted_spans
    )

    tp = sum(
        (gold_counts & predicted_counts).values()
    )

    fp = len(predicted_spans) - tp
    fn = len(gold_spans) - tp

    precision = calculate_precision(
        tp=tp,
        fp=fp
    )

    recall = calculate_recall(
        tp=tp,
        fn=fn
    )

    f1 = calculate_f1(
        precision=precision,
        recall=recall
    )

    return EvalResult(
        f1=f1,
        precision=precision,
        recall=recall,
        tp=tp,
        fp=fp,
        fn=fn
    )
