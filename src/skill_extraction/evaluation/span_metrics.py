

 # Span-based metrics

from src.skill_extraction.data.models import Span
from src.skill_extraction.evaluation.models import EvalResult

def calculate_precision(
    tp: int,
    fp: int
) -> float:
    if not tp or not fp:
        return 0

    if tp < 0 or fp < 0:
        return 0
    
    return tp/(tp + fp)

def calculate_recall(
    tp: int,
    fn: int
) -> float:
    if not tp or not fn:
        return 0

    if tp < 0 or fn < 0:
        return 0

    return tp/(tp + fn)

def calculate_f1(
    precision: float,
    recall: float
) -> float:
    if not precision or not recall:
        return 0.0

    if precision < 0.0 or recall < 0.0:
        return 0.0

    return 2.0*(precision*recall)/(precision + recall)

def evaluate_strict_spans(
    gold_spans: list[Span],
    predicted_spans: list[Span]
) -> EvalResult:
    if not gold_spans or not predicted_spans:
        return EvalResult(
            precision=0,
            recall=0,
            f1=0,
            tp=0,
            fp=0,
            fn=0
        )

    tp, fp, fn = 0, 0, 0

    for span in predicted_spans:
        if span in gold_spans:
            tp+=1
        else:
            fp+=1

    for span in gold_spans:
        if span not in predicted_spans:
            fn+=1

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
