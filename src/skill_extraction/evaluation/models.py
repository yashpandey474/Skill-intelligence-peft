from dataclasses import dataclass

@dataclass
class EvalResult:
    f1: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int