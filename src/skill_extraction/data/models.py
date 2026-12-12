
from dataclasses import dataclass

@dataclass
class Span:
    start_index: int
    end_index: int
    entity_string: str

