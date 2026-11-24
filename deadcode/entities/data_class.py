from dataclasses import dataclass


@dataclass
class Line:
    level: int
    kind: str
    in_loop: bool
    text: str = ""