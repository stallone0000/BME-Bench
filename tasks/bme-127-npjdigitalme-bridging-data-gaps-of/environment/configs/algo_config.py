from dataclasses import dataclass

@dataclass
class TuckERConfig:
    entity_num: int
    relation_num: int = 3
    input_dropout: float = 0.
    hidden_dropout1: float = 0.
    hidden_dropout2: float = 0.
