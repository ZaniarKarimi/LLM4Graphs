# Shared helpers for toy demos (no external APIs)
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class Triple:
    h: str
    r: str
    t: str
    id: str|None = None

def verbalize(triples: List[Triple]) -> str:
    """Deterministic graph→text serialization (IDs and triples)."""
    lines = []
    for i, tr in enumerate(triples):
        tid = tr.id or f"T{i+1:03d}"
        lines.append(f"[{tid}] ({tr.h}) -[{tr.r}]-> ({tr.t})")
    return "\n".join(lines)

def consistent(answer: str, triples: List[Triple]) -> bool:
    """Toy verifier: ensure every claimed (h,r,t) appears in triples by string match."""
    # Very simple placeholder; in real usage, parse structured claims.
    for tr in triples:
        if tr.h in answer and tr.r in answer and tr.t in answer:
            return True
    return False
