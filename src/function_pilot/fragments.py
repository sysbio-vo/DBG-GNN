"""Parent-protein fragments. Weak labels come from the parent, not the window."""

from __future__ import annotations

from dataclasses import dataclass

from function_pilot.config import FRAGMENT_LENGTHS, MIN_FRAGMENT_AA


@dataclass(frozen=True)
class Fragment:
    fragment_id: str
    protein_id: str
    length: int
    start: int
    end: int
    position: str
    sequence: str


def make_fragments(
    sequences: dict[str, str],
    lengths: tuple[int, ...] = FRAGMENT_LENGTHS,
    min_len: int = MIN_FRAGMENT_AA,
) -> list[Fragment]:
    fragments: list[Fragment] = []
    for protein_id, sequence in sequences.items():
        protein_len = len(sequence)
        seen: set[tuple[int, int]] = set()
        for length in lengths:
            if protein_len < length or length < min_len:
                continue
            windows = (
                ("nterm", 0),
                ("middle", (protein_len - length) // 2),
                ("cterm", protein_len - length),
            )
            for position, start in windows:
                end = start + length
                if (start, end) in seen:
                    continue
                seen.add((start, end))
                fragment_id = f"{protein_id}:{start}-{end}:{position}"
                fragments.append(
                    Fragment(
                        fragment_id=fragment_id,
                        protein_id=protein_id,
                        length=length,
                        start=start,
                        end=end,
                        position=position,
                        sequence=sequence[start:end],
                    )
                )
    return fragments
