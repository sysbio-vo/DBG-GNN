"""Parent-protein fragments. Weak labels come from the parent, not the window."""

from __future__ import annotations

from dataclasses import dataclass

from function_pilot.config import FRAGMENT_LENGTHS, INNER_CROP_AA, MIN_FRAGMENT_AA, OUTER_CROP_AA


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


@dataclass(frozen=True)
class MatchedCrop:
    crop_id: str
    protein_id: str
    position: str
    inner: Fragment
    outer: Fragment


def _window_start(protein_len: int, length: int, position: str) -> int:
    if position == "nterm":
        return 0
    if position == "cterm":
        return protein_len - length
    return (protein_len - length) // 2


def make_matched_crops(
    sequences: dict[str, str],
    inner: int = INNER_CROP_AA,
    outer: int = OUTER_CROP_AA,
) -> list[MatchedCrop]:
    """50 aa windows contained in the matching 200 aa window of the same protein."""
    if inner > outer:
        raise ValueError("inner crop must fit inside the outer crop")
    crops: list[MatchedCrop] = []
    for protein_id, sequence in sequences.items():
        protein_len = len(sequence)
        if protein_len < outer:
            continue
        for position in ("nterm", "middle", "cterm"):
            outer_start = _window_start(protein_len, outer, position)
            outer_end = outer_start + outer
            if position == "nterm":
                inner_start = outer_start
            elif position == "cterm":
                inner_start = outer_end - inner
            else:
                inner_start = outer_start + (outer - inner) // 2
            inner_end = inner_start + inner
            crop_id = f"{protein_id}:{position}"
            inner_frag = Fragment(
                fragment_id=f"{crop_id}:{inner}",
                protein_id=protein_id,
                length=inner,
                start=inner_start,
                end=inner_end,
                position=position,
                sequence=sequence[inner_start:inner_end],
            )
            outer_frag = Fragment(
                fragment_id=f"{crop_id}:{outer}",
                protein_id=protein_id,
                length=outer,
                start=outer_start,
                end=outer_end,
                position=position,
                sequence=sequence[outer_start:outer_end],
            )
            crops.append(MatchedCrop(crop_id, protein_id, position, inner_frag, outer_frag))
    return crops
