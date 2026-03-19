"""
Timing inference and simple schedule analysis for recipe trees.
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import re

from typing import Dict, Iterable, Optional

from recipe_grid.recipe import Ingredient, RecipeTreeNode, Reference, Step, SubRecipe


_NUMBER = r"(?:\d+(?:\.\d+)?|\d+\s+\d+/\d+|\d+/\d+)"
_RANGE_SEP = r"(?:-|to)"
_TIME_PATTERN = re.compile(
    rf"(?P<start>{_NUMBER})(?:\s*(?P<sep>{_RANGE_SEP})\s*(?P<end>{_NUMBER}))?"
    r"\s*(?P<unit>hours?|hrs?|hr|minutes?|mins?|min)\b",
    re.IGNORECASE,
)
_PER_SIDE_PATTERN = re.compile(r"\bper\s+side\b", re.IGNORECASE)


@dataclass(frozen=True)
class DurationEstimate:
    """
    An inferred duration for a step, stored in minutes.
    """

    minutes: float
    inferred_from_range: bool = False
    multiplied_for_per_side: bool = False


@dataclass(frozen=True)
class NodeTiming:
    earliest_start: float
    earliest_finish: float
    latest_start: float
    latest_finish: float
    duration: float

    @property
    def slack(self) -> float:
        return self.latest_start - self.earliest_start

    @property
    def is_critical(self) -> bool:
        return math.isclose(self.slack, 0.0, abs_tol=1e-9)


def _parse_number(text: str) -> float:
    text = text.strip()
    if " " in text and "/" in text:
        integer, fraction = text.split(None, 1)
        numerator, denominator = fraction.split("/", 1)
        return float(integer) + (float(numerator) / float(denominator))
    elif "/" in text:
        numerator, denominator = text.split("/", 1)
        return float(numerator) / float(denominator)
    else:
        return float(text)


def infer_step_duration(step: Step) -> Optional[DurationEstimate]:
    """
    Infer a rough duration for a step from its description text.

    The inference is intentionally conservative for ranged durations: the upper
    bound is used so hints such as "start later" do not cause the recipe to run
    late.
    """

    description = str(step.description)
    match = _TIME_PATTERN.search(description)
    if match is None:
        return None

    start = _parse_number(match.group("start"))
    end_group = match.group("end")
    minutes = _parse_number(end_group) if end_group is not None else start

    unit = match.group("unit").lower()
    if unit.startswith("h"):
        minutes *= 60

    per_side = _PER_SIDE_PATTERN.search(description) is not None
    if per_side:
        minutes *= 2

    return DurationEstimate(
        minutes=minutes,
        inferred_from_range=end_group is not None,
        multiplied_for_per_side=per_side,
    )


def format_duration(minutes: float) -> str:
    """
    Format a duration in minutes for display.
    """

    rounded = round(minutes, 2)
    if math.isclose(rounded, round(rounded), abs_tol=1e-9):
        whole = int(round(rounded))
        hours, mins = divmod(whole, 60)
        if hours and mins:
            return f"{hours} hr {mins} min"
        elif hours:
            return f"{hours} hr"
        else:
            return f"{mins} min"

    if rounded >= 60:
        hours = int(rounded // 60)
        remainder = rounded - (hours * 60)
        if hours and remainder:
            return f"{hours} hr {remainder:g} min"

    return f"{rounded:g} min"


def compute_node_timings(recipe_tree: RecipeTreeNode) -> Dict[RecipeTreeNode, NodeTiming]:
    """
    Compute earliest/latest start and finish times for every node in a recipe tree.
    """

    earliest: Dict[RecipeTreeNode, NodeTiming] = {}

    def walk_earliest(node: RecipeTreeNode) -> float:
        if isinstance(node, (Ingredient, Reference)):
            earliest[node] = NodeTiming(0.0, 0.0, 0.0, 0.0, 0.0)
            return 0.0
        elif isinstance(node, SubRecipe):
            finish = walk_earliest(node.sub_tree)
            earliest[node] = NodeTiming(0.0, finish, 0.0, finish, finish)
            return finish
        elif isinstance(node, Step):
            child_finishes = [walk_earliest(child) for child in node.inputs]
            start = max(child_finishes, default=0.0)
            inferred_duration = infer_step_duration(node)
            duration = inferred_duration.minutes if inferred_duration is not None else 0.0
            finish = start + duration
            earliest[node] = NodeTiming(start, finish, 0.0, 0.0, duration)
            return finish
        else:
            raise NotImplementedError(type(node))

    makespan = walk_earliest(recipe_tree)

    def walk_latest(node: RecipeTreeNode, latest_finish: float) -> None:
        timing = earliest[node]
        latest_start = latest_finish - timing.duration
        earliest[node] = NodeTiming(
            timing.earliest_start,
            timing.earliest_finish,
            latest_start,
            latest_finish,
            timing.duration,
        )

        if isinstance(node, SubRecipe):
            walk_latest(node.sub_tree, latest_finish)
        elif isinstance(node, Step):
            for child in node.inputs:
                walk_latest(child, latest_start)

    walk_latest(recipe_tree, makespan)
    return earliest


def iter_timed_steps(recipe_tree: RecipeTreeNode) -> Iterable[Step]:
    """
    Yield every step in a recipe tree with an inferred non-zero duration.
    """

    if isinstance(recipe_tree, Step):
        duration = infer_step_duration(recipe_tree)
        if duration is not None and duration.minutes > 0:
            yield recipe_tree
        for child in recipe_tree.inputs:
            yield from iter_timed_steps(child)
    elif isinstance(recipe_tree, SubRecipe):
        yield from iter_timed_steps(recipe_tree.sub_tree)
