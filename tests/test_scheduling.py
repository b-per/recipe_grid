from recipe_grid.recipe import Ingredient, Step
from recipe_grid.scaled_value_string import ScaledValueString as SVS
from recipe_grid.scheduling import compute_node_timings, format_duration, infer_step_duration


def test_infer_step_duration_minutes() -> None:
    step = Step(SVS("roast 25 min at 220C"), (Ingredient(SVS("veg")),))

    duration = infer_step_duration(step)

    assert duration is not None
    assert duration.minutes == 25


def test_infer_step_duration_range_per_side() -> None:
    step = Step(SVS("pan-fry 3-5 min per side"), (Ingredient(SVS("chicken")),))

    duration = infer_step_duration(step)

    assert duration is not None
    assert duration.minutes == 10
    assert duration.inferred_from_range is True
    assert duration.multiplied_for_per_side is True


def test_compute_node_timings_identifies_branch_slack() -> None:
    vegetables = Step(SVS("roast 25 min"), (Ingredient(SVS("veg")),))
    chicken = Step(SVS("pan-fry 3-5 min per side"), (Ingredient(SVS("chicken")),))
    serve = Step(SVS("serve"), (vegetables, chicken))

    timings = compute_node_timings(serve)

    assert timings[vegetables].earliest_start == 0
    assert timings[vegetables].earliest_finish == 25
    assert timings[vegetables].slack == 0
    assert timings[vegetables].is_critical is True

    assert timings[chicken].earliest_start == 0
    assert timings[chicken].earliest_finish == 10
    assert timings[chicken].slack == 15
    assert timings[chicken].is_critical is False


def test_format_duration_hours_and_minutes() -> None:
    assert format_duration(90) == "1 hr 30 min"
