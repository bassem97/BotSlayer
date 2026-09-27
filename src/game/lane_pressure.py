"""How hard each lane is being pushed toward our towers."""


def lane_pressure(enemy_units, values, levels):
    """-> {"left": level, "right": level}; level is none/low/medium/high.

    pressure = sum(unit_value * distance_weight), distance_weight = unit y (0 at the enemy king, 1 at ours),
    so the same troop counts more the deeper it is into our half.
    """
    score = {"left": 0.0, "right": 0.0}
    for u in enemy_units:
        score[u["lane"]] += values.get(u["type"], 1.0) * min(max(u["y"], 0.0), 1.0)
    return {lane: _level(s, levels) for lane, s in score.items()}


def _level(score, levels):
    name = "none"
    for level, threshold in sorted(levels.items(), key=lambda kv: kv[1]):
        if score >= threshold:
            name = level
    return name
