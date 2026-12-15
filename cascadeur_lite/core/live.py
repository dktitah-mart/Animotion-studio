"""0.28: liveliness sliders. One number or a dict scales how much a generated clip moves
around its pose, so an agent (or the panel) can try variants in a batch:

    live=1.3                                   # everything 30 % livelier
    live={"all": 1.1, "arms": 1.5, "head": 0.5}

Parts (each multiplied by "all"; 1.0 = the tuned default, 0 = still, up to about 2):
  arms:   walk arm swing; stance hand drift with the breath; strike wind-up and follow-through
  trunk:  shoulders turning against the pelvis (walk); breath in the chest (stance);
          coil and uncoil of the trunk, its lean (strike)
  pelvis: pelvis turn, list, side sway and bob (walk); the legs' spring and weight shift (stance)
  head:   head nod and roll with the step; head drift in a stance
The values go into the doc as doc["live"]."""

PARTS = ("arms", "trunk", "pelvis", "head")
MAX = 2.5


def parse(live=None):
    """{"arms", "trunk", "pelvis", "head"} multipliers from a number, a dict or None."""
    if live is None:
        return {p: 1.0 for p in PARTS}
    if isinstance(live, (int, float)):
        k = min(max(float(live), 0.0), MAX)
        return {p: k for p in PARTS}
    if not isinstance(live, dict):
        raise ValueError("live: a number or a dict of " + ", ".join(("all",) + PARTS))
    bad = set(live) - set(PARTS) - {"all"}
    if bad:
        raise ValueError(f"live: unknown parts {sorted(bad)} (use all, {', '.join(PARTS)})")
    a = float(live.get("all", 1.0))
    return {p: min(max(a * float(live.get(p, 1.0)), 0.0), MAX) for p in PARTS}


def is_default(lv):
    return all(abs(v - 1.0) < 1e-9 for v in lv.values())


def stamp(doc, lv):
    """Write the multipliers into the doc (only when they differ from the default)."""
    if not is_default(lv):
        doc["live"] = {p: round(float(v), 3) for p, v in lv.items()}
    return doc
