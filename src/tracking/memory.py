"""From the readings of the snapshots to a state that is remembered (industreal_state_tracking, 10.14)."""

ABSENT, PROGRESS = "absent", "in progress"
INCOMPLETE, ASSEMBLED, ON_ROOT = "in place, incomplete", "in place, not on the assembly", "in place, on the assembly"
IN_PLACE = (INCOMPLETE, ASSEMBLED, ON_ROOT)


def remember(readings, start, assembly):
    """
    State of every component, and its pieces not seen yet, at every snapshot. start: the components of the initial state.
    A component seen in two snapshots in a row is in place and stays; it is removed when its piece is loose in two in a row.
    """
    evidence, mounted_on, needed = assembly.evidence, assembly.mounted_on, assembly.needed
    first_of = {b: a for a, b in assembly.alternative.items()}
    in_place = {first_of.get(c, c) for c in start}
    is_second = {first_of[c] for c in start if c in first_of}                 # components in place as their alternative
    had = {c: {p: c in in_place for p in pieces} for c, pieces in needed.items()}

    def remove(c):
        """A component goes, with everything mounted on it."""
        in_place.discard(c)
        is_second.discard(c)
        if c in had:
            had[c] = {p: False for p in had[c]}
        for other in [o for o, on in mounted_on.items() if on == c]:
            remove(other)

    before, last, states, missing = {}, None, [], []                          # before: seen or not, at the last snapshot with the root in view
    for now in readings:
        removed = set()
        for c in assembly.loose:
            mounted_now = now["seen"][evidence[c]] or (last is not None and last["seen"][evidence[c]])
            if c in in_place and c not in is_second and last is not None and now["loose"][c] and last["loose"][c] and not mounted_now:
                there = set(in_place)
                remove(c)
                removed |= there - in_place
        for c in mounted_on:
            if c != assembly.root and now["seen"][evidence[c]] and before.get(evidence[c]):
                in_place.add(c)
        for c in assembly.alternative:
            if c in in_place and last is not None and now["all_loose"][c] and last["all_loose"][c]:
                is_second.add(c)
        for c, pieces in needed.items():
            for p, n in pieces.items():
                if last is not None and c not in removed and min(now["count"][c][p], last["count"][c][p]) >= n:
                    had[c][p] = True
        before = {c: s if now["in_view"] or s else before.get(c) for c, s in now["seen"].items()}
        last = now

        state = {c: ABSENT for c in assembly.names}
        for c in mounted_on:
            name = assembly.alternative[c] if c in is_second else c
            if c not in in_place:
                state[name] = PROGRESS if now["seen"][evidence[c]] else ABSENT
            elif c in had and not all(had[c].values()):
                state[name] = INCOMPLETE
            else:
                state[name] = ON_ROOT if assembly.on_root(c, in_place) else ASSEMBLED
        states.append(state)
        missing.append({c: [p for p, ok in had[c].items() if not ok] if c in in_place else None for c in had})
    return states, missing