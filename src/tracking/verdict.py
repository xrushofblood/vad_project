"""The verdict at every snapshot, OK or anomaly with its reasons, from the remembered state and the graph (industreal_state_tracking, 11.1)."""
from .memory import IN_PLACE, PROGRESS


def verdicts(states, missing, initial_state, final_state, assembly):
    """
    For every snapshot, the list of the anomalies (empty: OK). states, missing: from memory.remember; the last ones are the end of the task.
    initial_state, final_state: the components of the task (assembly.components_of).
    """
    left_behind, before, result = {}, None, []                                # left_behind: incomplete component -> another one was put in place since
    for k, (state, lacking) in enumerate(zip(states, missing)):
        last = k == len(states) - 1
        placed = {c for c, s in state.items() if s in IN_PLACE}
        there = placed | {c for c, s in state.items() if last and s == PROGRESS}
        # Put in place now. A component that only takes the name of its alternative is not a new one.
        new = set() if before is None else {c for c in placed - before if not any(c in pair and before & set(pair) for pair in assembly.exclusive)}
        left_behind = {c: last or left_behind.get(c, False) or (c in left_behind and bool(new - assembly.earlier[c] - {c}))
                       for c in placed if lacking.get(c)}
        reasons = [f"{c} incomplete: {' and '.join(lacking[c])} not seen" for c, anomaly in left_behind.items() if anomaly]
        for c in placed:
            if assembly.on_root(c, placed):
                reasons += [f"{c} on the assembly, {r} not seen" for r in assembly.requires[c] - there]
                reasons += [f"{c} on the assembly, {' or '.join(names)} not seen" for names in assembly.one_of[c] if not there & set(names)]
        reasons += [f"{a} together with {b}" for a, b in assembly.exclusive if {a, b} <= placed]
        reasons += [f"{c} not expected in this task" for c in placed - final_state if last or c not in initial_state]
        reasons += [f"{c} not seen in place at the end" for c in final_state - there if last]
        result.append(sorted(reasons))
        before = placed
    return result