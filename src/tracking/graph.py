"""The graph of an assembly and the tables that follow from it. No name of a piece or of a component is written in this package."""


class Assembly:
    """
    What the tracking and the verdict need to know of an assembly, read from its graph (a dict, from a JSON file).

    Needed in the graph: kit (piece: copies); components (name: parts, requires, requires_one_of if any); tracking.components
    (name: parent, seen_by, held_by if any). Only if they are needed: exclusive; tracking.read_as_one, seen_as_one, countable.
    Written and checked in industreal_state_tracking, 10.13 (tables) and 11.1 (rules).
    """

    def __init__(self, graph):
        components, tracking = graph["components"], graph["tracking"]
        known, parts_of = tracking["components"], {name: c["parts"] for name, c in components.items()}
        self.kit, self.components = graph["kit"], components
        self.exclusive = [tuple(pair) for pair in graph.get("exclusive", [])]
        self.read_as_one = [tuple(types) for types in tracking.get("read_as_one", [])]
        self.seen_with = {n: group for group, names in tracking.get("seen_as_one", {}).items() for n in names}

        piece = {n: known[n]["seen_by"][0] for n in components}
        alone = lambda part: sum(part in parts for parts in parts_of.values()) == 1       # the piece belongs to one component only
        second = {n for pair in self.exclusive for n in pair if not alone(piece[n])}
        looked = [n for n in components if n not in second]                               # of two alternatives, the one with its own piece
        parent = {n: next((p for p in known[n]["parent"] if p not in second), None) for n in looked}
        one = self.name_of

        self.names = list(dict.fromkeys(one(n) for n in components))                      # the names used in the states
        self.where = {one(n): (self.types_with(piece[n]), piece[parent[n]] if parent[n] else None) for n in looked}
        self.mounted_on = {one(n): one(parent[n]) if parent[n] else None for n in looked}
        self.root = next(c for c, on in self.mounted_on.items() if on is None)            # the component everything is mounted on
        self.evidence = {one(n): one(known[n].get("held_by", [n])[0]) for n in looked}    # the component that shows that it is there
        self.loose = {one(n): piece[n] for n in looked if parent[n] and alone(piece[n])}  # the piece that shows that it was removed
        counted = {one(n): {p: parts_of[n][p] for p in tracking.get("countable", []) if p in parts_of[n] and p != piece[n]} for n in looked}
        self.needed = {c: pieces for c, pieces in counted.items() if pieces}
        self.alternative = {a: b for pair in self.exclusive for a in pair for b in pair if a in self.where and b not in self.where}

        self.requires, self.one_of = {c: set() for c in self.names}, {c: set() for c in self.names}
        for n, c in components.items():
            self.requires[one(n)] |= {one(r) for r in c["requires"]}
            self.one_of[one(n)] |= {tuple(one(r) for r in names) for names in c.get("requires_one_of", [])}
        self.earlier = {c: self._all_before(c) for c in self.names}

    def name_of(self, component):
        """The name of a component in the states: its own, or that of the group it is seen with."""
        return self.seen_with.get(component, component)

    def types_with(self, part):
        """A piece type with those it is read together with."""
        return next((types for types in self.read_as_one if part in types), (part,))

    def _all_before(self, component):
        """All the components that come before one, also through the others, with those that show them."""
        found, to_visit = set(), [component]
        while to_visit:
            now = to_visit.pop()
            new = (self.requires[now] | {r for names in self.one_of[now] for r in names}) - found
            found |= new
            to_visit += new
        return found | {self.evidence.get(r, r) for r in found | {component}}

    def components_of(self, state):
        """The components of a state of the graph, written as a list of names or as a code of 0 and 1 in the order of index."""
        if isinstance(state, str):
            state = [n for n, c in self.components.items() if state[c["index"]] == "1"]
        return {self.name_of(n) for n in state}

    def on_root(self, component, placed):
        """True if a component and all those it is mounted on, down to the root, are in place (also through their alternatives)."""
        names = {component} | {n for pair in self.exclusive if component in pair for n in pair}
        on = next(self.mounted_on[n] for n in names if n in self.mounted_on)
        return bool(names & placed) and (on is None or self.on_root(on, placed))