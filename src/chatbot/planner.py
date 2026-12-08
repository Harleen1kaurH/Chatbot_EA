"""The route planner: turn a validated relationship intent into an ordered list of joins.

What: plan_route() takes a RelationshipIntent and returns a Plan: which canonical
path was used, whether it is walked backwards, and one Hop per relationship, in
order from the question's source to its target, each with its direction.

How: it only looks up routes written in canonical_paths.json; it never searches
the graph or invents a route.
  1. Pick the route: the default route for (source, target); if that pair has none,
     the default for (target, source), walked backwards. Other (non-default) routes in
     canonical_paths.json are not used for now.
  2. If the route is walked backwards, reverse the order of its steps.
  3. Walk the steps from the source. At each step the current stereotype is either
     the relationship's stored Start (walk forward) or its stored End (walk backward).
  4. Place every include that is not on the route: after the target (the default
     route target -> include touches the route only at the target) or before the
     source (likewise from the source). The includes at each end must form one line,
     and the whole line (before + route + after) must itself be an approved route.
     These extension hops are LEFT-joined by the SQL builder.
     Filters and includes never change which route is chosen: only source and target do.
  5. Check every filter's stereotype is on the line exactly once. Every filtered
     stereotype is shown (intent.py adds it to the includes, so step 4 placed it), and
     every filter drops the rows that don't match.
  With no target there is no route: the source alone, and every include is placed on
  one side of it (before it if the approved route is written towards the source,
  after it otherwise), all LEFT-joined.

Why: the joins decide whether an analysis is right, so they come from approved
metadata, never from the LLM. The planner knows nothing about views, columns,
t_connector or SQL text; sql_builder.py turns the Plan into SQL. The direction of
each hop is all the SQL builder needs to pick the Start/End columns.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import RouteError
from .intent import Include, RelationshipIntent
from .metadata_loader import CanonicalPath, Metadata, Relationship, Stereotype

FORWARD = "forward"  # walking from the connector's stored Start to its End
BACKWARD = "backward"  # walking from the stored End to the Start


@dataclass(frozen=True)
class Hop:
    """One relationship walked in one direction, e.g. SREQ_DATA from DATA to SREQ (backward)."""
    relationship: Relationship
    from_stereotype: Stereotype
    to_stereotype: Stereotype
    direction: str  # FORWARD or BACKWARD


@dataclass(frozen=True)
class Plan:
    """The planner's output: the route chosen and the hops to join, from the question's source to its target.

    reversed is True when the route is written in canonical_paths.json in the other
    direction (e.g. UC_DATA used for a DATA -> UC question); it is kept for logs.
    """
    path: CanonicalPath | None  # None when the question has no target
    reversed: bool
    hops: tuple[Hop, ...]  # the route, source -> target: INNER joins
    before: tuple[Hop, ...] = ()  # walked outward from the source, for includes before it: LEFT joins
    after: tuple[Hop, ...] = ()  # walked outward from the target, for includes after it: LEFT joins
    start: Stereotype | None = None  # the source; the whole route when there is no target (no hops)

    @property
    def stereotypes(self) -> tuple[Stereotype, ...]:
        """Every stereotype along the route, in walking order, e.g. (DATA, SREQ, USTP, UC).

        With no target the route is the source alone.
        """
        if not self.hops:
            return (self.start,)
        return (self.hops[0].from_stereotype,) + tuple(h.to_stereotype for h in self.hops)

    @property
    def line(self) -> tuple[Stereotype, ...]:
        """The route with its extensions, outer end to outer end, e.g. (UC, USTP, SREQ, DATA).

        This is the order of the result columns. The before-part is walked outward from
        the source, so it is reversed here.
        """
        before = tuple(h.to_stereotype for h in reversed(self.before))
        return before + self.stereotypes + tuple(h.to_stereotype for h in self.after)


def plan_route(intent: RelationshipIntent, metadata: Metadata) -> Plan:
    """Choose the route for a relationship intent and work out the direction of every hop.

    Raises RouteError when no approved route fits, when an include (or a filtered
    stereotype, which intent.py turned into one) can't be placed on one approved line
    with the route, or when a filter's stereotype is on the line twice, so it's unclear
    which one is meant.
    """
    source = intent.source.code
    if intent.target is None:
        path, is_reversed, hops = None, False, ()
    else:
        path, is_reversed = _choose_path(source, intent.target.code, metadata)
        steps = tuple(reversed(path.steps)) if is_reversed else path.steps
        hops = _hops(source, steps, metadata)
    plan = Plan(path=path, reversed=is_reversed, hops=hops, start=intent.source)
    before, after = _extensions(intent, plan, metadata)
    plan = Plan(path=path, reversed=is_reversed, hops=hops, before=before, after=after, start=intent.source)
    _check_filters(intent, plan)
    _check_line(intent, plan, metadata)
    return plan


def _check_filters(intent: RelationshipIntent, plan: Plan) -> None:
    """Every filter's stereotype must be on the line exactly once, so its alias is unambiguous.

    It is always on the line: the source and the target are on it, and intent.py adds
    every other filtered stereotype to the includes, which _extensions placed (or
    rejected). What can still go wrong is a route that visits the stereotype twice.
    Every filter drops the rows that don't match, wherever it is.
    """
    line_codes = [s.code for s in plan.line]
    for i, rf in enumerate(intent.filters):
        code = rf.stereotype.code
        count = line_codes.count(code)
        if count > 1:
            raise RouteError(
                f"filters[{i}] is on {code}, but the route ({' -> '.join(line_codes)}) passes through "
                f"{code} {count} times, so it's unclear which one the filter means."
            )


# ---------------------------------------------------------------- includes off the route


def _extensions(intent: RelationshipIntent, plan: Plan, metadata: Metadata) -> tuple[tuple[Hop, ...], tuple[Hop, ...]]:
    """Place the includes that are not on the route; return the (before, after) hops.

    For each such include, the default route from the target to it is tried first: if
    it touches the route only at the target, the include goes after the target.
    Otherwise the same from the source. The includes at one end must lie on one line
    from that end (the longest extension contains every shorter one).
    """
    route = [s.code for s in plan.stereotypes]
    source, target = route[0], route[-1]
    after: list[tuple[list[str], tuple[str, ...]]] = []  # (codes from the target outward, steps)
    before: list[tuple[list[str], tuple[str, ...]]] = []
    for i, inc in enumerate(intent.include):
        code = inc.stereotype.code
        if code in route:
            continue  # on the route: only adds columns
        if intent.target is None:
            # The source is both ends. Put the include on the side the approved route is
            # written from, so the line reads in business order (PROC ... UC ... SREQ).
            walk = _walk_default(source, code, metadata)
            if walk is None:
                raise RouteError(f"{_named(i, inc)}, but there is no approved route between {source} and {code}.")
            (before if (source, code) not in metadata.default_path else after).append(walk)
            continue
        placed = False
        for end, bucket in ((target, after), (source, before)):
            walk = _walk_default(end, code, metadata)
            if walk is not None and not set(walk[0][1:]) & set(route):
                bucket.append(walk)
                placed = True
                break
        if not placed:
            reachable = _walk_default(target, code, metadata) or _walk_default(source, code, metadata)
            why = ("it would branch off the middle of the route" if reachable
                   else f"there is no approved route to {code}")
            raise RouteError(f"{_named(i, inc)}, but it can't be shown with the route {' -> '.join(route)}: {why}.")
    return (_one_line(before, source, metadata, "before the source"),
            _one_line(after, target, metadata, "after the target" if intent.target else "after the source"))


def _named(i: int, inc: Include) -> str:
    """How an error names an include: as the question wrote it, or as the filter that added it."""
    if inc.from_filter is not None:
        return f"filters[{inc.from_filter}] is on {inc.stereotype.code}"
    return f"include[{i}] is {inc.stereotype.code}"


def _walk_default(start: str, end: str, metadata: Metadata) -> tuple[list[str], tuple[str, ...]] | None:
    """The default route between two stereotypes, oriented from start: (codes, steps). None if there is none."""
    if (start, end) in metadata.default_path:
        steps = metadata.default_path[(start, end)].steps
    elif (end, start) in metadata.default_path:
        steps = tuple(reversed(metadata.default_path[(end, start)].steps))
    else:
        return None
    return [start] + [h.to_stereotype.code for h in _hops(start, steps, metadata)], steps


def _one_line(walks: list[tuple[list[str], tuple[str, ...]]], end: str, metadata: Metadata, where: str) -> tuple[Hop, ...]:
    """Merge the extensions at one end; reject them if they split into different directions."""
    if not walks:
        return ()
    codes, steps = max(walks, key=lambda w: len(w[0]))
    for other, _ in walks:
        if codes[:len(other)] != other:
            raise RouteError(
                f"The stereotypes shown {where} go different ways ({' -> '.join(codes)} and "
                f"{' -> '.join(other)}); they must lie on one approved route."
            )
    return _hops(end, steps, metadata)


def _check_line(intent: RelationshipIntent, plan: Plan, metadata: Metadata) -> None:
    """The whole line must be one approved route, and every include must be on it exactly once."""
    codes = [s.code for s in plan.line]
    shown = " -> ".join(codes)
    for i, inc in enumerate(intent.include):
        count = codes.count(inc.stereotype.code)
        if count > 1:
            raise RouteError(
                f"{_named(i, inc)}, but the route ({shown}) passes through "
                f"{inc.stereotype.code} {count} times, so it's unclear which one is meant."
            )
    if not (plan.before or plan.after):
        return
    walk = _walk_default(codes[0], codes[-1], metadata)
    if walk is None or walk[0] != codes:
        raise RouteError(f"{shown} is not one approved route, so these stereotypes can't be shown together.")


# ---------------------------------------------------------------- choosing the route


def _choose_path(source: str, target: str, metadata: Metadata) -> tuple[CanonicalPath, bool]:
    """Return (path, reversed): the default route for (source, target), or for (target, source) walked backwards."""
    if (source, target) in metadata.default_path:
        return metadata.default_path[(source, target)], False
    if (target, source) in metadata.default_path:
        return metadata.default_path[(target, source)], True
    raise RouteError(f"There is no supported route between {source} and {target}.")


# ---------------------------------------------------------------- directions


def _hops(source: str, steps: tuple[str, ...], metadata: Metadata) -> tuple[Hop, ...]:
    """Walk the steps from the question's source and give each one its direction.

    At each step the current stereotype must be the relationship's stored Start
    (forward) or End (backward). metadata_checks guarantees the steps connect and
    that no relationship is a self-loop, so exactly one of the two is true.
    """
    hops = []
    current = source
    for step in steps:
        rel = metadata.relationships[step]
        if current == rel.source:
            direction, nxt = FORWARD, rel.target
        elif current == rel.target:
            direction, nxt = BACKWARD, rel.source
        else:  # unreachable with checked metadata; fail loudly rather than build wrong joins
            raise RouteError(f"Route step {step} ({rel.source} -> {rel.target}) does not connect to {current}.")
        hops.append(Hop(
            relationship=rel,
            from_stereotype=metadata.stereotypes[current],
            to_stereotype=metadata.stereotypes[nxt],
            direction=direction,
        ))
        current = nxt
    return tuple(hops)
