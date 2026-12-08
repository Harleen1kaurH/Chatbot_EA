"""The intent contract: check a raw intent (a dict) and turn it into typed objects.

Three query types:
  stereotypeSearch    lookup (has anchor) or search (has filters), never both
  describeStereotype  list a stereotype's business attribute names
  relationship        follow links from a source stereotype to a target stereotype (or,
                      with no target, show the source and the included stereotypes linked to it);
                      anchor (on the source or the target), filters (each on a stereotype of
                      the route or linked beyond it), or both; include adds stereotypes or
                      fields to show, and every filtered stereotype is shown

What: parse_intent() takes the dict the LLM produced and returns a frozen
StereotypeSearchIntent, DescribeStereotypeIntent or RelationshipIntent.

How: every field is checked against the metadata: allowed and required fields
come from intents.json, names from stereotypes.json and operators.json. Names
are case-insensitive, defaults are filled in (TAG + DESCRIPTION columns, the
description as the default search attribute), and values are cleaned.

Why: the LLM's output is never trusted. An intent that breaks a rule is rejected
with an IntentError before any SQL is built, and the result objects are frozen
(fields are tuples), so nothing later in the pipeline can undo these checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import IdentifierError, IntentError
from .identifier_resolver import resolve_identifier
from .metadata_checks import UNSUPPORTED_NAME
from .metadata_loader import Attribute, Metadata, Operator, Stereotype

MAX_VALUE_LENGTH = 500  # longest filter value accepted; stops runaway LLM output


@dataclass(frozen=True)
class Filter:
    """One validated filter: which attribute, which operator, and the cleaned values.

    values is always a tuple of strings: one value for ONE operators (EQUALS), one
    or more for MANY operators (CONTAINS_ANY, CONTAINS_ALL). The SQL builder relies
    on this single shape.
    """
    attribute: Attribute  # resolved: the description attribute when none was named
    operator: Operator
    values: tuple[str, ...]  # one value for ONE operators, one or more for MANY


@dataclass(frozen=True)
class StereotypeSearchIntent:
    """A validated lookup or search on one stereotype; the input to sql_builder.build_sql.

    Exactly one of identifier (lookup) or filters (search) is set. columns always
    starts with the identifier and description attributes.
    """
    stereotype: Stereotype
    columns: tuple[Attribute, ...]  # always identifier + description first, then any requested attributes
    identifier: str | None  # resolved, e.g. "SREQ123"; set for a lookup
    filters: tuple[Filter, ...]  # set for a search

    @property
    def is_lookup(self) -> bool:
        """True for a lookup by identifier ("What is SREQ 123?"), False for a filter search."""
        return self.identifier is not None


@dataclass(frozen=True)
class DescribeStereotypeIntent:
    """A validated request to list a stereotype's attributes; answered by describe.py."""
    stereotype: Stereotype


@dataclass(frozen=True)
class RelationshipFilter:
    """A filter in a relationship intent: which stereotype it applies to, and the filter itself.

    stereotype is the "on" field: any known stereotype. If it isn't the source or the
    target, it is added to the includes, so it is shown and the planner places it on
    the route or beyond it. filter is the same Filter a stereotypeSearch uses, already
    checked against that stereotype.
    """
    stereotype: Stereotype
    filter: Filter


@dataclass(frozen=True)
class Include:
    """One entry of a relationship's "include": a stereotype to show, and the extra fields to show for it.

    columns are the requested attributes, in the order given, with no duplicates; an
    include that names no columns gets the stereotype's description. The defaults (TAG
    for every stereotype, plus DESCRIPTION for the target) are added by the SQL
    builder, so an include only ever adds fields. The stereotype can be on the route
    or linked beyond it; the planner places it.

    from_filter is set when the entry was not in the question's "include" but added
    because a filter is on that stereotype: the index of its first filter, so error
    messages can point at what the question actually said.
    """
    stereotype: Stereotype
    columns: tuple[Attribute, ...]
    from_filter: int | None = None


@dataclass(frozen=True)
class RelationshipIntent:
    """A validated relationship question; the input to the planner and the relationship SQL builder.

    At least one of identifier or filters is set, and both may be. identifier belongs
    to anchor_stereotype: the source by default, or the target when the anchor says
    "on": <target>. include lists the stereotypes to show besides the source and the
    target, with their extra fields: the ones the question asked for, then every
    other filtered stereotype (see _filtered_includes). There is no "columns" in a
    relationship. The route is always the default one for (source, target).
    """
    source: Stereotype
    target: Stereotype | None  # None: no stereotype rows must reach; the source plus its includes, all LEFT-joined
    identifier: str | None  # resolved against anchor_stereotype, e.g. "UC45"
    anchor_stereotype: Stereotype | None  # the source or the target; None when there is no anchor
    filters: tuple[RelationshipFilter, ...]
    include: tuple[Include, ...]  # stereotypes to show besides source and target, with their extra fields


Intent = StereotypeSearchIntent | DescribeStereotypeIntent | RelationshipIntent  # what parse_intent returns


def parse_intent(raw: Any, metadata: Metadata) -> Intent:
    """Check a raw intent dict and return the matching typed intent, or raise IntentError.

    Order of checks:
      1. it is a dict with a known queryType;
      2. required fields are present and no unknown fields are present (both from intents.json);
      3. source is a known stereotype;
      4. for stereotypeSearch: exactly one of anchor / filters, then the columns,
         the identifier or each filter;
         for relationship: see _relationship.
    """
    if not isinstance(raw, dict):
        raise IntentError("The intent must be a JSON object.")

    if "queryType" not in raw:
        raise IntentError("Missing required field(s): ['queryType'].")
    query_type = raw["queryType"]
    spec = metadata.query_types.get(query_type) if isinstance(query_type, str) else None
    if spec is None:
        raise IntentError(f"Unknown queryType {query_type!r}. Allowed: {sorted(metadata.query_types)}.")

    # Allowed and required fields come from intents.json, not from this file.
    missing = spec.required_fields - set(raw)
    if missing:
        raise IntentError(f"Missing required field(s) for {query_type}: {sorted(missing)}.")

    if query_type == "relationship" and "columns" in raw:
        # Relationships name every field under the stereotype it belongs to, in "include".
        # One way to ask, so the LLM can't mix the two.
        raise IntentError(
            "'columns' isn't used in a relationship. Put the fields under 'include', with the "
            'stereotype they belong to, e.g. "include": [{"stereotype": "DATA", "columns": ["STATUS"]}].'
        )

    extra = set(raw) - spec.allowed_fields
    if extra:
        raise IntentError(
            f"Unexpected field(s) for {query_type}: {sorted(extra)}. Allowed: {sorted(spec.allowed_fields)}."
        )

    stereotype = _stereotype(raw.get("source"), metadata)

    if query_type == "describeStereotype":
        return DescribeStereotypeIntent(stereotype=stereotype)
    if query_type == "relationship":
        return _relationship(raw, stereotype, metadata)

    has_anchor = "anchor" in raw
    has_filters = "filters" in raw
    if has_anchor == has_filters:
        raise IntentError(
            "A stereotypeSearch needs exactly one of 'anchor' (to look up one object) "
            "or 'filters' (to search)."
        )

    columns = _columns(raw.get("columns"), stereotype)
    if has_anchor:
        return StereotypeSearchIntent(
            stereotype=stereotype,
            columns=columns,
            identifier=_anchor(raw["anchor"], stereotype, metadata),
            filters=(),
        )
    return StereotypeSearchIntent(
        stereotype=stereotype,
        columns=columns,
        identifier=None,
        filters=_filters(raw["filters"], stereotype, metadata),
    )


# ---------------------------------------------------------------- relationship


def _relationship(raw: dict[str, Any], source: Stereotype, metadata: Metadata) -> RelationshipIntent:
    """Check the relationship-specific fields and return a RelationshipIntent.

    Order: target (optional) is a known stereotype different from the source; at least
    one of anchor / filters; the anchor resolves against its "on" stereotype (the
    source by default, or the target); each filter's "on" is a known stereotype; each
    include's columns belong to its stereotype; every filtered stereotype is added to
    the includes; with no target there must be something to show besides the source.
    Whether a route actually exists, and whether every include can be placed on it,
    is the planner's job.
    """
    target = _stereotype(raw["target"], metadata) if "target" in raw else None
    if target is not None and target.code == source.code:
        raise IntentError(f"A relationship needs two different stereotypes, but source and target are both {source.code}.")

    if "anchor" not in raw and "filters" not in raw:
        raise IntentError(
            "A relationship question needs an 'anchor' (an identifier to start from), 'filters', or both."
        )

    anchor_stereotype, identifier = (
        _relationship_anchor(raw["anchor"], source, target, metadata) if "anchor" in raw else (None, None)
    )
    filters = ()
    if "filters" in raw:
        if not isinstance(raw["filters"], list) or not raw["filters"]:
            raise IntentError("'filters' must be a non-empty list.")
        filters = tuple(_relationship_filter(f, i, metadata) for i, f in enumerate(raw["filters"]))

    include = _include(raw["include"], metadata) if "include" in raw else ()
    include += _filtered_includes(filters, include, source, target)
    if target is None and not include:
        raise IntentError(
            "A relationship needs a 'target' (the stereotype whose objects must be linked) or an 'include' "
            "(stereotypes to show alongside the source), or both."
        )

    return RelationshipIntent(
        source=source,
        target=target,
        identifier=identifier,
        anchor_stereotype=anchor_stereotype,
        filters=filters,
        include=include,
    )


def _filtered_includes(
    filters: tuple[RelationshipFilter, ...], include: tuple[Include, ...], source: Stereotype, target: Stereotype | None
) -> tuple[Include, ...]:
    """Show every filtered stereotype: one include per stereotype a filter is on, if not already shown.

    The source and the target are always shown, and an include the question wrote is
    kept as written. Any other filtered stereotype (between them on the route, or
    beyond them) gets an include with the fields its filters test, in order: the
    filtered field, or the description for a text search that names no field. So
    "the data of SREQ-85 and its use cases whose status is Complete" shows UC_TAG and UC_STATUS.
    """
    shown = {source.code, *([target.code] if target else []), *(inc.stereotype.code for inc in include)}
    added: dict[str, Include] = {}
    for i, rf in enumerate(filters):
        code = rf.stereotype.code
        if code in shown:
            continue
        prev = added.get(code)
        if prev is None:
            added[code] = Include(stereotype=rf.stereotype, columns=(rf.filter.attribute,), from_filter=i)
        elif rf.filter.attribute not in prev.columns:
            added[code] = Include(rf.stereotype, prev.columns + (rf.filter.attribute,), prev.from_filter)
    return tuple(added.values())


def _relationship_anchor(
    raw: Any, source: Stereotype, target: Stereotype | None, metadata: Metadata
) -> tuple[Stereotype, str]:
    """Check a relationship anchor {"identifier": ..., "on": ...} and resolve it.

    "on" is optional and says which end the identifier belongs to: the source
    (default) or the target, e.g. "Which USTPs call UC45?" anchors on the target UC.
    An anchor is never on an included stereotype: by design, a question starts from
    one object of the source or the target.
    Returns (that stereotype, the identifier in its stored form).

    If the identifier doesn't fit the chosen end but does fit the other one (e.g.
    "DATA9" with no "on" in a UC -> DATA question), say so and point to "on": the LLM
    most likely forgot to set it. Otherwise the resolver's own message is kept.
    """
    if not isinstance(raw, dict) or "identifier" not in raw or set(raw) - {"identifier", "on"}:
        raise IntentError(
            "'anchor' must be an object with \"identifier\" and, optionally, \"on\" "
            "(the stereotype the identifier belongs to)."
        )
    if "on" in raw:
        on = raw["on"]
        code = on.strip().upper() if isinstance(on, str) else None
        if code == source.code:
            stereotype, other = source, target
        elif target is not None and code == target.code:
            stereotype, other = target, source
        elif target is None:
            raise IntentError(
                f"The anchor's 'on' is {on!r}, but with no target the anchor can only be on the source ({source.code})."
            )
        else:
            raise IntentError(
                f"The anchor's 'on' is {on!r}, but the anchor can only be on the source ({source.code}) "
                f"or the target ({target.code})."
            )
    else:
        stereotype, other = source, target

    plain = {"identifier": raw["identifier"]}
    try:
        return stereotype, _anchor(plain, stereotype, metadata)
    except IdentifierError as original:
        if other is None:
            raise
        try:
            _anchor(plain, other, metadata)
        except IntentError:
            raise original from None  # not the other end's either: the original error says what is wrong
        where = "on the source" if stereotype is source else "on the target"
        raise IdentifierError(
            f"The anchor {raw['identifier']!r} is a {other.code} identifier, but the anchor is {where}, "
            f"{stereotype.code} ({stereotype.display_name}). Set the anchor's 'on' to {other.code}."
        ) from None


def _relationship_filter(raw: Any, index: int, metadata: Metadata) -> RelationshipFilter:
    """Check a filter's "on" (a known stereotype code), then check the rest exactly like a search filter.

    "on" may be the source, the target, a stereotype between them, or one linked
    beyond them; the route isn't known yet, so the planner checks where it is. The
    filter is validated against the stereotype in "on", so a filter with no attribute
    searches that stereotype's description.
    """
    where = f"filters[{index}]"
    if not isinstance(raw, dict):
        raise IntentError(f"{where} must be an object.")
    if "on" not in raw:
        raise IntentError(
            f"{where} needs 'on': the stereotype it applies to (the source, the target, "
            "one on the route between them, or an included stereotype beyond them)."
        )
    try:
        stereotype = _stereotype(raw["on"], metadata)
    except IntentError as err:
        raise IntentError(f"{where}: 'on' is {raw['on']!r}. {err}") from None
    rest = {k: v for k, v in raw.items() if k != "on"}
    return RelationshipFilter(stereotype=stereotype, filter=_filter(rest, index, stereotype, metadata))


def _include(raw: Any, metadata: Metadata) -> tuple[Include, ...]:
    """Check "include": a non-empty list of {"stereotype": <code>, "columns": [<attribute names>]}.

    Each stereotype may appear once. "columns" is optional (left out: the description)
    and, when given, a non-empty list of that stereotype's attributes with no repeats.

    An include can be on the route (adds columns) or beyond the source or the target
    (LEFT-joined); the planner places it.

    A filtered stereotype is shown even when it isn't listed here: _filtered_includes
    adds it. Like every filter, a filter on an include drops the rows that don't match.
    """
    if not isinstance(raw, list) or not raw:
        raise IntentError("'include' must be a non-empty list, or left out.")
    result = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        where = f"include[{i}]"
        if not isinstance(entry, dict) or "stereotype" not in entry or set(entry) - {"stereotype", "columns"}:
            raise IntentError(f'{where} must be an object with "stereotype" and, optionally, "columns".')
        try:
            stereotype = _stereotype(entry["stereotype"], metadata)
        except IntentError as err:
            raise IntentError(f"{where}: 'stereotype' is {entry['stereotype']!r}. {err}") from None
        if stereotype.code in seen:
            raise IntentError(f"'include' lists {stereotype.code} twice. Put all its fields in one entry.")
        seen.add(stereotype.code)

        if "columns" not in entry:
            columns: tuple[Attribute, ...] = (stereotype.description_attribute,)
        else:
            names = entry["columns"]
            if not isinstance(names, list) or not names:
                raise IntentError(f"{where}: 'columns' must be a non-empty list of attribute names, or left out.")
            columns = tuple(_attribute(name, stereotype) for name in names)
            if len(set(columns)) != len(columns):
                raise IntentError(f"{where}: 'columns' lists the same attribute twice: {[a.name for a in columns]}.")
        result.append(Include(stereotype=stereotype, columns=columns))
    return tuple(result)


# ---------------------------------------------------------------- pieces


def _stereotype(source: Any, metadata: Metadata) -> Stereotype:
    """Return the Stereotype named by `source` (case-insensitive), or raise IntentError listing the allowed codes.

    "UNSUPPORTED" is what the LLM writes when the user asked about an object type that
    isn't in stereotypes.json (e.g. Solutions); it is always an error.
    """
    if isinstance(source, str) and source.strip().upper() == UNSUPPORTED_NAME:
        supported = ", ".join(f"{st.display_name} ({st.code})" for st in metadata.stereotypes.values())
        raise IntentError(f"The question asks about an object type that isn't supported. Supported: {supported}.")
    stereotype = metadata.stereotypes.get(source.strip().upper()) if isinstance(source, str) else None
    if stereotype is None:
        raise IntentError(f"Unknown stereotype {source!r}. Allowed: {sorted(metadata.stereotypes)}.")
    return stereotype


def _attribute(name: Any, stereotype: Stereotype) -> Attribute:
    """Return the attribute `name` of `stereotype` (case-insensitive), or raise IntentError.

    The error lists the stereotype's real attribute names, which helps if the
    message is sent back to the LLM to retry. "UNSUPPORTED" is what the LLM writes
    when the user asked for a field this stereotype doesn't have; it is always an error.
    """
    if isinstance(name, str) and name.strip().upper() == UNSUPPORTED_NAME:
        raise IntentError(
            f"The question asks for a field that {stereotype.code} ({stereotype.display_name}) doesn't have. "
            f"Available attributes: {', '.join(stereotype.attribute_names)}."
        )
    attr = stereotype.attribute(name.strip().upper()) if isinstance(name, str) else None
    if attr is None:
        raise IntentError(
            f"Unknown attribute {name!r} for {stereotype.code}. "
            f"Available attributes: {', '.join(stereotype.attribute_names)}."
        )
    return attr


def _columns(raw: Any, stereotype: Stereotype) -> tuple[Attribute, ...]:
    """Work out the result columns: identifier and description always first, then any requested ones.

    `raw` is the intent's "columns" field: None (left out) or a non-empty list of
    attribute names. Each name is validated, duplicates are rejected, and requesting
    TAG or DESCRIPTION again doesn't repeat them. Returns a tuple, to fit the frozen intent.
    """
    mandatory = (stereotype.identifier_attribute, stereotype.description_attribute)
    if raw is None:
        return mandatory
    if not isinstance(raw, list) or not raw:
        raise IntentError("'columns' must be a non-empty list of attribute names, or left out.")
    requested = [_attribute(name, stereotype) for name in raw]
    names = [a.name for a in requested]
    if len(names) != len(set(names)):
        raise IntentError(f"'columns' lists the same attribute twice: {names}.")
    return mandatory + tuple(a for a in requested if a not in mandatory)


def _anchor(raw: Any, stereotype: Stereotype, metadata: Metadata) -> str:
    """Validate {"identifier": ...} and return the identifier in its stored form, e.g. "SREQ123".

    A bare number from the LLM (3) is accepted as "3". resolve_identifier does the
    actual work and rejects anything that isn't an identifier.
    """
    if not isinstance(raw, dict) or set(raw) != {"identifier"}:
        raise IntentError("'anchor' must be an object with exactly one field: {\"identifier\": \"...\"}.")
    identifier = raw["identifier"]
    if isinstance(identifier, int):
        identifier = str(identifier)
    return resolve_identifier(identifier, stereotype, metadata)


def _filters(raw: Any, stereotype: Stereotype, metadata: Metadata) -> tuple[Filter, ...]:
    """Validate the non-empty "filters" list; each filter's position is passed on for error messages."""
    if not isinstance(raw, list) or not raw:
        raise IntentError("'filters' must be a non-empty list.")
    return tuple(_filter(f, i, stereotype, metadata) for i, f in enumerate(raw))


def _filter(raw: Any, index: int, stereotype: Stereotype, metadata: Metadata) -> Filter:
    """Validate one filter dict and return a Filter.

    Steps: only attribute / operator / value keys; known operator; resolve the
    attribute (a named one, or the description by default when the operator's
    columnNameRequired is false); the operator must work on the attribute's data
    type; the value must have the right shape; number attributes must be digits only.
    """
    where = f"filters[{index}]"
    if not isinstance(raw, dict):
        raise IntentError(f"{where} must be an object.")
    extra = set(raw) - {"attribute", "operator", "value"}
    if extra:
        raise IntentError(f"{where} has unexpected field(s): {sorted(extra)}.")

    op_name = raw.get("operator")
    operator = metadata.operators.get(op_name.strip().upper()) if isinstance(op_name, str) else None
    if operator is None:
        raise IntentError(f"{where}: unsupported operator {op_name!r}. Allowed: {sorted(metadata.operators)}.")

    if "attribute" in raw:
        attribute = _attribute(raw["attribute"], stereotype)
    elif operator.column_name_required:
        raise IntentError(f"{where}: {operator.name} needs an 'attribute'.")
    else:
        attribute = stereotype.description_attribute

    if attribute.data_type not in operator.applies_to:
        raise IntentError(
            f"{where}: {operator.name} can't be used on {attribute.name} ({attribute.data_type}). "
            f"It works on: {', '.join(operator.applies_to)}."
        )

    values = _values(raw.get("value"), operator, where)
    if attribute.data_type == "number" and not all(v.isascii() and v.isdigit() for v in values):
        raise IntentError(f"{where}: {attribute.name} is a number, but got {list(values)}.")
    return Filter(attribute=attribute, operator=operator, values=values)


def _values(raw: Any, operator: Operator, where: str) -> tuple[str, ...]:
    """Check a filter's value has the shape the operator needs and return it as a cleaned tuple of strings.

    ONE operators take one string (a JSON number is converted to text). MANY
    operators take a non-empty list of strings. Every value is
    stripped, must not be empty (an empty LIKE would match every row) and must be at
    most MAX_VALUE_LENGTH characters (stops runaway LLM output).
    """
    if operator.operand_count == "ONE":
        if isinstance(raw, (int, float)):
            raw = str(raw)
        if not isinstance(raw, str):
            raise IntentError(f"{where}: {operator.name} needs one text value.")
        values = [raw]
    else:  # MANY
        if not isinstance(raw, list) or not raw:
            raise IntentError(f"{where}: {operator.name} needs a non-empty list of text values.")
        if not all(isinstance(v, str) for v in raw):
            raise IntentError(f"{where}: every value must be text.")
        values = list(raw)

    cleaned = []
    for v in values:
        v = v.strip()
        if not v:
            raise IntentError(f"{where}: values may not be empty.")
        if len(v) > MAX_VALUE_LENGTH:
            raise IntentError(f"{where}: a value is longer than {MAX_VALUE_LENGTH} characters.")
        cleaned.append(v)
    return tuple(cleaned)
