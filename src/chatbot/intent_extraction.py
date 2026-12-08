"""Intent extraction: question -> LLM -> raw intent

What: builds the instructions for the LLM, sends the question, and reads the
reply as a JSON dict.

How: the system prompt is generated from metadata (query types, operators,
stereotypes, attributes, synonyms, examples), so adding an attribute to the JSON
also teaches the LLM about it. The LLM only turns a question into an intent JSON.
It never writes SQL and is never shown view or column names: the prompt lists
business names only.

The LLM itself is passed in as a function, so any internal LLM can be plugged
in (connections.query_llm has this shape):

    def my_llm(system_prompt: str, question: str) -> str: ...

Why: keeping the LLM's job this small (pick names and copy values) is what
makes the rest deterministic. The returned dict is not trusted:
pipeline.handle_intent checks it against the intent contract before any SQL is built.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from .errors import IntentExtractionError
from .metadata_loader import Metadata

LLMCall = Callable[[str, str], str]  # (system_prompt, question) -> reply text

UNSUPPORTED = "unsupported"  # the queryType the LLM writes when it can't answer


class UnsupportedQuestion(IntentExtractionError):
    """The LLM judged that the question can't be answered with the supported query types.

    Raised when the LLM replies {"queryType": "unsupported", "reason": ...}. A
    separate class so the chat interface can show a friendly "I can't answer that
    yet: <reason>" instead of a generic error.
    """


_RULES = """\
Rules:
1. Reply with exactly one JSON object and nothing else.
2. Never write SQL. Never mention database tables, views or column names.
3. Use only the query types, stereotype codes, attribute names and operators listed below.
4. anchor.identifier: copy the identifier exactly as the user typed it (e.g. "SREQ 123", "DATA-123").
   An identifier is a stereotype code or name followed by a number (SREQ-123, UC45,
   DATA 9, "use case 12"). An identifier the user names ALWAYS goes in "anchor", never
   in a filter: never write an EQUALS filter, or any other filter, whose value is an
   identifier. Filters are only for words to find in text or for field values such as
   a status. Wrong: "filters": [{"on": "SREQ", "operator": "EQUALS", "value": "SREQ-123"}].
   Right: "anchor": {"identifier": "SREQ-123"}.
   In a relationship, anchor.on is the stereotype the identifier belongs to. Leave "on" out
   when it is the source (the usual case); set "on" to the target only when the identifier
   belongs to the target.
5. Fields to see: in a lookup or search, put them in "columns". A relationship has no
   "columns": put them in "include", one entry per stereotype, with the fields under
   the stereotype they belong to, e.g. "the status of the data and the description of
   the steps" -> "include": [{"stereotype": "DATA", "columns": ["STATUS"]},
   {"stereotype": "USTP", "columns": ["DESCRIPTION"]}]. "Show the X column of Y" always
   means an include entry for Y with X in its columns, e.g. "show the requirement trace
   column of use case step" -> "include": [{"stereotype": "USTP", "columns":
   ["HAS_REQUIREMENT_TRACE"]}]. Only the source, the target, the
   stereotypes in "include" and the stereotypes a filter is on are shown; stereotypes
   the route only passes through are not. So if the user wants to see a stereotype
   between source and target ("the data of UC45 and the steps they come from"), put it
   in include. A filtered stereotype is shown with its filtered field without an
   include. Leave "include" out when the user asks to see nothing else.
6. Filter values: copy exactly the words or phrases the user typed. Never add synonyms,
   similar words, spelling variants or abbreviations of your own.
7. CONTAINS_ANY / CONTAINS_ALL: leave out "attribute" when the user does not name a field;
   the description is searched by default. Set "attribute" only when the user names a field.
8. "contains A" is one CONTAINS_ANY filter with value ["A"].
   "contains A or B or C" is one CONTAINS_ANY filter with value ["A", "B", "C"].
   "contains A and B and C" is one CONTAINS_ALL filter with value ["A", "B", "C"].
   Use CONTAINS_ALL only when the user joins phrases with "and", "all" or "both".
   Never split the phrases of one "contains" into several filters on the same
   stereotype. A condition on a different stereotype is its own filter, even with the
   same phrase ("... and their use cases containing the same word" -> a second filter,
   "on": "UC", with that phrase).
9. source: use a stereotype only when the user names it, by its code or its name
   (e.g. "use cases" -> UC). If the user names an object type that is not in the
   list below, write "source": "UNSUPPORTED". Never pick a different stereotype instead.
10. Filter values are only the words the user wants found in the text. Never put
   the name of an object type, stereotype or field into a filter value.
11. If the user asks to see or filter on a field that the stereotype doesn't have,
   write "UNSUPPORTED" as that attribute name (in columns, or as the filter's attribute).
   Never pick a different field instead.
12. If the question can't be expressed with these query types, reply
   {"queryType": "unsupported", "reason": "<one short sentence>"}.
13. relationship: if the question names an object (or objects) of one stereotype AND
   asks for other stereotypes linked to it ("and its UCs", "connecting X", "linked",
   "associated", "related"), it is a relationship, never a stereotypeSearch.
   stereotypeSearch is only for questions about one stereotype.
   source is the stereotype the question starts from. target is the stereotype whose
   objects the user wants returned, and only rows linked to one are returned: "Which
   UCs are connected to SREQ-85?" -> target UC. Leave target out when the user wants
   to see the object itself and whatever is linked to it: "Show SREQ-85 and connecting
   UCs and PROCs" -> source SREQ, no target, "include": [{"stereotype": "UC"},
   {"stereotype": "PROC"}]. Rules 9 and 11 apply to source and target.
   Other stereotypes the user wants to see alongside them ("and their data", "with
   their use case", "and the associated X") go in "include", not in target, even when
   they are not between source and target. They are shown when linked and left empty
   when not. "Show the SREQs of USTP7 and their data" -> source USTP, target SREQ,
   "include": [{"stereotype": "DATA"}]. But if the user also gives a condition on that
   stereotype ("use cases containing X", "use cases whose status is Y"), write a filter
   on it instead: a filtered stereotype is shown without an include, and only rows
   where it matches are returned.
14. relationship filters: every filter must have "on": the stereotype code it applies
   to. It is usually the source or the target, but it can be a stereotype between
   them or linked beyond them when the question puts the words on it (e.g. "through
   user steps that mention birth" -> "on": "USTP"). A filter with no "attribute"
   searches the description of the "on" stereotype."""


def build_system_prompt(metadata: Metadata) -> str:
    """The full instructions for the LLM, generated from metadata.

    Sections: the fixed rules (_RULES), then every query type with its fields and
    example questions, every operator with its synonyms, and every stereotype with
    its attributes, synonyms and example values. Only business names are included,
    never views or columns.
    """
    parts = [
        "You turn a Functional Analyst's question about Enterprise Architect requirements "
        "into an intent JSON object.",
        "",
        _RULES,
        "",
        "Query types:",
    ]
    for qt in metadata.query_types.values():
        parts.append(f"- {qt.name}: {qt.description}")
        for field, spec in qt.fields.items():
            req = "required" if spec.get("required") else "optional"
            parts.append(f"    {field} ({req}): {spec.get('description', '')}")
        for ex in qt.examples:
            parts.append(f"    Example: {ex['question']!r} -> {json.dumps(ex['intent'])}")

    parts += ["", "Operators:"]
    for op in metadata.operators.values():
        value = "one text value" if op.operand_count == "ONE" else "a list of text values"
        parts.append(
            f"- {op.name}: {op.description} Value: {value}. Works on: {', '.join(op.applies_to)}. "
            f"Words users may use: {', '.join(op.synonyms)}."
        )

    parts += ["", "Stereotypes and their attributes:"]
    for st in metadata.stereotypes.values():
        parts.append(f"- {st.code} ({st.display_name}). Identifiers look like {st.identifier_prefix}123.")
        for a in st.attributes:
            line = f"    {a.name} [{a.data_type}]: {a.description}"
            if a.synonyms:
                line += f" Also called: {', '.join(a.synonyms)}."
            if a.observed_values:
                line += f" Example values: {', '.join(a.observed_values)}."
            parts.append(line)
    return "\n".join(parts)


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_llm_reply(reply: str) -> dict[str, Any]:
    """Read the LLM's reply as one JSON object (a ```json fence around it is tolerated).

    Raises IntentExtractionError for an empty reply, invalid JSON or a non-object,
    and UnsupportedQuestion if the LLM said the question isn't supported. The dict
    returned is still unvalidated; parse_intent checks it next.
    """
    if not isinstance(reply, str) or not reply.strip():
        raise IntentExtractionError("The LLM returned an empty reply.")
    text = reply.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IntentExtractionError(f"The LLM reply is not valid JSON: {exc.msg}.") from exc
    if not isinstance(data, dict):
        raise IntentExtractionError("The LLM reply must be a JSON object.")
    if data.get("queryType") == UNSUPPORTED:
        raise UnsupportedQuestion(str(data.get("reason") or "This question isn't supported yet."))
    return data


def extract_intent(question: str, llm: LLMCall, metadata: Metadata) -> dict[str, Any]:
    """Ask the LLM to turn `question` into a raw intent dict.

    Rejects an empty question before calling the LLM, sends the generated system
    prompt plus the question, and parses the reply.
    """
    if not isinstance(question, str) or not question.strip():
        raise IntentExtractionError("The question is empty.")
    reply = llm(build_system_prompt(metadata), question.strip())
    return parse_llm_reply(reply)
