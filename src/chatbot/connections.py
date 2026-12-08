"""Stubs for the two outside systems: the LLM and the database.

    query_llm(system_prompt, question)  -> the LLM's reply text (the raw JSON intent)
    run_sql(query)                      -> the rows the database returns

What: placeholders only. Neither is connected yet, and nothing in the pipeline
calls them. Each raises NotImplementedError until it is filled in.

How they will plug in:
  * query_llm has the same shape as intent_extraction.LLMCall, so once it is
    written it can be passed straight in: handle_question(question, query_llm).
  * run_sql takes the BuiltQuery that handle_intent / handle_question return and
    must execute query.sql with query.params (never query.readable_sql, which has
    the values inlined and is for people to read).

Why: keeps every call to an outside system in one file, so the rest of the code
stays testable without an LLM or a database.
"""

from __future__ import annotations

from typing import Any

from .sql_builder import BuiltQuery


def query_llm(system_prompt: str, question: str) -> str:
    """Send the system prompt and the analyst's question to the LLM; return its reply text.

    The reply should be the intent as a JSON object. It is not trusted:
    intent_extraction.parse_llm_reply and intent.parse_intent check it before any
    SQL is built. Not connected yet.
    """
    raise NotImplementedError("query_llm is not connected to an LLM yet.")


def run_sql(query: BuiltQuery) -> list[dict[str, Any]]:
    """Run a built query against the database (read-only login); return one dict per row.

    Execute query.sql with query.params as parameters. Not connected yet.
    """
    raise NotImplementedError("run_sql is not connected to a database yet.")
