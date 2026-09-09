"""Deterministic natural-language -> SQL translation for the ``city_stats`` schema.

This is the offline stand-in for the LlamaIndex ``NLSQLTableQueryEngine``
(which prompts an LLM with the table schema). It is schema-aware and honest:
questions it does not understand yield a translation with ``sql=None`` and a
``could not translate`` reason instead of a guessed query.

Supported question families (all case-insensitive, entities are matched
against the actual table values):

* population of <city> / how many people live in <city>
* which state is <city> in
* cities in <state> / how many people live in <state>
* largest / smallest city (optionally within a state)
* cities with population above / below N (N may be ``2 million``, ``500k`` ...)
* how many cities, list cities, which states, total / average population
* is <city A> bigger than <city B>
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .db import TABLE_NAME, CityStatsDatabase, QueryResult
from .textutils import normalize

COULD_NOT_TRANSLATE = "could not translate"

POPULATION_WORDS = (
    "population", "populations", "populous", "populated", "inhabitants", "residents",
    "people", "how big", "how large", "size",
)
LARGEST_WORDS = (
    "largest", "biggest", "most populous", "most populated", "highest population",
    "most people", "most inhabitants", "most residents", "greatest population", "top city",
)
SMALLEST_WORDS = (
    "smallest", "least populous", "least populated", "lowest population", "fewest people",
    "fewest inhabitants", "fewest residents", "tiniest", "least people",
)
ABOVE_WORDS = (
    "above", "more than", "greater than", "over", "exceeding", "exceeds", "at least",
    "larger than", "bigger than", "higher than", "minimum of",
)
BELOW_WORDS = (
    "below", "less than", "fewer than", "under", "smaller than", "lower than", "at most",
    "maximum of",
)
COUNT_WORDS = (
    "how many cities", "number of cities", "count of cities", "count the cities",
    "count cities", "how many city", "how many towns",
)
LIST_WORDS = (
    "list", "which cities", "what cities", "show", "all cities", "all the cities",
    "every city", "name the cities", "cities are there", "cities are in", "cities do you",
    "cities does", "cities in", "rank", "ranking", "sorted",
)
STATE_LIST_WORDS = (
    "which states", "what states", "list of states", "all states", "all the states",
    "states are represented", "states are in", "states are there", "states do you",
    "states does", "states covered", "states in the",
)
TOTAL_WORDS = ("total", "combined", "sum", "altogether", "all together", "overall")
AVERAGE_WORDS = ("average", "mean", "avg")
STATE_OF_WORDS = (
    "which state", "what state", "state is", "state does", "located", "state of",
    "belong", "where is", "where's",
)
COMPARE_WORDS = (
    "bigger", "larger", "smaller", "more people", "more populous", "fewer people",
    "compare", "versus", "vs", "or",
)

_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(million|mil|m|thousand|k|billion|bn|b)?(?![\w.])",
    re.IGNORECASE,
)
_MULTIPLIERS = {
    "million": 1_000_000, "mil": 1_000_000, "m": 1_000_000,
    "thousand": 1_000, "k": 1_000,
    "billion": 1_000_000_000, "bn": 1_000_000_000, "b": 1_000_000_000,
}
_OPERATOR_WORDS = {">": "above", ">=": "of at least", "<": "below", "<=": "of at most"}


def parse_numbers(text: str) -> list[int]:
    """Extract integers from text, understanding ``2 million``, ``1,000,000`` and ``500k``."""
    numbers: list[int] = []
    for value, suffix in _NUMBER_RE.findall(normalize(text)):
        amount = float(value) * _MULTIPLIERS.get((suffix or "").lower(), 1)
        numbers.append(int(round(amount)))
    return numbers


def _has(text: str, phrases: Iterable[str]) -> str | None:
    """Return the first phrase found in ``text`` as a whole word/phrase, else None."""
    for phrase in phrases:
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text):
            return phrase
    return None


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return singular if count == 1 else (plural or singular + "s")


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{int(round(value)):,}"
    return str(value)


@dataclass
class Translation:
    """Result of translating a question: either a SQL query or an explanation."""

    question: str
    intent: str | None = None
    sql: str | None = None
    params: tuple = ()
    slots: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.sql is not None

    @property
    def rendered_sql(self) -> str | None:
        """The query with parameters inlined (display only; execution uses placeholders)."""
        if self.sql is None:
            return None
        rendered = self.sql
        for value in self.params:
            literal = str(value) if isinstance(value, (int, float)) else "'" + str(value).replace("'", "''") + "'"
            rendered = rendered.replace("?", literal, 1)
        return rendered

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "sql": self.rendered_sql,
            "slots": dict(self.slots),
            "reason": self.reason,
            "ok": self.ok,
        }


class Text2SQLEngine:
    """Template-based translator that knows the ``city_stats`` table and its values."""

    def __init__(
        self,
        db: CityStatsDatabase | None = None,
        cities: Iterable[str] | None = None,
        states: Iterable[str] | None = None,
    ):
        if db is not None:
            cities = db.distinct_values("city_name")
            states = db.distinct_values("state")
        self._cities = {c.lower(): c for c in (cities or [])}
        self._states = {s.lower(): s for s in (states or [])}
        names = sorted(list(self._cities) + list(self._states), key=len, reverse=True)
        self._entity_re = (
            re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(n) for n in names) + r")(?![a-z0-9])")
            if names
            else None
        )

    # ------------------------------------------------------------------ helpers
    @property
    def cities(self) -> list[str]:
        return sorted(self._cities.values())

    @property
    def states(self) -> list[str]:
        return sorted(self._states.values())

    def find_entities(self, question: str) -> tuple[list[str], list[str]]:
        """Return the (cities, states) mentioned in the question, using table values."""
        if self._entity_re is None:
            return [], []
        cities: list[str] = []
        states: list[str] = []
        for match in self._entity_re.finditer(normalize(question)):
            name = match.group(1)
            if name in self._cities and self._cities[name] not in cities:
                cities.append(self._cities[name])
            elif name in self._states and self._states[name] not in states:
                states.append(self._states[name])
        return cities, states

    # ---------------------------------------------------------------- translate
    def translate(self, question: str) -> Translation:
        q = normalize(question)
        cities, states = self.find_entities(q)
        numbers = parse_numbers(q)
        state = states[0] if states else None
        mentions_city_noun = _has(q, ("city", "cities", "town", "towns")) is not None
        pop = _has(q, POPULATION_WORDS)
        tr = Translation(question=question)

        if len(cities) >= 2 and (_has(q, COMPARE_WORDS) or pop or _has(q, LARGEST_WORDS) or _has(q, SMALLEST_WORDS)):
            return self._compare(tr, cities[:2])
        if _has(q, COUNT_WORDS):
            return self._count(tr, state)
        if _has(q, STATE_LIST_WORDS):
            return self._list_states(tr)
        if numbers and (pop or mentions_city_noun):
            above, below = _has(q, ABOVE_WORDS), _has(q, BELOW_WORDS)
            if above or below:
                op = {"at least": ">=", "minimum of": ">="}.get(above, ">") if above else {"at most": "<=", "maximum of": "<="}.get(below, "<")
                return self._threshold(tr, op, numbers[0], state)
        if _has(q, LARGEST_WORDS):
            return self._extreme(tr, "largest", state)
        if _has(q, SMALLEST_WORDS):
            return self._extreme(tr, "smallest", state)
        if pop and _has(q, AVERAGE_WORDS):
            return self._aggregate(tr, "average", state)
        if pop and _has(q, TOTAL_WORDS):
            return self._aggregate(tr, "total", state)
        if cities:
            if _has(q, STATE_OF_WORDS) and not pop:
                return self._state_of_city(tr, cities[0])
            if pop:
                return self._population_of_city(tr, cities[0])
            return self._unknown(
                tr,
                f"the question mentions {cities[0]} but asks about something the {TABLE_NAME} "
                f"table does not store (it only has city_name, population and state)",
            )
        if state:
            if pop and not mentions_city_noun:
                return self._state_population(tr, state)
            if pop or mentions_city_noun or _has(q, LIST_WORDS):
                return self._cities_in_state(tr, state)
            return self._unknown(
                tr,
                f"the question mentions {state} but asks about something the {TABLE_NAME} "
                f"table does not store (it only has city_name, population and state)",
            )
        if mentions_city_noun and (_has(q, LIST_WORDS) or pop):
            return self._list_cities(tr)
        if pop:
            return self._unknown(tr, "no city or state from the city_stats table was found in the question")
        return self._unknown(tr, "the question does not match any supported city_stats query pattern")

    # ---------------------------------------------------------------- templates
    @staticmethod
    def _where_state(state: str | None) -> tuple[str, tuple]:
        if state is None:
            return "", ()
        return " WHERE lower(state) = lower(?)", (state,)

    def _unknown(self, tr: Translation, why: str) -> Translation:
        tr.intent = None
        tr.reason = f"{COULD_NOT_TRANSLATE}: {why}"
        return tr

    def _population_of_city(self, tr: Translation, city: str) -> Translation:
        tr.intent = "population_of_city"
        tr.sql = f"SELECT city_name, population FROM {TABLE_NAME} WHERE lower(city_name) = lower(?)"
        tr.params = (city,)
        tr.slots = {"city": city}
        tr.reason = f"matched template 'population of <city>' with city={city!r}"
        return tr

    def _state_of_city(self, tr: Translation, city: str) -> Translation:
        tr.intent = "state_of_city"
        tr.sql = f"SELECT city_name, state FROM {TABLE_NAME} WHERE lower(city_name) = lower(?)"
        tr.params = (city,)
        tr.slots = {"city": city}
        tr.reason = f"matched template 'state of <city>' with city={city!r}"
        return tr

    def _cities_in_state(self, tr: Translation, state: str) -> Translation:
        tr.intent = "cities_in_state"
        tr.sql = (
            f"SELECT city_name, population FROM {TABLE_NAME} WHERE lower(state) = lower(?) "
            f"ORDER BY population DESC"
        )
        tr.params = (state,)
        tr.slots = {"state": state}
        tr.reason = f"matched template 'cities in <state>' with state={state!r}"
        return tr

    def _state_population(self, tr: Translation, state: str) -> Translation:
        tr.intent = "state_population"
        tr.sql = (
            f"SELECT city_name, population FROM {TABLE_NAME} WHERE lower(state) = lower(?) "
            f"ORDER BY population DESC"
        )
        tr.params = (state,)
        tr.slots = {"state": state}
        tr.reason = f"matched template 'population of cities in <state>' with state={state!r}"
        return tr

    def _extreme(self, tr: Translation, kind: str, state: str | None) -> Translation:
        where, params = self._where_state(state)
        order = "DESC" if kind == "largest" else "ASC"
        tr.intent = f"{kind}_city"
        tr.sql = f"SELECT city_name, population, state FROM {TABLE_NAME}{where} ORDER BY population {order} LIMIT 1"
        tr.params = params
        tr.slots = {"kind": kind, "state": state}
        tr.reason = f"matched template '{kind} city'" + (f" within state={state!r}" if state else "")
        return tr

    def _threshold(self, tr: Translation, op: str, value: int, state: str | None) -> Translation:
        where, params = self._where_state(state)
        clause = f"{where} AND" if where else " WHERE"
        tr.intent = "population_above" if op in (">", ">=") else "population_below"
        tr.sql = (
            f"SELECT city_name, population, state FROM {TABLE_NAME}{clause} population {op} ? "
            f"ORDER BY population DESC"
        )
        tr.params = params + (value,)
        tr.slots = {"operator": op, "value": value, "state": state}
        tr.reason = f"matched template 'cities with population {op} N' with N={value:,}"
        return tr

    def _count(self, tr: Translation, state: str | None) -> Translation:
        where, params = self._where_state(state)
        tr.intent = "count_cities"
        tr.sql = f"SELECT COUNT(*) AS city_count FROM {TABLE_NAME}{where}"
        tr.params = params
        tr.slots = {"state": state}
        tr.reason = "matched template 'how many cities'" + (f" within state={state!r}" if state else "")
        return tr

    def _list_cities(self, tr: Translation) -> Translation:
        tr.intent = "list_cities"
        tr.sql = f"SELECT city_name, population, state FROM {TABLE_NAME} ORDER BY population DESC"
        tr.reason = "matched template 'list all cities'"
        return tr

    def _list_states(self, tr: Translation) -> Translation:
        tr.intent = "list_states"
        tr.sql = f"SELECT DISTINCT state FROM {TABLE_NAME} ORDER BY state"
        tr.reason = "matched template 'list all states'"
        return tr

    def _aggregate(self, tr: Translation, kind: str, state: str | None) -> Translation:
        where, params = self._where_state(state)
        func = "SUM" if kind == "total" else "AVG"
        tr.intent = f"{kind}_population"
        tr.sql = f"SELECT COUNT(*) AS city_count, {func}(population) AS {kind}_population FROM {TABLE_NAME}{where}"
        tr.params = params
        tr.slots = {"kind": kind, "state": state}
        tr.reason = f"matched template '{kind} population'" + (f" within state={state!r}" if state else "")
        return tr

    def _compare(self, tr: Translation, cities: list[str]) -> Translation:
        tr.intent = "compare_cities"
        tr.sql = (
            f"SELECT city_name, population FROM {TABLE_NAME} "
            f"WHERE lower(city_name) IN (lower(?), lower(?)) ORDER BY population DESC"
        )
        tr.params = tuple(cities)
        tr.slots = {"cities": list(cities)}
        tr.reason = f"matched template 'compare <city A> and <city B>' with {cities[0]!r} and {cities[1]!r}"
        return tr

    # ----------------------------------------------------------------- describe
    def describe(self, tr: Translation, result: QueryResult) -> str:
        """Turn query rows into a natural-language answer for the matched template."""
        rows = result.rows
        slots = tr.slots
        intent = tr.intent
        if intent == "population_of_city":
            if not rows:
                return f"No city named {slots['city']} was found in the database."
            return f"The population of {rows[0][0]} is {_fmt(rows[0][1])}."
        if intent == "state_of_city":
            if not rows:
                return f"No city named {slots['city']} was found in the database."
            return f"{rows[0][0]} is in {rows[0][1]}."
        if intent == "cities_in_state":
            if not rows:
                return f"No cities in the database are located in {slots['state']}."
            listing = ", ".join(f"{name} ({_fmt(pop)})" for name, pop in rows)
            n = len(rows)
            return f"There {_plural(n, 'is', 'are')} {n} {_plural(n, 'city', 'cities')} in {slots['state']} in the database: {listing}."
        if intent == "state_population":
            if not rows:
                return f"No cities in the database are located in {slots['state']}."
            total = sum(pop for _, pop in rows)
            listing = ", ".join(f"{name} ({_fmt(pop)})" for name, pop in rows)
            n = len(rows)
            return (
                f"The database lists {n} {_plural(n, 'city', 'cities')} in {slots['state']} with a combined "
                f"population of {_fmt(total)}: {listing}."
            )
        if intent in ("largest_city", "smallest_city"):
            kind = slots["kind"]
            if not rows:
                return f"No cities were found{' in ' + slots['state'] if slots.get('state') else ''}."
            name, pop, state = rows[0]
            scope = f" in {slots['state']}" if slots.get("state") else ""
            return f"The {kind} city by population{scope} is {name} ({_fmt(pop)}), located in {state}."
        if intent in ("population_above", "population_below"):
            wording = _OPERATOR_WORDS[slots["operator"]]
            scope = f" in {slots['state']}" if slots.get("state") else ""
            if not rows:
                return f"No cities{scope} have a population {wording} {_fmt(slots['value'])}."
            listing = ", ".join(f"{name} ({_fmt(pop)}, {state})" for name, pop, state in rows)
            n = len(rows)
            return (
                f"There {_plural(n, 'is', 'are')} {n} {_plural(n, 'city', 'cities')}{scope} with a population "
                f"{wording} {_fmt(slots['value'])}: {listing}."
            )
        if intent == "count_cities":
            n = int(rows[0][0]) if rows else 0
            scope = f" in {slots['state']}" if slots.get("state") else " in the database"
            return f"There {_plural(n, 'is', 'are')} {n} {_plural(n, 'city', 'cities')}{scope}."
        if intent == "list_cities":
            if not rows:
                return "The database contains no cities."
            listing = ", ".join(f"{name} ({_fmt(pop)}, {state})" for name, pop, state in rows)
            return f"The database contains {len(rows)} cities: {listing}."
        if intent == "list_states":
            if not rows:
                return "The database contains no states."
            return f"The database covers {len(rows)} states: {', '.join(row[0] for row in rows)}."
        if intent in ("total_population", "average_population"):
            n = int(rows[0][0]) if rows else 0
            value = rows[0][1] if rows else None
            scope = f" in {slots['state']}" if slots.get("state") else " in the database"
            if not n or value is None:
                return f"No cities were found{scope}."
            label = "total" if intent == "total_population" else "average"
            return f"The {label} population of the {n} {_plural(n, 'city', 'cities')}{scope} is {_fmt(value)}."
        if intent == "compare_cities":
            if len(rows) < 2:
                return "Both cities must exist in the database to compare them."
            (a, pa), (b, pb) = rows[0], rows[1]
            if pa == pb:
                return f"{a} and {b} have the same population ({_fmt(pa)})."
            return f"{a} ({_fmt(pa)}) has a larger population than {b} ({_fmt(pb)})."
        return result.as_text()

    def answer(self, question: str, db: CityStatsDatabase) -> tuple[Translation, QueryResult | None, str]:
        """Convenience: translate, execute against ``db`` and describe in one call."""
        tr = self.translate(question)
        if not tr.ok:
            return tr, None, tr.reason
        result = db.run_query(tr.sql, tr.params)
        return tr, result, self.describe(tr, result)
