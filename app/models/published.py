"""The published chains: what the scheduled test confirmed, in one small file every service reads.

A service that nobody uses tests nothing, and on a free host it forgets what it knew at every
sleep. So a scheduled job (``.github/workflows/model-check.yml``) runs this module every day,
tests the free models when a test is due, and commits the chains it confirmed to ``chain.json``
on the branch ``tested-models``. Every service in automatic mode reads that file at start-up and
after a model failed (:data:`app.config.DEFAULT_PUBLISHED_URL`): one request, no key, no free
request spent.

The file is a claim like any other, so :func:`parse` checks it before it is used: at most
64,000 bytes, version 1, a test date not in the future, one to three different ``:free`` ids per
role, and a fingerprint of everything the test is made of (the cases, the prompt, the rules,
the defaults). A fork that changes a prompt therefore ignores this project's file by itself.

A test is due (:func:`due`) when nothing usable is published, when the last test is six and a
half days old, when the last one confirmed nothing or recorded a model that failed its cases and
20 hours have passed, when OpenRouter's list loses a chain member or gains a candidate for an
open place, or when the run was started with ``--force``. Unrelated catalogue changes wait for
the weekly check.

Free models do not give the same answer twice, so one wrong answer is not yet the owner's
problem. A model of a chain that fails its cases while another model of the same chain passes
them is a warning: the failure is recorded (``quality_failures``), and the next daily run tests
again. The run turns red when the same model fails two judged tests in a row (a test that could
not judge it in between does not clear it), or when no other model of its chain passed.

Run by the workflow (``--previous`` is the file currently published, if any)::

    python -m app.models.published --previous previous/chain.json --out out/chain.json

It exits 0 when all is well (with or without a new file, with or without warnings), and 1 with
a line beginning "Failing this run on purpose:" when the owner has something to do.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.config import (
    DEFAULT_OPENROUTER_HEAVY,
    DEFAULT_OPENROUTER_JUDGE,
    DEFAULT_OPENROUTER_LIGHT,
    parse_model_chain,
)
from app.models import cases, rules
from app.models.cases import ROLES, Role
from app.models.catalogue import free_models, is_free_id
from app.models.testing import LIGHT_MAX_MEDIAN_S, STAMP, ModelReport, run_test

VERSION = 1
MAX_BYTES = 64_000
DUE_AFTER = timedelta(hours=156)
RETRY_AFTER = timedelta(hours=20)
STALE_AFTER = timedelta(days=14)
#: Models a scheduled test sends the cases to, at most (4 cases each).
SCHEDULED_MODELS = 24
#: Leave room for installation and publication inside the workflow's 30-minute deadline.
TEST_TIMEOUT_S = 20 * 60

DEFAULT_CHAINS: dict[Role, list[str]] = {
    "light": parse_model_chain(DEFAULT_OPENROUTER_LIGHT),
    "heavy": parse_model_chain(DEFAULT_OPENROUTER_HEAVY),
    "judge": parse_model_chain(DEFAULT_OPENROUTER_JUDGE),
}


class Unusable(Exception):
    """The published file cannot be used; the message says why, for the log."""


@dataclass(frozen=True)
class Published:
    tested: datetime
    chains: dict[Role, list[str]]
    free_list: list[str]
    confirmed: bool
    record: dict[str, Any]


def fingerprint() -> str:
    """A hash of what a test result depends on. A change to any of it makes old files stale."""
    material = [
        cases.fingerprint_material(),
        [rules.PLACES, sorted((k, list(v)) for k, v in rules.PREFERENCE.items())],
        {role: chain for role, chain in DEFAULT_CHAINS.items()},
        ["light-latency-from-light-cases-v1", LIGHT_MAX_MEDIAN_S],
        VERSION,
    ]
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _moment(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, STAMP).replace(tzinfo=UTC)
    except ValueError:
        return None


def parse(text: str, *, expected: str | None = None, now: datetime | None = None) -> Published:
    now = now or datetime.now(UTC)
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise Unusable("the file is larger than 64,000 bytes")
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise Unusable("the file is not JSON") from exc
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise Unusable("the file is not a version 1 chain file")
    tested = _moment(data.get("tested"))
    if tested is None or tested > now + timedelta(minutes=5):
        raise Unusable("the test date is missing or in the future")
    if data.get("fingerprint") != (expected or fingerprint()):
        raise Unusable("it was made by another version of the test")
    chains_raw = data.get("chains")
    if not isinstance(chains_raw, dict):
        raise Unusable("the file has no chains")
    chains: dict[Role, list[str]] = {}
    for role in ROLES:
        chain = chains_raw.get(role)
        if (
            not isinstance(chain, list)
            or not 1 <= len(chain) <= rules.PLACES
            or not all(is_free_id(model) for model in chain)
            or len(set(chain)) != len(chain)
        ):
            raise Unusable(f"the {role} chain is not one to three different free model ids")
        chains[role] = list(chain)
    if not isinstance(data.get("free_list", []), list) or not isinstance(data.get("confirmed", True), bool):
        raise Unusable("invalid catalogue or confirmation status")
    free_list = [m for m in data.get("free_list", []) if is_free_id(m)]
    return Published(tested, chains, free_list, data.get("confirmed", True), data)


def fetch(url: str, timeout: float = 8.0) -> str:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - a fixed https host
        return response.read(MAX_BYTES + 1).decode("utf-8")


def recorded_failures(record: dict[str, Any]) -> dict[Role, list[str]]:
    """The models a published file records as failing their role's cases, per role.

    A model stays recorded until a test passes it for that role or it leaves the chain; a test
    that could not judge it in between keeps it recorded.
    """
    raw = record.get("quality_failures")
    if not isinstance(raw, dict):
        return {}
    found: dict[Role, list[str]] = {}
    for role in ROLES:
        models = raw.get(role)
        named = [m for m in models if isinstance(m, str)] if isinstance(models, list) else []
        if named:
            found[role] = named
    return found


def _named(models: dict[Role, list[str]]) -> str:
    return "; ".join(f"{role}: {', '.join(chain)}" for role, chain in models.items() if chain)


def due(previous: Published | None, free_list: list[str], now: datetime, force: bool = False) -> str | None:
    """Why a test is due now, or None."""
    if force:
        return "the run was started with --force"
    if previous is None:
        return "nothing usable is published"
    for role, chain in previous.chains.items():
        missing = [m for m in chain if m not in free_list]
        if missing:
            return f"a model of the {role} chain is no longer listed: {', '.join(missing)}"
    recorded = recorded_failures(previous.record)
    retest = "a model of the chain failed its last test" + (f" ({_named(recorded)})" if recorded else "")
    retest += "; testing it again"
    attempt = previous.record.get("attempt")
    if isinstance(attempt, dict):
        attempted = _moment(attempt.get("at"))
        if attempted and attempted <= now:
            if now - attempted < RETRY_AFTER:
                return None  # a failed attempt never advances the successful-test date
            if recorded or attempt.get("status") == "failed":
                return retest
            return "the last attempt could not confirm every role, 20 hours ago or more"
    age = now - previous.tested
    if recorded and age >= RETRY_AFTER:
        return retest  # a record without an attempt date: the test date starts the clock
    if not previous.confirmed and age >= RETRY_AFTER:
        return "the last test confirmed nothing, 20 hours ago or more"
    if age >= DUE_AFTER:
        return "the last test is six and a half days old"
    if set(free_list) - set(previous.free_list) and any(
        len(chain) < rules.PLACES for chain in previous.chains.values()
    ):
        return "OpenRouter's list changed: a new free model could fill an open place"
    return None


def build(
    chains: dict[Role, list[str]],
    reports: list[ModelReport],
    free_list: list[str],
    tested: datetime,
    *,
    confirmed: bool,
    reason: str,
    placings: dict[Role, dict[str, str]],
) -> dict[str, Any]:
    return {
        "version": VERSION,
        "tested": tested.strftime(STAMP),
        "fingerprint": fingerprint(),
        "confirmed": confirmed,
        "reason": reason,
        "chains": chains,
        "placings": placings,
        "free_list": free_list,
        "models": [r.as_dict() for r in reports],
    }


def _summary(line: str) -> None:
    print(line)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _fail(why: str) -> int:
    _summary(f"Failing this run on purpose: {why}")
    # An annotation shows the cause on the run page, without digging through the test job.
    escaped = why.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::error title=Model check failed::{escaped}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"failure_reason={escaped}\n")
    return 1


#: Older files may record a failed test without naming the model.
UNKNOWN_FAILURE = (
    "an earlier test recorded a quality failure without naming the model; it stays recorded "
    "until a test confirms every role"
)


def _warn(why: str) -> None:
    _summary(f"::warning::{why}")


def _warn_recorded(previous: Published | None) -> None:
    """A recorded quality failure that no test judged this run: a warning, never red by itself."""
    if previous is None:
        return
    recorded = recorded_failures(previous.record)
    attempt = previous.record.get("attempt")
    if recorded:
        _warn(
            f"a model of a chain failed its cases at the last test ({_named(recorded)}); the failure "
            "stays recorded, the next test checks it again (one is due 20 hours after the last), "
            "and the run turns red if the same model fails again"
        )
    elif isinstance(attempt, dict) and attempt.get("status") == "failed":
        _warn(UNKNOWN_FAILURE)


def quality_alarm(
    chains: dict[Role, list[str]],
    reports: dict[str, ModelReport],
    failed_now: dict[Role, list[str]],
    recorded: dict[Role, list[str]],
) -> tuple[dict[Role, list[str]], dict[Role, list[str]]]:
    """Models whose failure turns this run red: (failed twice in a row, failed with no one passing).

    ``failed_now``: members of ``chains`` that this test judged and that failed their role
    (:func:`rules.members_failing`). ``recorded``: the failures the previous file recorded. A
    test that could not judge a model kept it recorded, so failed, not judged, failed is two
    failures in a row. Any other failure is a warning: another model of the chain passed.
    """
    twice: dict[Role, list[str]] = {}
    alone: dict[Role, list[str]] = {}
    for role in ROLES:
        failed = failed_now.get(role, [])
        twice[role] = [m for m in failed if m in recorded.get(role, [])]
        alone[role] = [
            m
            for m in failed
            if not any(
                other != m and other in reports and role in reports[other].roles() for other in chains[role]
            )
        ]
    return twice, alone


def _defer(
    why: str,
    previous: Published | None,
    now: datetime,
    free_list: list[str] | None = None,
    *,
    warn_recorded: bool = True,
) -> int:
    """An inconclusive check may keep fresh confirmed evidence, never manufacture freshness."""
    if previous is None or not previous.confirmed:
        return _fail(f"{why}; no confirmed published chains are available")
    if now - previous.tested > STALE_AFTER:
        return _fail(f"{why}; the last confirmed chains are over 14 days old")
    if free_list is not None and any(
        not any(m in free_list for m in chain) for chain in previous.chains.values()
    ):
        return _fail(f"{why}; a published role has no model still listed")
    if warn_recorded:
        _warn_recorded(previous)
    _warn(f"{why}; keeping chains confirmed {previous.tested:%Y-%m-%d}, without changing their date")
    return 0


def _write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def select_models(
    current: dict[Role, list[str]], free_list: list[str], previous: Published | None
) -> tuple[list[str], int]:
    """Always check incumbents; rotate bounded candidate batches so older arrivals get a turn."""
    incumbents = list(dict.fromkeys(m for chain in current.values() for m in chain if m in free_list))
    candidates = sorted(set(free_list) - set(incumbents))
    cursor = previous.record.get("candidate_cursor", 0) if previous else 0
    cursor = cursor if type(cursor) is int and cursor >= 0 else 0
    if not candidates:
        return incumbents, 0
    cursor %= len(candidates)
    count = min(max(0, SCHEDULED_MODELS - len(incumbents)), len(candidates))
    selected = (candidates[cursor:] + candidates[:cursor])[:count]
    return incumbents + selected, (cursor + count) % len(candidates)


async def _main(args: argparse.Namespace) -> int:
    from app.config import Settings
    from app.models.catalogue import allowance
    from app.providers import build_provider

    now = datetime.now(UTC)
    previous: Published | None = None
    if args.previous and args.previous.is_file():
        try:
            previous = parse(args.previous.read_text(encoding="utf-8"), now=now)
        except Unusable as exc:
            print(f"The published file is not usable ({exc}): a test is due.")
    base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    try:
        free_list = free_models(base)
    except (OSError, ValueError) as exc:
        return _defer(f"the free-model catalogue could not be read ({type(exc).__name__})", previous, now)
    current = previous.chains if previous else DEFAULT_CHAINS
    reason = due(previous, free_list, now, args.force)
    if reason is None:
        _summary(
            f"No test is due. Chains in use (tested {previous.tested:%Y-%m-%d}): "
            + "; ".join(  # type: ignore[union-attr]
                f"{role} {', '.join(chain)}" for role, chain in current.items()
            )
        )
        if previous and now - previous.tested > STALE_AFTER:
            return _fail("the published chains are over 14 days old")
        _warn_recorded(previous)
        return 0
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return _defer(f"a test is due ({reason}) but OPENROUTER_API_KEY is missing", previous, now, free_list)
    try:
        account = allowance(base, key)
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            return _fail(
                f"OpenRouter refused the key ({exc.code} on GET /api/v1/key): check the OPENROUTER_API_KEY secret"
            )
        if exc.code == 429 or exc.code >= 500:
            return _defer(
                f"the account record is temporarily unavailable (HTTP {exc.code})", previous, now, free_list
            )
        return _fail(f"OpenRouter's record of the key could not be read (HTTP {exc.code})")
    except (OSError, ValueError) as exc:
        return _defer(
            f"the account record could not be read ({type(exc).__name__})", previous, now, free_list
        )
    if account.get("is_management_key"):
        return _fail("OPENROUTER_API_KEY is a management key, which cannot call a model: make a regular key")
    left = account.get("remaining_today")
    to_test, next_cursor = select_models(current, free_list, previous)
    if left is None:
        _summary(
            "::warning::OpenRouter did not report today's remaining request count; only the fixed test cap can be enforced"
        )
    if isinstance(left, int) and left < len(to_test) * len(cases.CASES) + 50:
        return _defer(
            f"only {left} free requests are left today; a test needs about {len(to_test) * len(cases.CASES)} "
            "plus 50 reserved for users",
            previous,
            now,
            free_list,
        )
    print(f"A test is due: {reason}. Testing {len(to_test)} models.")
    provider = build_provider(Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key=key))
    try:
        async with asyncio.timeout(TEST_TIMEOUT_S):
            reports = await run_test(provider, to_test, seconds_between_starts=args.pace_s)
    except TimeoutError:
        return _defer("the bounded model test timed out", previous, now, free_list)
    finally:
        await provider.aclose()
    refused = rules.key_refused(reports)
    if refused:
        return _fail(refused)
    by_model = {r.model: r for r in reports}
    unlisted = {m for chain in current.values() for m in chain if m not in free_list}
    chains: dict[Role, list[str]] = {}
    placings: dict[Role, dict[str, str]] = {}
    for role in ROLES:
        chains[role], placings[role] = rules.repair(current[role], by_model, role=role, gone=unlisted)
    confirmed = all(any(role in by_model[m].roles() for m in chains[role] if m in by_model) for role in ROLES)
    record = build(chains, reports, free_list, now, confirmed=confirmed, reason=reason, placings=placings)
    record["candidate_cursor"] = next_cursor
    for role in ROLES:
        _summary(
            f"{role}: {', '.join(chains[role])} ({', '.join(f'{m} {p}' for m, p in placings[role].items())})"
        )
    for report in reports:
        line = f"- {report.model}: {report.verdict}, roles {', '.join(report.roles()) or 'none'}, median {report.median_s} s"
        closed = next((r for r in report.results if r.outcome == "unreachable"), None)
        if closed:
            said = f"; OpenRouter said: {closed.provider_said}" if closed.provider_said else ""
            line += f" ({closed.failure}: {closed.why}{said})"
        wrong = [f"{r.case_id}: {r.why}" for r in report.results if r.outcome == "wrong"]
        if wrong:
            line += f"; failed cases: {'; '.join(wrong)}"
        _summary(line)
    keep_previous = not confirmed and previous is not None and previous.confirmed
    published_chains = previous.chains if keep_previous and previous else chains
    # Judged by this test and failed. ``failing`` adds the recorded failures this test could not
    # judge; it is what chain.json records, as before.
    failed_now = {role: rules.members_failing(published_chains[role], by_model, role) for role in ROLES}
    failing = {role: list(models) for role, models in failed_now.items()}
    carried: dict[Role, list[str]] = {role: [] for role in ROLES}
    outstanding = previous.record.get("quality_failures", {}) if previous else {}
    recorded = recorded_failures(previous.record) if previous else {}
    for role, models in recorded.items():
        for model in models:
            # A tentative removal is not a repair when the old publication is kept.
            # Only a passing role test or an actually published removal clears a failure.
            if model in published_chains[role] and (
                model not in by_model or role not in by_model[model].roles()
            ):
                if model not in failing[role]:
                    failing[role].append(model)
                    carried[role].append(model)
    unknown_failure = False
    if keep_previous and previous:
        kept = dict(previous.record)
        kept["candidate_cursor"] = next_cursor
        last_attempt = previous.record.get("attempt")
        # Older records may name no failed model. Keep that unknown failure until a
        # complete confirmation; detailed failures can be cleared role by role.
        unknown_failure = (
            isinstance(last_attempt, dict)
            and last_attempt.get("status") == "failed"
            and not (isinstance(outstanding, dict) and any(outstanding.get(role) for role in ROLES))
        )
        kept["quality_failures"] = failing
        kept["attempt"] = {
            "at": now.strftime(STAMP),
            "status": "failed" if any(failing.values()) or unknown_failure else "inconclusive",
        }
        _write(args.out, kept)
        previous = replace(previous, record=kept)
    else:
        if any(failing.values()):
            record["quality_failures"] = failing
            record["attempt"] = {"at": now.strftime(STAMP), "status": "failed"}
        _write(args.out, record)
    twice, alone = quality_alarm(published_chains, by_model, failed_now, recorded)
    for role in ROLES:
        once = [m for m in failed_now[role] if m not in twice[role] and m not in alone[role]]
        if once:
            _warn(
                f"{role}: {', '.join(once)} failed the {role} cases in this test, but another model of "
                f"the {role} chain passed them. The failure is recorded in chain.json; the next daily "
                "run tests again, and the run turns red if the same model fails again"
            )
        if carried[role]:
            them = "it" if len(carried[role]) == 1 else "them"
            _warn(
                f"{role}: {', '.join(carried[role])} failed the {role} cases at an earlier test, and this "
                f"test could not judge {them} again. The failure stays recorded in chain.json; the next "
                "daily run tests again, and the run turns red if the same model fails again"
            )
    if unknown_failure:
        _warn(UNKNOWN_FAILURE)
    reasons = [
        f"{role}: {', '.join(models)} failed the {role} cases in two judged tests in a row"
        for role, models in twice.items()
        if models
    ] + [
        f"{role}: {', '.join(models)} failed the {role} cases and no other model of the {role} chain "
        "passed them"
        for role, models in alone.items()
        if models
    ]
    if reasons:
        return _fail(
            "; ".join(reasons) + "; only a person may reorder a chain: measure again "
            "(python -m app.models.testing --all), then change the defaults in app/config.py "
            "(README, Free models that stay working)"
        )
    if not confirmed:
        available = [m for m in free_list if m not in by_model or not by_model[m].unreachable]
        return _defer(
            "a role could not be confirmed by this attempt", previous, now, available, warn_recorded=False
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test the free models when due and write the chains to publish."
    )
    parser.add_argument("--previous", type=Path, help="the chain.json currently published")
    parser.add_argument("--out", type=Path, default=Path("out/chain.json"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pace-s", type=float, default=rules.SECONDS_BETWEEN_STARTS)
    return asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
