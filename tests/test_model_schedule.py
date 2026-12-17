"""Scheduled checks react to relevant changes and retain real quality failures.

One wrong answer from a free model while another model of its chain passes is a warning; the
same model failing two judged tests in a row, or failing with no other model of its chain
passing, turns the run red.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from app import providers
from app.models import catalogue, published
from app.models.testing import CaseResult, ModelReport
from app.providers.base import ProviderError
from tests.test_models import NOW, RIGHT, Script, answering, harness_only, publishable, report


def full_record() -> published.Published:
    chain = ["a/x:free", "b/y:free", "c/z:free"]
    return published.parse(
        json.dumps(publishable(chains={role: chain for role in ("light", "heavy", "judge")})), now=NOW
    )


@pytest.mark.parametrize(
    "listing",
    [
        ["a/x:free", "b/y:free", "c/z:free", "new/model:free"],
        ["c/z:free", "a/x:free", "b/y:free"],
    ],
)
def test_full_chains_ignore_unrelated_catalogue_changes(listing: list[str]) -> None:
    assert published.due(full_record(), listing, NOW) is None


def test_removing_an_unused_model_does_not_spend_more_requests() -> None:
    previous = published.parse(
        json.dumps(publishable(free_list=["a/x:free", "b/y:free", "c/z:free", "old/model:free"])), now=NOW
    )
    assert published.due(previous, ["a/x:free", "b/y:free", "c/z:free"], NOW) is None


def test_a_withdrawn_chain_member_triggers_immediately() -> None:
    reason = published.due(full_record(), ["b/y:free", "c/z:free"], NOW)
    assert reason and "no longer listed: a/x:free" in reason


def test_new_candidates_only_trigger_when_a_role_has_space() -> None:
    previous = published.parse(json.dumps(publishable()), now=NOW)
    assert published.due(previous, previous.free_list, NOW) is None
    reason = published.due(previous, [*previous.free_list, "new/model:free"], NOW)
    assert reason and "open place" in reason


def test_full_chains_still_get_weekly_and_forced_checks() -> None:
    previous = full_record()
    assert published.due(previous, previous.free_list, NOW, force=True)
    assert published.due(previous, previous.free_list, NOW + timedelta(days=7))


def test_failure_annotation_and_job_output_escape_external_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert published._fail("100% failed\r\nsecond line") == 1
    assert "::error title=Model check failed::100%25 failed%0D%0Asecond line" in capsys.readouterr().out
    assert output.read_text() == "failure_reason=100%25 failed%0D%0Asecond line\n"


@pytest.mark.parametrize("bad_backup", [False, True])
async def test_scheduled_check_publishes_and_warns_about_a_bad_retained_model(
    bad_backup: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = ["good/primary:free", "bad/backup:free"]
    previous = tmp_path / "previous.json"
    previous.write_text(
        json.dumps(
            publishable(
                tested=datetime.now(UTC).strftime(published.STAMP),
                chains={role: models for role in ("light", "heavy", "judge")},
                free_list=models,
            )
        ),
        encoding="utf-8",
    )
    provider = Script(
        {models[1]: answering({"synthesis": "Call the supplier back [S1]."})} if bad_backup else {}
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-only")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(published, "free_models", lambda base: models)
    monkeypatch.setattr(catalogue, "allowance", lambda base, key: {"remaining_today": 1000})
    monkeypatch.setattr(providers, "build_provider", lambda settings: provider)
    out = tmp_path / "chain.json"
    args = argparse.Namespace(previous=previous, out=out, force=True, pace_s=0)

    # One failure while the primary passes is a warning: the run stays green.
    assert await published._main(args) == 0
    record = published.parse(out.read_text(encoding="utf-8"))
    assert record.confirmed
    assert record.chains["heavy"] == models  # passing backup order is never silently ranked
    log = capsys.readouterr().out
    assert "Failing this run" not in log and "::error" not in log
    assert not (tmp_path / "output").exists()
    if bad_backup:
        assert "failed cases: synthesis: did not name the 5-business-day hold" in log
        assert "::warning::heavy: bad/backup:free failed the heavy cases in this test" in log
        assert "the run turns red if the same model fails again" in log
        assert record.record["quality_failures"]["heavy"] == ["bad/backup:free"]
        assert "::warning::heavy: bad/backup:free" in (tmp_path / "summary").read_text(encoding="utf-8")
    else:
        assert "quality_failures" not in record.record and "::warning::" not in log


async def test_an_unconfirmed_role_still_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    models = ["bad/only:free"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-only")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(published, "DEFAULT_CHAINS", {role: models for role in ("light", "heavy", "judge")})
    monkeypatch.setattr(published, "free_models", lambda base: models)
    monkeypatch.setattr(catalogue, "allowance", lambda base, key: {"remaining_today": 1000})
    monkeypatch.setattr(
        providers, "build_provider", lambda settings: Script({models[0]: answering({"synthesis": "wrong"})})
    )
    out = tmp_path / "chain.json"
    assert await published._main(argparse.Namespace(previous=None, out=out, force=True, pace_s=0)) == 1
    assert not published.parse(out.read_text(encoding="utf-8")).confirmed


# ----------------------------------------- one wrong answer warns; a second one turns the run red

GOOD, BAD = "good/primary:free", "bad/backup:free"
PAIR = {"light": [GOOD, BAD], "heavy": [GOOD, BAD], "judge": [GOOD, BAD]}
#: Fails the heavy cases only: light and the judge do not need ``synthesis``.
WRONG = answering({"synthesis": "Call the supplier back [S1]."})
BUSY = ProviderError(BAD, "timeout", "temporary timeout")
START = datetime(2026, 12, 8, 6, 47, tzinfo=UTC)


def frozen(at: datetime) -> type[datetime]:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return at

    return Clock


class Daily:
    """The workflow once a day: each run reads the file the run before it published."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        chains: dict[str, list[str]],
        *,
        tested: datetime,
        listing: list[str] | None = None,
        **record: Any,
    ) -> None:
        self.monkeypatch, self.tmp_path, self.now = monkeypatch, tmp_path, tested
        self.listing = listing or sorted({m for chain in chains.values() for m in chain})
        self.previous, self.out = tmp_path / "previous.json", tmp_path / "chain.json"
        stamp = tested.strftime(published.STAMP)
        data = publishable(tested=stamp, chains=chains, free_list=self.listing, **record)
        self.previous.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-only")
        monkeypatch.setattr(published, "free_models", lambda base: self.listing)
        monkeypatch.setattr(catalogue, "allowance", lambda base, key: {"remaining_today": 1000})
        self.provider, self.summary, self.reason = Script(), "", ""

    async def run(
        self, behaviours: dict[str, Any] | None = None, *, hours: float = 24, force: bool = False
    ) -> int:
        """One run, ``hours`` after the last. ``summary`` and ``reason`` are this run's only."""
        self.now += timedelta(hours=hours)
        summary, output = self.tmp_path / "summary", self.tmp_path / "output"
        summary.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        self.monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        self.monkeypatch.setenv("GITHUB_OUTPUT", str(output))
        self.monkeypatch.setattr(published, "datetime", frozen(self.now))
        self.provider = Script(behaviours)
        self.monkeypatch.setattr(providers, "build_provider", lambda settings: self.provider)
        args = argparse.Namespace(previous=self.previous, out=self.out, force=force, pace_s=0)
        code = await published._main(args)
        self.summary = summary.read_text(encoding="utf-8") if summary.exists() else ""
        self.reason = output.read_text(encoding="utf-8") if output.exists() else ""
        if self.out.exists():  # the publish job runs whatever the verdict
            self.previous.write_text(self.out.read_text(encoding="utf-8"), encoding="utf-8")
            self.out.unlink()
        return code

    @property
    def file(self) -> published.Published:
        return published.parse(self.previous.read_text(encoding="utf-8"), now=self.now)


def recorded(model: str = BAD, at: datetime = START) -> dict[str, Any]:
    """What a run that warned about ``model`` in the heavy chain left in chain.json."""
    return {
        "quality_failures": {"light": [], "heavy": [model], "judge": []},
        "attempt": {"at": at.strftime(published.STAMP), "status": "failed"},
    }


async def test_the_same_model_failing_its_next_judged_test_turns_the_run_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START)
    assert await day.run({BAD: WRONG}, force=True) == 0
    assert f"::warning::heavy: {BAD} failed the heavy cases in this test" in day.summary
    assert day.file.record["quality_failures"]["heavy"] == [BAD] and day.reason == ""

    # The next day a test is due by itself, and the same model fails again.
    assert await day.run({BAD: WRONG}) == 1
    assert (
        day.file.record["reason"]
        == f"a model of the chain failed its last test (heavy: {BAD}); testing it again"
    )
    assert (
        f"Failing this run on purpose: heavy: {BAD} failed the heavy cases in two judged tests in a row"
        in day.summary
    )
    assert day.reason.startswith(
        f"failure_reason=heavy: {BAD} failed the heavy cases in two judged tests in a row"
    )
    assert "only a person may reorder a chain: measure again" in day.reason
    assert day.file.record["quality_failures"]["heavy"] == [BAD]


async def test_failed_then_not_judged_then_failed_turns_the_run_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START)
    assert await day.run({BAD: WRONG}, force=True) == 0
    assert await day.run({BAD: BUSY}) == 0  # rate limits and timeouts judge the moment
    assert f"::warning::heavy: {BAD} failed the heavy cases at an earlier test" in day.summary
    assert day.file.record["quality_failures"]["heavy"] == [BAD] and day.reason == ""
    assert await day.run({BAD: WRONG}) == 1
    assert "two judged tests in a row" in day.reason


async def test_the_only_model_of_a_role_failing_turns_the_run_red_at_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Neither model can judge, so nothing joins the judge chain behind the one that is there.
    no_judge = answering({"judge": "no idea"})
    day = Daily(monkeypatch, tmp_path, {"light": [GOOD], "heavy": [GOOD], "judge": [BAD]}, tested=START)
    assert await day.run({GOOD: no_judge, BAD: no_judge}, force=True) == 1
    assert f"judge: {BAD} failed the judge cases and no other model of the judge chain passed them" in (
        day.reason
    )
    assert day.file.record["quality_failures"]["judge"] == [BAD]


async def test_a_model_this_test_added_counts_as_another_model_of_the_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chains = {"light": [BAD], "heavy": [BAD], "judge": [BAD]}
    day = Daily(monkeypatch, tmp_path, chains, tested=START, listing=[BAD, GOOD])
    assert await day.run({BAD: WRONG}, force=True) == 0
    assert day.file.chains["heavy"] == [BAD, GOOD]  # kept in its place, a passing model behind it
    assert day.file.record["quality_failures"]["heavy"] == [BAD] and day.reason == ""


async def test_a_recorded_failure_on_a_day_without_a_test_only_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START, **recorded())
    assert await day.run(hours=5) == 0  # a push to main five hours after the test
    assert "No test is due" in day.summary and day.provider.calls == []
    assert f"::warning::a model of a chain failed its cases at the last test (heavy: {BAD})" in day.summary
    assert "the run turns red if the same model fails again" in day.summary
    assert day.reason == "" and day.file.record["quality_failures"]["heavy"] == [BAD]


def test_a_recorded_failure_makes_a_test_due_after_the_retry_interval_and_not_before() -> None:
    stamp = START.strftime(published.STAMP)
    listing = [BAD, GOOD]
    why = f"a model of the chain failed its last test (heavy: {BAD}); testing it again"
    for extra in (recorded(), {"quality_failures": {"heavy": [BAD]}}):  # with and without a date
        data = publishable(tested=stamp, chains=PAIR, free_list=listing, **extra)
        failed = published.parse(json.dumps(data), now=START)
        assert published.due(failed, listing, START + timedelta(hours=19)) is None
        assert published.due(failed, listing, START + timedelta(hours=21)) == why
    # Without a recorded failure the same file waits for the weekly test.
    clean = published.parse(json.dumps(publishable(tested=stamp, chains=PAIR, free_list=listing)), now=START)
    assert published.due(clean, listing, START + timedelta(hours=21)) is None


async def test_once_a_test_has_run_the_retry_clock_starts_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START, **recorded())
    assert await day.run({BAD: BUSY}) == 0  # due, but the model could not be judged
    assert day.file.record["attempt"]["at"] == day.now.strftime(published.STAMP)
    assert published.due(day.file, day.listing, day.now + timedelta(hours=19)) is None
    assert await day.run(hours=19) == 0 and day.provider.calls == []
    assert await day.run(hours=2) == 0 and day.provider.calls  # 21 hours after the last test


async def test_a_passing_retest_clears_the_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START)
    assert await day.run({BAD: WRONG}, force=True) == 0
    assert await day.run() == 0  # due by itself; every model passes
    assert "quality_failures" not in day.file.record and "attempt" not in day.file.record
    assert "::warning::" not in day.summary and day.reason == ""
    assert await day.run() == 0 and day.provider.calls == []  # and the weekly rhythm is back


async def test_the_16_december_heavy_episode_ends_without_a_red_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Lightning, third in the heavy chain, cited no passage once; the two models before it passed.

    That run was red (so was 28 November), and the next day every model passed.
    """
    ultra = "nvidia/nemotron-3-ultra-550b-a55b:free"
    omni = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    lightning = "nvidia/nemotron-3.5-lightning:free"
    chains = {"light": [lightning], "heavy": [ultra, omni, lightning], "judge": [ultra]}
    uncited = answering({"synthesis": RIGHT["synthesis"].replace(" [S1]", "").replace(" [S2]", "")})
    day = Daily(monkeypatch, tmp_path, chains, tested=datetime(2026, 12, 9, 6, 47, tzinfo=UTC))

    assert await day.run({lightning: uncited}, hours=7 * 24) == 0  # 16 December, the weekly test
    assert "failed cases: synthesis: the answer cites no passage" in day.summary
    assert f"::warning::heavy: {lightning} failed the heavy cases in this test" in day.summary
    assert day.file.chains["heavy"] == chains["heavy"]
    assert day.file.record["quality_failures"]["heavy"] == [lightning] and day.reason == ""

    assert await day.run() == 0  # 17 December: tested again by itself, and every model passes
    assert day.file.record["reason"] == (
        f"a model of the chain failed its last test (heavy: {lightning}); testing it again"
    )
    assert "quality_failures" not in day.file.record and day.reason == ""


@pytest.mark.parametrize(
    ("problem", "said"),
    [
        ("refused key", "OpenRouter refused the key (401 on GET /api/v1/key)"),
        ("management key", "is a management key"),
        ("a 403 to every model", "OpenRouter refused every model with a 403"),
        ("stale chains, no key", "the last confirmed chains are over 14 days old"),
        ("stale chains, no test due", "the published chains are over 14 days old"),
    ],
)
async def test_other_red_reasons_stay_red_with_a_recorded_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, problem: str, said: str
) -> None:
    hours = 15 * 24 if problem.startswith("stale") else 24
    # The failure alone would only warn. "no test due": its last retest was five hours ago.
    attempt = START + timedelta(hours=hours - 5) if problem.endswith("no test due") else START
    day = Daily(monkeypatch, tmp_path, PAIR, tested=START, **recorded(at=attempt))
    behaviours = None
    if problem == "refused key":

        def refused(base: str, key: str) -> dict[str, Any]:
            raise urllib.error.HTTPError("https://example.invalid", 401, "refused", {}, None)

        monkeypatch.setattr(catalogue, "allowance", refused)
    elif problem == "management key":
        monkeypatch.setattr(
            catalogue, "allowance", lambda base, key: {"is_management_key": True, "remaining_today": 1000}
        )
    elif problem == "a 403 to every model":
        behaviours = {model: harness_only(model) for model in (GOOD, BAD)}
    elif problem.endswith("no key"):
        monkeypatch.delenv("OPENROUTER_API_KEY")
    assert await day.run(behaviours, hours=hours) == 1
    assert said in day.reason and "Failing this run on purpose" in day.summary


def test_quality_alarm_names_the_case() -> None:
    chains = {"light": [], "heavy": ["a:free", "b:free"], "judge": []}
    failed_now = {"light": [], "heavy": ["b:free"], "judge": []}
    not_judged = ModelReport("a:free", [CaseResult(c, "no_answer", 0.1) for c in ("grounded", "synthesis")])
    passed = {"a:free": report("a:free"), "b:free": report("b:free", roles=("light", "judge"))}
    nobody = {"a:free": not_judged, "b:free": passed["b:free"]}
    none: dict[str, list[str]] = {}
    assert published.quality_alarm(chains, passed, failed_now, none) == (
        {"light": [], "heavy": [], "judge": []},
        {"light": [], "heavy": [], "judge": []},
    )
    twice, alone = published.quality_alarm(chains, passed, failed_now, {"heavy": ["b:free"]})
    assert twice["heavy"] == ["b:free"] and alone["heavy"] == []
    twice, alone = published.quality_alarm(chains, nobody, failed_now, none)
    assert twice["heavy"] == [] and alone["heavy"] == ["b:free"]
    # A failure recorded for another role is not a second failure for this one.
    twice, _ = published.quality_alarm(chains, passed, failed_now, {"light": ["b:free"]})
    assert twice["heavy"] == []
