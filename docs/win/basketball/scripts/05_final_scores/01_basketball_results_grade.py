#!/usr/bin/env python3
"""Validated launcher for basketball grading.

The locked-picks/replay grading implementation remains in
01_basketball_results_grade_core.py.

This launcher:
- clears stale mismatch diagnostics before every run;
- rejects conflicting duplicate final scores;
- adds a safe grading fallback for selected rows whose game_id does not match
  the final-score game_id but whose game_date + home_team + away_team uniquely
  identify the same completed game.
"""
from __future__ import annotations
from functools import lru_cache

import csv
import math
import importlib.util
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS_DIR.parents[3]  # repository root (docs/win/basketball/scripts/05_final_scores/ -> repo root)
BASE = ROOT / "docs/win/basketball"
SELECT_BASE = BASE / "04_select"
RESULTS = BASE / "05_final_scores/results"
ERROR_DIR = BASE / "errors/05_final_scores"
CORE_PATH = Path(__file__).with_name("01_basketball_results_grade_core.py")
LEAGUES = ["nba", "ncaam", "wnba"]
LAUNCHER_LOG = ERROR_DIR / "01_basketball_results_grade_launcher.txt"


def _init_log() -> None:
    LAUNCHER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LAUNCHER_LOG, "w", encoding="utf-8") as handle:
        handle.write(f"=== 01_basketball_results_grade launcher | {datetime.now().isoformat(timespec='seconds')} ===\n")


def _log(msg: str, level: str = "INFO") -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] [{level}] {msg}"
    print(line)
    try:
        LAUNCHER_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LAUNCHER_LOG, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def clean(v) -> str:
    text = "" if v is None else str(v).strip()
    return "" if text.casefold() in {"nan", "none", "<na>", "null"} else text


def clean_date(v) -> str:
    return clean(v).replace("-", "_").replace("/", "_")


@lru_cache(maxsize=1)
def _team_normalizer():
    """Use the same league-specific team maps as the final-score fetcher."""
    path = Path(__file__).with_name("00_basketball_final_scores.py")
    spec = importlib.util.spec_from_file_location("basketball_finals_aliases", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import final-score normalizer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_team


def clean_team(v, league: str = "") -> str:
    return "" if pd.isna(v) else _team_normalizer()(v, league)




def comp(row: dict, league: str | None = None) -> tuple[str, str, str]:
    effective_league = league if league is not None else clean(row.get("league"))
    return (
        clean_date(row.get("game_date")),
        clean_team(row.get("home_team"), effective_league),
        clean_team(row.get("away_team"), effective_league),
    )




def score_sig(row: dict) -> tuple[str, str]:
    values = []
    for name in ("home_score", "away_score"):
        try:
            value = float(clean(row.get(name)))
            values.append(str(int(value)) if math.isfinite(value) and value >= 0 and value.is_integer() else "")
        except (TypeError, ValueError, OverflowError):
            values.append("")
    if values == ["0", "0"]:
        return "", ""
    return tuple(values)


def clear_stale_diagnostics() -> None:
    ERROR_DIR.mkdir(parents=True, exist_ok=True)
    for league in LEAGUES:
        for name in [
            f"{league}_game_id_no_match.csv",
            f"{league}_locked_game_id_no_match.csv",
        ]:
            (ERROR_DIR / name).unlink(missing_ok=True)


def validate_final_scores() -> None:
    errors: list[str] = []
    for league in LEAGUES:
        by_id: dict[str, tuple[tuple[str, str, str], tuple[str, str], str]] = {}
        by_comp: dict[tuple[str, str, str], tuple[tuple[str, str], str, str]] = {}
        folder = RESULTS / league
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.csv")):
            with path.open(newline="", encoding="utf-8-sig") as handle:
                for n, row in enumerate(csv.DictReader(handle), start=2):
                    key = comp(row, league)
                    scores = score_sig(row)
                    gid = clean(row.get("game_id"))
                    location = f"{path}:{n}"
                    if not all(key) or not all(scores):
                        _log(
                            f"{league.upper()} skipped final-score row {location}: "
                            f"date/home/away/score blank (date={clean(row.get('game_date'))!r}, "
                            f"home={clean(row.get('home_team'))!r}, away={clean(row.get('away_team'))!r}, "
                            f"home_score={clean(row.get('home_score'))!r}, away_score={clean(row.get('away_score'))!r})",
                            "WARN",
                        )
                        continue
                    if gid:
                        prior = by_id.get(gid)
                        if prior and (prior[0] != key or prior[1] != scores):
                            errors.append(
                                f"{league.upper()} game_id {gid} has conflicting finals: "
                                f"{prior[2]} vs {location}"
                            )
                        else:
                            by_id[gid] = (key, scores, location)
                    prior_comp = by_comp.get(key)
                    if prior_comp and prior_comp[0] != scores:
                        errors.append(
                            f"{league.upper()} {key} has conflicting scores: "
                            f"{prior_comp[1]} vs {location}"
                        )
                    elif (prior_comp and prior_comp[2] and gid
                          and prior_comp[2] != gid):
                        errors.append(
                            f"{league.upper()} {key} has conflicting game IDs: "
                            f"{prior_comp[2]} vs {gid} at {prior_comp[1]} vs {location}"
                        )
                    elif prior_comp is None:
                        by_comp[key] = (scores, location, gid)
                    elif not prior_comp[2] and gid:
                        by_comp[key] = (scores, location, gid)
    if errors:
        raise RuntimeError(
            "Final-score integrity validation failed:\n" + "\n".join(errors[:50])
        )




def load_core():
    spec = importlib.util.spec_from_file_location(
        "basketball_results_grade_core",
        CORE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load grading core: {CORE_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_final_score_composites(league: str) -> dict[tuple[str, str, str], dict]:
    """Return official identity and scores for each validated ordered composite."""
    matches = {}
    for path in sorted((RESULTS / league).glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key, scores = comp(row, league), score_sig(row)
                if not all(key) or not all(scores) or key[1] == key[2]:
                    continue
                prior = matches.get(key)
                if prior is not None and score_sig(prior) != scores:
                    raise RuntimeError(f"{league.upper()} ambiguous composite final: {key}")
                matches[key] = dict(row)
    return matches


def _iter_pick_rows(league: str):
    for folder_name in ("daily_picks", "locked_picks"):
        folder = SELECT_BASE / league / folder_name
        if not folder.exists():
            continue

        for path in sorted(folder.glob("*.csv")):
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    yield row


def install_composite_score_fallback(core) -> None:
    """Extend the core's score loader with safe alias rows for mismatched IDs.

    The core still grades by game_id. For a selected row whose game_id is absent
    from score data, this wrapper adds an in-memory score alias only when
    game_date + home_team + away_team identify exactly one non-conflicting final.
    No score CSV is rewritten and the selected row's original game_id is preserved.
    """
    original_loader = core.load_scores_for_league

    def load_scores_for_league_with_fallback(league: str) -> pd.DataFrame:
        scores = original_loader(league)
        if "game_id" not in scores.columns:
            scores = pd.DataFrame(columns=["game_id", "game_date", "home_team", "away_team", "home_score", "away_score"])

        known_ids = {
            clean(value)
            for value in scores["game_id"].dropna().tolist()
            if clean(value)
        }

        by_comp = _read_final_score_composites(league)
        aliases: list[dict[str, object]] = []
        candidates: dict[str, set[tuple[str, str, str]]] = {}
        for pick in _iter_pick_rows(league):
            gid = clean(pick.get("game_id"))
            if not gid or gid in known_ids:
                continue
            key = comp(pick, league)
            if all(key) and key[1] != key[2]:
                candidates.setdefault(gid, set()).add((key[0], *sorted(key[1:])))

        for gid, identities in sorted(candidates.items()):
            if len(identities) != 1:
                core.log(f"[{league}] ambiguous fallback pick identity: game_id={gid}", "WARN")
                continue
            date, team1, team2 = next(iter(identities))
            found = [by_comp[k] for k in ((date, team1, team2), (date, team2, team1)) if k in by_comp]
            if len(found) != 1:
                if found:
                    core.log(f"[{league}] ambiguous fallback final orientation: game_id={gid}", "WARN")
                continue
            final = found[0]
            hs, aws = score_sig(final)
            aliases.append({
                "game_id": gid, "game_date": clean_date(final.get("game_date")),
                "home_team": clean(final.get("home_team")),
                "away_team": clean(final.get("away_team")),
                "home_score": int(hs), "away_score": int(aws),
            })

        if aliases:
            alias_df = pd.DataFrame(aliases)
            scores = pd.concat([scores, alias_df], ignore_index=True)
            scores = scores.drop_duplicates(subset=["game_id"], keep="last")
            core.log(
                f"[{league}] composite final-score fallback added "
                f"{len(alias_df)} game_id alias(es)"
            )

        return scores

    core.load_scores_for_league = load_scores_for_league_with_fallback
    core.normalize_team_for_grading = clean_team


def main() -> None:
    _init_log()
    core_exit = 0
    try:
        _log("Clearing stale diagnostics")
        clear_stale_diagnostics()
        _log("Validating final scores")
        validate_final_scores()

        _log("Loading grading core")
        core = load_core()
        install_composite_score_fallback(core)
        _log("Running grading core")
        try:
            core.main()
        except SystemExit as exc:
            core_exit = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except Exception as exc:
        _log(f"FATAL: {exc}\n{traceback.format_exc()}", "ERROR")
        _log("STATUS: FAILED")
        sys.exit(1)

    try:
        text = core.LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        _log(f"Cannot read core log {core.LOG_FILE}: {exc}", "ERROR")
        _log("STATUS: FAILED")
        sys.exit(1)

    if "STATUS: FAILED" in text:
        _log(f"Core log reports FAILED: {core.LOG_FILE}", "ERROR")
        _log("STATUS: FAILED")
        sys.exit(1)
    if "STATUS: COMPLETED WITH ERRORS" in text or core_exit:
        _log(f"Core reports errors (exit code {core_exit}): {core.LOG_FILE}", "ERROR")
        _log("STATUS: COMPLETED WITH ERRORS")
        sys.exit(1)
    _log("STATUS: SUCCESS")


if __name__ == "__main__":
    main()
