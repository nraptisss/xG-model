from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from statsbombpy import sb

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_model.ingestion.statsbomb import fetch_match_shots
from xg_model.schema import coerce_shot_dataframe
from xg_model.utils.io import ensure_directory

RAW_DIR = ROOT / 'data' / 'raw' / 'statsbomb_open' / 'modern_male_senior'
OUTPUT_PATH = ROOT / 'data' / 'processed' / 'statsbomb_modern_male_senior_2015plus_shots.parquet'
MANIFEST_PATH = ROOT / 'data' / 'processed' / 'statsbomb_modern_male_senior_2015plus_manifest.json'


def main() -> int:
    parser = argparse.ArgumentParser(description='Build the modern senior men\'s StatsBomb shot dataset.')
    parser.add_argument('--min-season-end-year', type=int, default=2015)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--sleep-seconds', type=float, default=0.35)
    args = parser.parse_args()

    competitions = select_competitions(min_season_end_year=args.min_season_end_year)
    ensure_directory(RAW_DIR)

    manifest_rows: list[dict[str, object]] = []
    part_paths: list[Path] = []

    for _, comp in competitions.iterrows():
        part_path = RAW_DIR / part_filename(comp['competition_name'], comp['season_name'])
        partial_path = part_path.with_suffix('.partial.parquet')

        if args.refresh:
            if part_path.exists():
                part_path.unlink()
            if partial_path.exists():
                partial_path.unlink()

        if part_path.exists():
            shots = pd.read_parquet(part_path)
            match_count = int(shots['match_id'].nunique()) if not shots.empty else 0
            shot_count = int(len(shots))
            print(f'cached  {comp["competition_name"]} {comp["season_name"]}: {match_count} matches, {shot_count} shots')
        else:
            shots = fetch_competition_season(comp=comp, part_path=part_path, partial_path=partial_path, sleep_seconds=args.sleep_seconds)
            match_count = int(shots['match_id'].nunique()) if not shots.empty else 0
            shot_count = int(len(shots))
            print(f'saved   {part_path} ({shot_count} shots)')

        manifest_rows.append(
            {
                'competition_name': str(comp['competition_name']),
                'season_name': str(comp['season_name']),
                'competition_id': int(comp['competition_id']),
                'season_id': int(comp['season_id']),
                'country_name': str(comp['country_name']),
                'competition_gender': str(comp['competition_gender']),
                'season_end_year': int(comp['season_end_year']),
                'shots': int(shot_count),
                'matches': int(match_count),
                'path': str(part_path),
            }
        )
        part_paths.append(part_path)

    frames = [pd.read_parquet(path) for path in part_paths if path.exists()]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined = coerce_shot_dataframe(combined, source='statsbomb')

    ensure_directory(OUTPUT_PATH.parent)
    combined.to_parquet(OUTPUT_PATH, index=False)
    MANIFEST_PATH.write_text(json.dumps(manifest_rows, indent=2), encoding='utf-8')

    print(f'combined dataset saved to {OUTPUT_PATH}')
    print(f'manifest saved to {MANIFEST_PATH}')
    print(f'total matches: {sum(int(row["matches"]) for row in manifest_rows)}')
    print(f'total shots: {len(combined)}')
    print(f'total goals: {int(combined["goal"].fillna(0).sum())}')
    return 0


def fetch_competition_season(comp: pd.Series, part_path: Path, partial_path: Path, sleep_seconds: float) -> pd.DataFrame:
    matches = sb.matches(int(comp['competition_id']), int(comp['season_id']))
    match_ids = [int(match_id) for match_id in matches['match_id'].tolist()]

    existing = pd.DataFrame()
    fetched_ids: set[str] = set()
    if partial_path.exists():
        existing = pd.read_parquet(partial_path)
        fetched_ids = set(existing['match_id'].astype(str).tolist())
        print(f'resuming {comp["competition_name"]} {comp["season_name"]}: {len(fetched_ids)}/{len(match_ids)} matches already cached in partial file')
    else:
        print(f'fetching {comp["competition_name"]} {comp["season_name"]}: {len(match_ids)} matches')

    new_frames: list[pd.DataFrame] = []
    processed = len(fetched_ids)

    for match_id in match_ids:
        if str(match_id) in fetched_ids:
            continue

        frame = fetch_match_with_retry(
            match_id=match_id,
            competition_name=str(comp['competition_name']),
            season_name=str(comp['season_name']),
        )
        new_frames.append(frame)
        fetched_ids.add(str(match_id))
        processed += 1

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

        if len(new_frames) >= 10 or processed == len(match_ids):
            existing = flush_partial(existing, new_frames, partial_path)
            new_frames = []
            print(f'  match {processed}/{len(match_ids)}')

    final = flush_partial(existing, new_frames, partial_path) if new_frames else existing
    final = coerce_shot_dataframe(final, source='statsbomb')
    final.to_parquet(part_path, index=False)
    if partial_path.exists():
        partial_path.unlink()
    return final


def fetch_match_with_retry(match_id: int, competition_name: str, season_name: str, max_attempts: int = 8) -> pd.DataFrame:
    delays = [5, 10, 20, 30, 45, 60, 90, 120]
    for attempt in range(max_attempts):
        try:
            return fetch_match_shots(match_id=match_id, competition_name=competition_name, season_name=season_name)
        except Exception as exc:
            if attempt == max_attempts - 1:
                raise
            delay = delays[min(attempt, len(delays) - 1)]
            print(f'    retrying match {match_id} after error: {type(exc).__name__}: {exc}. sleeping {delay}s')
            time.sleep(delay)
    raise RuntimeError(f'Failed to fetch match {match_id}')


def flush_partial(existing: pd.DataFrame, new_frames: list[pd.DataFrame], partial_path: Path) -> pd.DataFrame:
    if new_frames:
        addition = pd.concat(new_frames, ignore_index=True) if len(new_frames) > 1 else new_frames[0]
        combined = pd.concat([existing, addition], ignore_index=True) if not existing.empty else addition.copy()
    else:
        combined = existing.copy()
    combined = coerce_shot_dataframe(combined, source='statsbomb')
    combined.to_parquet(partial_path, index=False)
    return combined


def select_competitions(min_season_end_year: int) -> pd.DataFrame:
    competitions = sb.competitions().copy()
    columns = ['competition_id', 'season_id', 'competition_name', 'season_name', 'country_name', 'competition_gender']
    competitions = competitions[columns].drop_duplicates()
    competitions = competitions[competitions['competition_gender'].eq('male')].copy()
    competitions = competitions[~competitions['competition_name'].str.contains('U20', case=False, na=False)].copy()
    competitions['season_end_year'] = competitions['season_name'].map(season_end_year)
    competitions = competitions[competitions['season_end_year'].ge(min_season_end_year)].copy()
    return competitions.sort_values(['season_end_year', 'competition_name', 'season_name']).reset_index(drop=True)


def season_end_year(value: str) -> int | None:
    text = str(value)
    if '/' in text:
        trailing = text.split('/')[-1]
        try:
            return 2000 + int(trailing) if len(trailing) == 2 else int(trailing)
        except ValueError:
            return None
    try:
        return int(text)
    except ValueError:
        return None


def part_filename(competition_name: str, season_name: str) -> str:
    return f'{slugify(competition_name)}__{slugify(season_name)}.parquet'


def slugify(value: str) -> str:
    text = re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower())
    return text.strip('_')


if __name__ == '__main__':
    raise SystemExit(main())
