"""Read-only preflight for the external swing-data watchdog.

Run after 17:00 JST. Only the external scheduler may send a rerun request,
using the returned job_id. Run again immediately before sending it.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

REPO = 'noumi0713/stock-analysis-tool'
API = f'https://api.github.com/repos/{REPO}'
RAW = f'https://raw.githubusercontent.com/{REPO}'
JPX = 'https://www.jpx.co.jp/corporate/about-jpx/calendar/index.html'
BRANCH = 'swing-data-120d-latest'
WORKFLOW = 353912941
WORKFLOW_PATH = '.github/workflows/swing-data-120d.yml'
JST = ZoneInfo('Asia/Tokyo')
# First revision with the ZIP freshness check used by scheduled reruns.
EARLIEST_SAFE = dt.datetime.fromisoformat('2026-12-22T00:00:00+09:00')
ACTIVE_STATES = ('queued', 'in_progress', 'waiting', 'requested', 'pending')


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'swing-data-watchdog/1', 'Cache-Control': 'no-cache'})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=40) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if attempt or exc.code not in {500, 502, 503, 504}:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt:
                raise
        time.sleep(2)


def get_json(url):
    return json.loads(fetch(url))


def closures(html, year):
    # Scope to the official year heading and its first table, not derivative trading.
    heading = re.search(r'<h3\b[^>]*>\s*<span>\s*' + str(year) + r'年\s*</span>\s*</h3>', html)
    if heading is None:
        raise ValueError(f'JPX holiday table for {year} not found')
    table = re.search(r'<table\b[^>]*>(.*?)</table>', html[heading.end():], re.S)
    if table is None:
        raise ValueError('JPX holiday table missing')
    dates = {dt.date.fromisoformat(d.replace('/', '-')) for d in re.findall(r'<td\b[^>]*>\s*(' + str(year) + r'/\d{2}/\d{2})[（(]', table.group(1))}
    if not {dt.date(year, 1, 1), dt.date(year, 12, 31)} <= dates or len(dates) < 10:
        raise ValueError('JPX holiday table incomplete or changed format')
    return dates


def is_session(day, holidays):
    return day.weekday() < 5 and day not in holidays and (day.month, day.day) not in {(1, 1), (1, 2), (1, 3), (12, 31)}


def manifest_from_zip(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return json.loads(archive.read('manifest.json'))


def manifest_decision(today, outer, inner):
    expected = today.isoformat()
    # A readable ZIP is the authority. An incompatible mirror is a verification error.
    outer_date, inner_date = outer['expected_equity_date'], inner['expected_equity_date']
    if not outer['run_id'] or outer['run_id'] != inner['run_id'] or outer_date != inner_date:
        raise ValueError('Public manifest and ZIP manifest disagree')
    actual = dt.date.fromisoformat(inner_date)
    if actual > today:
        raise ValueError('Public ZIP date is in the future')
    return 'fresh' if inner_date == expected else 'stale'


def pick_candidate(runs):
    eligible = []
    for run in runs:
        if (run.get('workflow_id') == WORKFLOW and run.get('path') == WORKFLOW_PATH
                and run.get('event') == 'schedule' and run.get('head_branch') == 'main'
                and run.get('status') == 'completed'
                and dt.datetime.fromisoformat(run['created_at'].replace('Z', '+00:00')) >= EARLIEST_SAFE):
            eligible.append(run)
    if not eligible:
        raise ValueError('No eligible completed scheduled workflow run')
    return max(eligible, key=lambda run: run['created_at'])


def pick_job(jobs):
    matching = [job for job in jobs if job.get('name') == 'update' and job.get('status') == 'completed']
    if len(matching) != 1:
        raise ValueError('No unique completed update job in latest attempt')
    return matching[0]['id']


def publication():
    sha = get_json(f'{API}/branches/{BRANCH}')['commit']['sha']
    outer = get_json(f'{RAW}/{sha}/manifest.json')
    inner = manifest_from_zip(fetch(f'{RAW}/{sha}/chatgpt_120d.zip'))
    return sha, outer, inner


def active_runs():
    active = []
    for status in ACTIVE_STATES:
        result = get_json(f'{API}/actions/workflows/{WORKFLOW}/runs?status={status}&per_page=1')
        if result['total_count']:
            active.extend(run['id'] for run in result['workflow_runs'])
            if not result['workflow_runs']:
                raise ValueError(f'Active workflow exists but cannot identify: {status}')
    return active


def check(now=None):
    now = (now or dt.datetime.now(JST)).astimezone(JST)
    today = now.date()
    result = {'checked_at': now.isoformat(), 'expected_equity_date': today.isoformat()}
    # The monitor never asks for a session before its scheduled recovery window.
    if today.weekday() >= 5 or not dt.time(17) <= now.time() < dt.time(21):
        return dict(result, action='skip', reason='outside_monitor_window')
    if not is_session(today, closures(fetch(JPX).decode('utf-8'), today.year)):
        return dict(result, action='skip', reason='exchange_closed')
    sha, outer, inner = publication()
    state = manifest_decision(today, outer, inner)
    result.update(publication_sha=sha, published_date=inner['expected_equity_date'], published_run_id=inner['run_id'])
    if state == 'fresh':
        return dict(result, action='skip', reason='already_published')
    active = active_runs()
    if active:
        return dict(result, action='skip', reason='workflow_active', active_run_ids=active)
    runs = get_json(f'{API}/actions/workflows/{WORKFLOW}/runs?per_page=30')['workflow_runs']
    # Never rerun while a newly created run is visible, even if the status query raced.
    if any(run['status'] != 'completed' for run in runs):
        return dict(result, action='skip', reason='workflow_active')
    run = pick_candidate(runs)
    if now - dt.datetime.fromisoformat(run['created_at'].replace('Z', '+00:00')) >= dt.timedelta(days=30):
        raise ValueError('Eligible workflow run is outside GitHub rerun window')
    # Reruns use that run's workflow definition, so verify it contains the scheduled
    # freshness gate before authorizing an external rerun.
    workflow = fetch(f'{RAW}/{run["head_sha"]}/{WORKFLOW_PATH}').decode('utf-8')
    required = ('Check for missed daily update', "if: github.event_name == 'schedule'", 'zip_manifest.get("expected_equity_date") == expected', "steps.freshness.outputs.fresh != 'true'", 'group: swing-data-publication')
    if not all(marker in workflow for marker in required):
        raise ValueError('Candidate workflow does not contain expected freshness/concurrency safeguards')
    jobs = get_json(f'{API}/actions/runs/{run["id"]}/jobs')['jobs']
    job_id = pick_job(jobs)
    # Close the read/trigger race as far as possible; GitHub serializes publication too.
    if get_json(f'{API}/branches/{BRANCH}')['commit']['sha'] != sha:
        return dict(result, action='skip', reason='publication_changed_recheck')
    if active_runs():
        return dict(result, action='skip', reason='workflow_active')
    return dict(result, action='rerun', reason='zip_stale', workflow_run_id=run['id'], run_attempt=run['run_attempt'], job_id=job_id)


if __name__ == '__main__':
    try:
        print(json.dumps(check(), ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({'action': 'blocked', 'reason': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False))
        sys.exit(1)
