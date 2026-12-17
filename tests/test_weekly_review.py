"""Test weekly submissions."""

from datetime import date
import json
from pathlib import Path
import sys
from threading import Event
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import weekly_review
from pipeline.stage_submission import stage_submission
import run_week

REFERENCE = date(2026, 12, 5)
REQUIRED = date(2026, 11, 28)


def test_fast_component_is_reported_while_first_is_still_running(monkeypatch, tmp_path):
  fast_reported = Event()

  def report(message, **kwargs):
    if 'OK   fast' in message:
      fast_reported.set()

  def run(argv, **kwargs):
    model = argv[argv.index('--model') + 1]
    if model == 'slow':
      assert fast_reported.wait(timeout=5), 'fast result was held behind slow model'
      return Mock(returncode=1, stderr='model failed', stdout='')
    return Mock(returncode=0)

  monkeypatch.setattr(run_week, 'print', report, raising=False)
  monkeypatch.setattr(run_week.subprocess, 'run', run)
  monkeypatch.setattr(run_week, 'components', lambda *_: (['slow', 'fast'], 'ascent'))
  monkeypatch.setattr(sys, 'argv', ['run_week.py', '--pathogen', 'flu', '--reference_date',
                                    '2026-12-19', '--jobs', '2', '--skip_inputs',
                                    '--repo_root', str(tmp_path)])
  with pytest.raises(SystemExit, match=r'1 component\(s\) failed: slow'):
    run_week.main()


@pytest.mark.parametrize(('created_at', 'expected'), [
    ('2026-12-02T18:15:00Z', REFERENCE),                # Wednesday
    ('2026-12-06T02:00:00Z', REFERENCE),                # still Saturday ET
    ('2026-07-05T04:30:00Z', date(2026, 7, 11)),        # Sunday in daylight time
    ('2026-12-30T18:15:00Z', date(2027, 1, 2)),
])
def test_reference_date(created_at, expected):
  assert weekly_review.reference_date(created_at) == expected


def test_wait_for_the_required_week(monkeypatch):
  latest = Mock(side_effect=[requests.Timeout('read timed out'), date(2026, 11, 21), REQUIRED])
  monkeypatch.setattr(weekly_review, 'latest_nhsn_week', latest)
  weekly_review.wait_for_release(REFERENCE, attempts=3, interval=0)
  assert latest.call_count == 3


@pytest.mark.parametrize(('week', 'message'), [
    (date(2026, 11, 21), 'unavailable after 2 checks'),
    (REFERENCE, 'is newer'),
])
def test_unusable_release_stops(monkeypatch, week, message):
  monkeypatch.setattr(weekly_review, 'latest_nhsn_week', lambda: week)
  with pytest.raises((RuntimeError, ValueError), match=message):
    weekly_review.wait_for_release(REFERENCE, attempts=2, interval=0)


def test_review_bundle_only_contains_this_weeks_files(tmp_path):
  data = tmp_path / 'data'
  csv = data / 'ensemble/rsv/2026-12-05-Google_SAI-RSVEns.csv'
  plot = data / 'figures/rsv_2026-12-05.png'
  provenance = data / 'inputs/rsv/provenance.json'
  for path in (csv, plot, provenance):
    path.parent.mkdir(parents=True)
  csv.write_text('validated CSV')
  csv.with_name('2026-11-28-Google_SAI-RSVEns.csv').write_text('previous week')
  plot.write_bytes(b'plot')
  provenance.write_text(json.dumps({'pathogen': 'rsv', 'last_week': REQUIRED.isoformat()}))
  bundle = tmp_path / 'review'
  weekly_review.collect_review('rsv', REFERENCE, bundle, data)
  assert {p.name: p.read_bytes() for p in bundle.iterdir()} == {
      p.name: p.read_bytes() for p in (csv, plot, provenance)}
  provenance.write_text(json.dumps({'pathogen': 'rsv', 'last_week': REFERENCE.isoformat()}))
  with pytest.raises(ValueError, match='expected rsv through 2026-11-28'):
    weekly_review.collect_review('rsv', REFERENCE, tmp_path / 'later', data)


def response(body=None, status=200):
  result = requests.Response()
  result.status_code = status
  result._content = json.dumps(body).encode()
  return result


@pytest.fixture(params=['flu', 'rsv'])
def fork_submission(tmp_path, request):
  pathogen = request.param
  upstream, model_id = run_week.HUB_PATHS[pathogen]
  fork = 'reviewer/' + upstream.split('/')[1]
  filename = f'{REFERENCE}-{model_id}.csv'
  (tmp_path / filename).write_bytes(b'test content\n')
  # Git blob ID of the literal bytes above.
  change = {'status': 'added', 'filename': f'model-output/{model_id}/{filename}',
            'sha': 'd670460b4b4aece5915caf5c68d12f560a9fe3e4'}
  api = Mock(spec=requests.Session)
  metadata = [
      response({'fork': True, 'full_name': fork, 'parent': {'full_name': upstream}}),
      response({'commit': {'sha': 'hub-main', 'commit': {'tree': {'sha': 'hub-tree'}}}}),
  ]

  def stage(reads, writes=()):
    api.get.side_effect = metadata + reads
    api.post.side_effect = writes
    return stage_submission(pathogen, REFERENCE, tmp_path, 'reviewer', api)

  return stage, api, change, upstream, fork, f'forecast-{pathogen}-{REFERENCE}'


def test_new_branch_has_one_reviewed_csv_and_only_writes_to_fork(fork_submission):
  stage, api, change, upstream, fork, branch = fork_submission
  link = stage([response(status=404), response(status=404), response({'files': [change]})],
               [response({'sha': 'tree'}), response({'sha': 'commit'}), response({})])
  assert f'https://github.com/{upstream}/compare/main...reviewer:{branch}?expand=1' in link
  writes = api.post.call_args_list
  assert [call.args[0] for call in writes] == [
      f'https://api.github.com/repos/{fork}/git/{endpoint}' for endpoint in ('trees', 'commits', 'refs')]
  assert writes[0].kwargs['json'] == {
      'base_tree': 'hub-tree', 'tree': [
          {'path': change['filename'], 'mode': '100644', 'type': 'blob', 'content': 'test content\n'}]}
  assert writes[1].kwargs['json']['parents'] == ['hub-main']
  assert writes[2].kwargs['json'] == {'ref': f'refs/heads/{branch}', 'sha': 'commit'}
  assert api.get.call_args.args[0].endswith(f'{upstream}/compare/hub-main...reviewer:{branch}')


def test_rerun_reuses_only_an_identical_branch(fork_submission):
  stage, api, change, _, _, _ = fork_submission
  def existing(files):
    return [response(status=404), response({'ref': 'existing'}), response({'files': files})]
  assert 'Review and create pull request' in stage(existing([change]))
  for files in ([], [dict(change, sha='other')], [dict(change, status='modified')],
                [dict(change, filename='rsv/wrong.csv')], [change, change]):
    with pytest.raises(ValueError, match='existing branch was preserved'):
      stage(existing(files))
  api.post.assert_not_called()


def test_another_run_created_the_branch_first(fork_submission):
  stage, _, change, _, _, _ = fork_submission
  link = stage([response(status=404), response(status=404), response({'ref': 'winner'}),
                response({'files': [change]})],
               [response({'sha': 'tree'}), response({'sha': 'commit'}), response(status=422)])
  assert 'Review and create pull request' in link


def test_already_published_forecasts_are_never_overwritten(fork_submission):
  stage, api, change, _, _, _ = fork_submission
  assert 'Already submitted' in stage([response({'sha': change['sha'], 'html_url': 'hub-file'})])
  with pytest.raises(ValueError, match='already has a different forecast'):
    stage([response({'sha': 'other'})])
  api.post.assert_not_called()
