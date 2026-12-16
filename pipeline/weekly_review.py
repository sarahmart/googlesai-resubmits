"""Determine the submission week and collect files for manual review."""

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import requests

from pipeline.build_inputs import NHSN_RESOURCE
from run_week import HUB_PATHS


def reference_date(created_at):
  """Use the original workflow run's Eastern date, including on a rerun."""
  today = datetime.fromisoformat(created_at).astimezone(ZoneInfo('America/New_York')).date()
  return today + timedelta(days=(5 - today.weekday()) % 7)


def latest_nhsn_week():
  response = requests.get(
      NHSN_RESOURCE.replace('.csv', '.json'),
      params={'$select': 'max(weekendingdate) AS last_week'}, timeout=45)
  response.raise_for_status()
  return datetime.fromisoformat(response.json()[0]['last_week']).date()


def wait_for_release(reference, attempts=13, interval=900):
  required = reference - timedelta(weeks=1)
  for attempt in range(1, attempts + 1):
    try:
      latest = latest_nhsn_week()
    except (requests.Timeout, requests.ConnectionError) as error:
      detail = f'NHSN unavailable: {error}'
    except requests.HTTPError as error:
      if error.response.status_code != 429 and error.response.status_code < 500:
        raise
      detail = f'NHSN returned HTTP {error.response.status_code}'
    else:
      detail = f'latest NHSN week ending {latest}'
      if latest == required:
        print(detail, flush=True)
        return
      if latest > required:
        raise ValueError(f'{detail} is newer than the {required} expected for {reference}')
    print(f'Check {attempt}/{attempts}: {detail}. Waiting for {required}.', flush=True)
    if attempt < attempts:
      time.sleep(interval)
  raise RuntimeError(f'NHSN data through {required} unavailable after {attempts} checks: {detail}')


def collect_review(pathogen, reference, destination, data=Path('data')):
  """Package exactly the plot, validated submission and its source vintage."""
  _, model_id = HUB_PATHS[pathogen]
  provenance = data / 'inputs' / pathogen / 'provenance.json'
  vintage = json.loads(provenance.read_text())
  expected = reference - timedelta(weeks=1)
  if vintage['pathogen'] != pathogen or vintage['last_week'] != expected.isoformat():
    raise ValueError(f'{provenance} records {vintage["pathogen"]} through {vintage["last_week"]};'
                     f' expected {pathogen} through {expected}')
  files = [data / 'ensemble' / pathogen / f'{reference}-{model_id}.csv',
           data / 'figures' / f'{pathogen}_{reference}.png', provenance]
  for path in files:
    if not path.is_file() or path.stat().st_size == 0:
      raise ValueError(f'missing or empty review file: {path}')
  destination.mkdir(parents=True, exist_ok=False)
  for path in files:
    shutil.copyfile(path, destination / path.name)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest='command', required=True)
  commands.add_parser('date').add_argument('created_at')
  commands.add_parser('wait').add_argument('reference', type=date.fromisoformat)
  collect = commands.add_parser('collect')
  collect.add_argument('pathogen', choices=HUB_PATHS)
  collect.add_argument('reference', type=date.fromisoformat)
  collect.add_argument('destination', type=Path)
  args = parser.parse_args()
  if args.command == 'date':
    print(reference_date(args.created_at))
  elif args.command == 'wait':
    wait_for_release(args.reference)
  else:
    collect_review(args.pathogen, args.reference, args.destination)


if __name__ == '__main__':
  main()
