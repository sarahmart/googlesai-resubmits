"""Create or reuse a one-file branch on the submitter's fork for manual review."""

import argparse
from datetime import date
import hashlib
import os
from pathlib import Path

import requests

from run_week import HUB_PATHS


def stage_submission(pathogen, reference, review_dir, owner, session):
  upstream, model_id = HUB_PATHS[pathogen]
  fork = f'{owner}/{upstream.split("/")[1]}'
  if fork.casefold() == upstream.casefold():
    raise ValueError(f'The submission fork must be separate from {upstream}')
  branch = f'forecast-{pathogen}-{reference}'
  filename = f'{reference}-{model_id}.csv'
  path = f'model-output/{model_id}/{filename}'
  content = (review_dir / filename).read_bytes()
  blob = hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()
  api = 'https://api.github.com/repos'

  def get(repo, endpoint, optional=False, **params):
    response = session.get(f'{api}/{repo}{endpoint}', params=params, timeout=60)
    if optional and response.status_code == 404:
      return None
    response.raise_for_status()
    return response.json()

  def post_to_fork(endpoint, payload):
    response = session.post(f'{api}/{fork}{endpoint}', json=payload, timeout=60)
    response.raise_for_status()
    return response.json()

  info = get(fork, '')
  if (not info['fork'] or info['full_name'].casefold() != fork.casefold()
      or info['parent']['full_name'].casefold() != upstream.casefold()):
    raise ValueError(f'{fork} must be a fork of {upstream}')

  base = get(upstream, '/branches/main')['commit']
  published = get(upstream, f'/contents/{path}', optional=True, ref=base['sha'])
  if published is not None:
    if published['sha'] != blob:
      raise ValueError(f'{upstream} already has a different forecast at {path}')
    return f'[Already submitted to the hub]({published["html_url"]})'

  ref_endpoint = f'/git/ref/heads/{branch}'
  if get(fork, ref_endpoint, optional=True) is None:
    tree = post_to_fork('/git/trees', {
        'base_tree': base['commit']['tree']['sha'],
        'tree': [{'path': path, 'mode': '100644', 'type': 'blob',
                  'content': content.decode('utf-8')}],
    })
    commit = post_to_fork('/git/commits', {
        'message': f'Add {model_id} forecast for {reference}',
        'tree': tree['sha'], 'parents': [base['sha']],
    })
    # Create only. A branch already offered for review may back an open PR.
    try:
      post_to_fork('/git/refs', {'ref': f'refs/heads/{branch}', 'sha': commit['sha']})
    except requests.HTTPError as error:
      if error.response.status_code != 422 or get(fork, ref_endpoint, optional=True) is None:
        raise

  head = f'{owner}:{branch}'
  changed = get(upstream, f'/compare/{base["sha"]}...{head}')['files']
  if (len(changed) != 1 or changed[0]['filename'] != path
      or changed[0]['status'] != 'added' or changed[0]['sha'] != blob):
    raise ValueError(f'{fork}:{branch} does not add exactly the reviewed CSV at {path}. '
                     'The existing branch was preserved. Inspect its diff before submitting.')
  return f'[Review and create pull request](https://github.com/{upstream}/compare/main...{head}?expand=1)'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('pathogen', choices=HUB_PATHS)
  parser.add_argument('reference', type=date.fromisoformat)
  parser.add_argument('review_dir', type=Path)
  parser.add_argument('fork_owner')
  args = parser.parse_args()
  token = os.environ.get('FORECAST_FORK_TOKEN')
  if not token:
    parser.exit(1, 'Set the FORECAST_FORK_TOKEN Actions secret to prepare the fork branch.\n')
  with requests.Session() as session:
    session.headers.update({'Authorization': f'Bearer {token}',
                            'Accept': 'application/vnd.github+json'})
    print(stage_submission(args.pathogen, args.reference, args.review_dir, args.fork_owner, session))


if __name__ == '__main__':
  main()
