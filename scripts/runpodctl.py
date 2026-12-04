#!/usr/bin/env python3
"""Run runpodctl with the project API key, without sourcing the whole .env."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


def project_api_key():
    """Read only RUNPOD_API_KEY so unrelated .env values stay untouched."""
    # An already-exported variable is the usual choice for CI and shells.
    # It takes precedence over this repository's .env file.
    key = os.environ.get('RUNPOD_API_KEY', '').strip()
    if key:
        return key

    # The course .env contains values intended for dotenv parsers, not shell
    # syntax. Read just the RunPod line instead of sourcing the entire file.
    env_path = Path(__file__).resolve().parents[1] / '.env'
    if not env_path.is_file():
        return ''

    for line in env_path.read_text(encoding='utf-8').splitlines():
        name, separator, value = line.partition('=')
        if separator and name.strip() == 'RUNPOD_API_KEY':
            value = value.strip()
            # dotenv files may quote values; remove only matching outer quotes.
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value
    return ''


def main():
    """Pass all arguments to runpodctl with the API key in its environment."""
    # Prefer the normal PATH lookup. The second location covers user installs
    # where ~/.local/bin has not yet been added to the current PATH.
    executable = shutil.which('runpodctl')
    local_install = Path.home() / '.local' / 'bin' / 'runpodctl'
    if executable is None and local_install.is_file():
        executable = str(local_install)
    if executable is None:
        raise SystemExit(
            'runpodctl is not installed. See https://docs.runpod.io/runpodctl/overview'
        )

    # Never print the API key: it is passed only to the child process through
    # the standard environment-variable interface supported by runpodctl.
    key = project_api_key()
    if not key:
        raise SystemExit('Set RUNPOD_API_KEY in .env or export it in this shell.')
    child_env = os.environ.copy()
    child_env['RUNPOD_API_KEY'] = key

    result = subprocess.run([executable, *sys.argv[1:]], env=child_env, check=False)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
