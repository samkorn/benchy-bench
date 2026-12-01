"""Check the sandbox the way a run will use it, without calling a model.

Starts one real sandbox from the same compose file a run uses, then:
runs sandbox/check_tools.py inside it (every tool the task statement
promises must build a small part), and confirms the network is off. No
OpenRouter credit is spent. Run it before every edition and after any
change to sandbox/.

Usage:
    python -m benchy_bench.sandbox_check
    python -m benchy_bench.sandbox_check --sandbox docker
"""

import argparse
import os
import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util import sandbox, store

ROOT = Path(__file__).resolve().parent.parent
COMPOSE_PATH = ROOT / 'sandbox' / 'compose.yaml'
LOG_DIR = ROOT / 'runs' / 'sandbox-check'
CHECK_PATH = '/opt/sandbox/check_tools.py'
# Same reason as in benchy_bench.sweep: the sandbox plug-in needs the 1.5
# Modal client, which predates the newest image builder.
MODAL_IMAGE_BUILDER = '2025.06'

NETWORK_PROBE = """\
import urllib.request
try:
    urllib.request.urlopen('https://pypi.org', timeout=15)
    print('reachable')
except Exception as error:
    print(f'blocked ({type(error).__name__})')
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--sandbox',
        default='modal',
        choices=('modal', 'docker')
    )
    args = parser.parse_args()
    os.environ.setdefault('MODAL_IMAGE_BUILDER_VERSION', MODAL_IMAGE_BUILDER)

    logs = inspect_eval(
        sandbox_check(args.sandbox),
        model='mockllm/model',
        log_dir=str(LOG_DIR),
        display='plain',
        fail_on_error=False
    )
    log = logs[0]
    if log.error or not log.samples or log.samples[0].error:
        error = log.error or (log.samples[0].error if log.samples else None)
        reason = error.message if error else "no sample ran"
        print(f"The sandbox did not start or the check crashed: {reason}")
        sys.exit(1)

    found = log.samples[0].store
    print(found.get('tools_output', '').rstrip())
    print(f"Network from inside the sandbox: {found.get('network')}")
    tools_work = found.get('tools_exit') == 0
    network_off = str(found.get('network', '')).startswith('blocked')
    if tools_work and network_off:
        print("Sandbox check passed.")
        return
    print("Sandbox check FAILED.")
    sys.exit(1)


@task
def sandbox_check(sandbox_type: str = 'modal') -> Task:
    return Task(
        dataset=[Sample(id='tools', input="Check the sandbox's tools.")],
        solver=run_checks(),
        sandbox=(sandbox_type, str(COMPOSE_PATH))
    )


@solver
def run_checks():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        record = store()
        tools = await sandbox().exec(['python', CHECK_PATH], timeout=900)
        record.set('tools_exit', tools.returncode)
        record.set('tools_output', tools.stdout + tools.stderr)
        probe = await sandbox().exec(
            ['python', '-c', NETWORK_PROBE],
            timeout=120
        )
        record.set('network', (probe.stdout + probe.stderr).strip())
        return state

    return solve


if __name__ == '__main__':
    main()
