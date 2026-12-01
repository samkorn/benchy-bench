"""Check the sandbox the way a run will use it, without calling a model.

Starts one real sandbox from the same compose file a run uses, then runs
`sandbox/check_tools.py` inside it (every tool the task statement
promises must build a small part) and confirms the network is off. No
OpenRouter credit is spent. Run it once after setting up, before every
edition, and after any change to `sandbox/`.

The first run builds the sandbox image, which takes a few minutes; later
runs reuse it.

Usage:
    benchy-bench check-sandbox
    benchy-bench check-sandbox --sandbox docker
"""

import argparse
import sys

from inspect_ai import Task, task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util import sandbox, store

from benchy_bench.config import (
    COMPOSE_PATH,
    RUNS_DIR,
    SANDBOX_TYPES,
    prepare_environment,
)

LOG_DIR = RUNS_DIR / 'sandbox-check'
CHECK_PATH = '/opt/sandbox/check_tools.py'

NETWORK_PROBE = """\
import urllib.request
try:
    urllib.request.urlopen('https://pypi.org', timeout=15)
    print('reachable')
except Exception as error:
    print(f'blocked ({type(error).__name__})')
"""


def main(argv: list[str] | None = None) -> None:
    """Check the sandbox's tools and that its network is off."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench check-sandbox',
        description=main.__doc__
    )
    parser.add_argument(
        '--sandbox',
        default='modal',
        choices=SANDBOX_TYPES,
        help="where the sandbox runs (default: modal)"
    )
    args = parser.parse_args(argv)
    prepare_environment()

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
    """An Inspect task that only exercises the sandbox; no model is used."""
    return Task(
        dataset=[Sample(id='tools', input="Check the sandbox's tools.")],
        solver=run_checks(),
        sandbox=(sandbox_type, str(COMPOSE_PATH))
    )


@solver
def run_checks():
    """Run the tool check and the network probe inside the sandbox."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """Record what the two checks printed and how they exited."""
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
