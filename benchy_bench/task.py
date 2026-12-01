"""The Benchy-from-memory task for Inspect.

One sample: build a 3DBenchy in CAD, in a sandbox with no network, and
leave the mesh at a fixed path. Every model gets the same minimal loop,
the same tools and the same budget; the score is the geometric index
from benchy_bench.scoring.

Everything a model is told lives in this file: the system prompt, the
task statement and the tools' descriptions. Changing any of it, the
budget or the sandbox image changes the task, so bump TASK_VERSION when
you do. docs/task.md explains the design.
"""

import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    execute_tools,
    get_model,
)
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import (
    ContentImage,
    ContentText,
    ToolError,
    bash,
    python,
    tool,
)
from inspect_ai.util import sandbox, store

from benchy_bench.config import COMPOSE_PATH, ROOT, from_root
from benchy_bench.credit import usage_now

OUT_DIR = '/home/agent/out'
MESH_PATH = f'{OUT_DIR}/benchy.stl'

# 0.1.0: edition 2026-11-30. build123d could not be imported in the
#        sandbox, although the task statement promised it.
# 0.2.0: sandbox packages pinned and build123d working. Scores are not
#        comparable with 0.1.0.
TASK_VERSION = '0.2.0'
MAX_TURNS = 30
MINUTES = 150
SPEND_CAP_USD = 10.0
TOKEN_LIMIT = 5_000_000
TOOL_TIMEOUT = 300
SCORING_TIMEOUT = 1800
TURN_NOTICES = (15, 10, 5, 3, 2, 1)

SYSTEM_PROMPT = (
    "You are a CAD engineer working alone in a Linux sandbox that has no "
    "internet access. You work by calling tools. Think carefully about "
    "geometry and check your work before you finish."
)

TASK_STATEMENT = """\
Build a CAD model of the 3DBenchy, the well-known 3D-printing benchmark \
tugboat, from memory, as faithfully as you can.

How it is judged
Your mesh is compared geometrically with the real 3DBenchy: overall \
surface distance, volume overlap, silhouettes from the side, top and \
front, and how well each part (hull, bow, stern, deck fittings, bridge, \
roof, chimney) matches in shape, size and position. True dimensions \
matter: your model is not rescaled before it is compared.

Rules
- There is no internet and no Benchy file anywhere in the sandbox. Build \
the geometry yourself, in code.
- Use any installed CAD tool: build123d or CadQuery (Python, OpenCascade \
kernel), or OpenSCAD (`openscad -o out.stl in.scad`). numpy, scipy, \
trimesh, shapely and manifold3d are installed too.
- Units are millimetres, at the real Benchy's size.
- Orientation: +X points to the bow, +Z is up, the hull bottom sits on \
Z = 0, the stern-most point is at X = 0, and the boat is centred on Y = 0.
- Deliverables, both in {out_dir}/:
  - benchy.stl: the final mesh, one watertight solid.
  - the source that generates it, as model.py or model.scad.

Tools
- bash and python run in the sandbox. The working directory is \
/home/agent and each call times out after {tool_minutes} minutes.
- {render_line}
- submit ends the task.

Budget
You have at most {max_turns} turns (a turn is one response from you, \
which may call tools), {minutes} minutes, and a fixed spending allowance \
for your own inference. You will be told when any of them is running \
low. Whatever is at {mesh_path} when you submit or run out is what gets \
scored, so save a valid benchy.stl early and overwrite it as you improve \
the model."""

RENDER_WITH_IMAGES = (
    "render shows you four views of an STL file from the sandbox, with "
    "its measurements, so you can look at your work."
)
RENDER_TEXT_ONLY = (
    "render reports the measurements of an STL file from the sandbox "
    "(size, position, volume, watertightness). You cannot be shown "
    "images, so inspect shape through your own code."
)


@task
def benchy(
    run_dir: str,
    sandbox_type: str = 'modal',
    vision: bool = True,
    max_turns: int = MAX_TURNS,
    minutes: int = MINUTES,
    spend_cap: float = SPEND_CAP_USD
) -> Task:
    """Build a 3DBenchy in CAD, from memory, and be scored on the mesh.

    Args:
        run_dir: Folder that receives the episode's renders, delivered
            files and score. Relative paths are taken from the
            repository root.
        sandbox_type: Sandbox provider, `modal` or `docker`.
        vision: Whether the model can be shown images. If not, the
            `render` tool returns measurements only.
        max_turns: Most responses the model may give.
        minutes: Working-time limit for the episode.
        spend_cap: Most the model's own inference may cost, in dollars.
    """
    statement = TASK_STATEMENT.format(
        out_dir=OUT_DIR,
        mesh_path=MESH_PATH,
        tool_minutes=TOOL_TIMEOUT // 60,
        render_line=RENDER_WITH_IMAGES if vision else RENDER_TEXT_ONLY,
        max_turns=max_turns,
        minutes=minutes
    )
    return Task(
        dataset=[Sample(id='3dbenchy', input=statement)],
        solver=cad_agent(run_dir, vision, max_turns, spend_cap),
        scorer=benchy_index(run_dir),
        sandbox=(sandbox_type, str(COMPOSE_PATH)),
        working_limit=minutes * 60,
        token_limit=TOKEN_LIMIT,
        version=TASK_VERSION
    )


# --- Agent loop ----------------------------------------------------------

@solver
def cad_agent(run_dir: str, vision: bool, max_turns: int, spend_cap: float):
    """A deliberately plain loop: generate, run the tools, repeat.

    The loop ends when the model calls `submit`, or when it runs out of
    turns, spending allowance or context. The model is told when a
    budget is running low. Nothing here is tuned to any one model.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        """Run one episode and record how it ended."""
        tools = [
            bash(timeout=TOOL_TIMEOUT),
            python(timeout=TOOL_TIMEOUT),
            render(run_dir, vision),
            submit()
        ]
        model = get_model()
        state.messages.insert(0, ChatMessageSystem(content=SYSTEM_PROMPT))
        spent, billed, turns = 0.0, 0.0, 0
        warned, ended = False, 'turn budget used'
        record = store()
        used_at_start = await usage_now()

        while turns < max_turns:
            output = await model.generate(state.messages, tools)
            turns += 1
            state.output = output
            state.messages.append(output.message)
            billed += last_request_cost() or 0.0
            used = await usage_now()
            if used is not None and used_at_start is not None:
                spent = max(billed, used - used_at_start)
            else:
                spent = billed
            record.set('turns', turns)
            record.set('spent_usd', round(spent, 4))

            if output.stop_reason == 'model_length':
                ended = 'context window full'
                break
            calls = output.message.tool_calls or []
            if calls:
                result = await execute_tools(state.messages, tools)
                state.messages.extend(result.messages)
                if any(call.function == 'submit' for call in calls):
                    ended = 'submitted'
                    break
            if spent >= spend_cap:
                ended = 'spending allowance used'
                break

            notes = []
            if not calls:
                notes.append(
                    "You did not call a tool. Keep working with the tools, "
                    "or call submit if you are finished."
                )
            if output.stop_reason == 'max_tokens':
                notes.append(
                    "Your last response hit the output limit and was cut "
                    "off. Use shorter responses; write long code to a "
                    "file in pieces if you need to."
                )
            left = max_turns - turns
            if left in TURN_NOTICES:
                notes.append(f"Budget: {left} turns left.")
            if not warned and spent >= 0.7 * spend_cap:
                warned = True
                notes.append(
                    "Budget: about 30% of your spending allowance is "
                    "left. Make sure a good benchy.stl is saved."
                )
            if notes:
                state.messages.append(ChatMessageUser(content=' '.join(notes)))

        record.set('ended', ended)
        return state

    return solve


def last_request_cost() -> float | None:
    """Dollars OpenRouter billed for the most recent model request.

    OpenRouter reports the cost of each request in its response. The
    key's running total is also read, but it lags by a few seconds, so
    this is what the spending cap leans on.
    """
    for event in reversed(transcript().events):
        if event.event == 'model':
            response = event.call.response if event.call else None
            usage = (response or {}).get('usage') or {}
            return usage.get('cost')
    return None


# --- Tools ---------------------------------------------------------------

@tool
def render(run_dir: str, vision: bool):
    """Host-side renderer for a mesh that lives in the sandbox.

    The mesh is copied out of the sandbox and drawn on the host, so every
    model sees the same renderer. The docstring of `execute` below is the
    tool description the model reads.
    """
    folder = from_root(run_dir) / 'renders'
    count = 0

    async def execute(path: str):
        """Inspect an STL file from the sandbox.

        Returns the mesh's measurements and, when images are available,
        one picture with four labelled views: bow and port side, stern
        and starboard side, port side, and top.

        Args:
            path: Absolute path of the STL file inside the sandbox, for
                example /home/agent/out/benchy.stl.
        """
        nonlocal count
        count += 1
        folder.mkdir(parents=True, exist_ok=True)
        mesh_file = folder / f'render_{count:02d}.stl'
        image_file = folder / f'render_{count:02d}.png'
        try:
            data = await sandbox().read_file(path, text=False)
        except Exception as error:
            raise ToolError(f"Could not read {path}: {error}") from error
        mesh_file.write_bytes(data)

        code, out, err = await run_module(
            'benchy_bench.rendering',
            [str(mesh_file), str(image_file)],
            timeout=180
        )
        mesh_file.unlink(missing_ok=True)
        if code != 0:
            reason = (err.strip().splitlines() or ["unknown error"])[-1]
            raise ToolError(f"Could not render {path}: {reason}")

        facts = f"Measurements of {path}: {out.strip().splitlines()[-1]}"
        if not vision:
            return facts
        encoded = base64.b64encode(image_file.read_bytes()).decode()
        return [
            ContentText(text=facts),
            ContentImage(image=f'data:image/png;base64,{encoded}')
        ]

    return execute


@tool
def submit():
    """The tool a model calls to end its episode.

    The docstring of `execute` below is the tool description the model
    reads.
    """

    async def execute() -> str:
        """Finish the task.

        Call this once the final benchy.stl and its source are saved in
        /home/agent/out/. Nothing can be changed afterwards.
        """
        return "Submission recorded."

    return execute


# --- Scorer --------------------------------------------------------------

@scorer(metrics=[mean()])
def benchy_index(run_dir: str):
    """Pull the deliverables out of the sandbox and score the mesh.

    Scoring runs on the host, in a fresh process, after the episode has
    ended. An episode that leaves no mesh, or one that cannot be read,
    scores 0.
    """

    async def score(state: TaskState, target: Target) -> Score:
        """Copy out the delivered files, then score and render the mesh."""
        folder = from_root(run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        files = await collect_outputs(folder)
        mesh_file = folder / 'out' / 'benchy.stl'
        if not mesh_file.exists():
            return Score(
                value=0.0,
                explanation=f"No mesh was left at {MESH_PATH}.",
                metadata={'valid': False, 'files': files}
            )

        score_file = folder / 'score.json'
        code, out, err = await run_module(
            'benchy_bench.scoring',
            [str(mesh_file), '--out', str(score_file)],
            timeout=SCORING_TIMEOUT
        )
        if code != 0 or not score_file.exists():
            return Score(
                value=0.0,
                explanation=f"Scoring failed: {err.strip()[-400:]}",
                metadata={'valid': False, 'files': files}
            )
        result = json.loads(score_file.read_text())
        await asyncio.to_thread(render_final, mesh_file, folder)
        return Score(
            value=result['index'],
            explanation=out.strip().splitlines()[-1],
            metadata={
                'valid': result['valid'],
                'components': result.get('components'),
                'problems': result.get('problems'),
                'turned': not result['orientation']['as_specified'],
                'index_as_submitted': (
                    result['orientation']['index_as_submitted']
                ),
                'scorer_version': result.get('scorer_version'),
                'best_fit_index': result.get('best_fit', {}).get('index'),
                'files': files
            }
        )

    return score


async def collect_outputs(folder: Path) -> list[str]:
    """Copy the files in the sandbox's out/ folder to the run folder."""
    target = folder / 'out'
    target.mkdir(parents=True, exist_ok=True)
    listing = await sandbox().exec(
        ['bash', '-c', f'find {OUT_DIR} -maxdepth 1 -type f -size -200M'],
        timeout=60
    )
    saved = []
    for line in listing.stdout.splitlines():
        name = Path(line.strip()).name
        if not name:
            continue
        try:
            data = await sandbox().read_file(line.strip(), text=False)
        except Exception:
            continue
        (target / name).write_bytes(data)
        saved.append(name)
    return sorted(saved)


def render_final(mesh_file: Path, folder: Path) -> None:
    """Keep a picture of what was scored; never fail the score over it."""
    subprocess.run(
        [
            sys.executable,
            '-m',
            'benchy_bench.rendering',
            str(mesh_file),
            str(folder / 'submission.png')
        ],
        cwd=ROOT,
        capture_output=True,
        timeout=300
    )


async def run_module(
    module: str,
    arguments: list[str],
    timeout: int
) -> tuple[int, str, str]:
    """Run one of this package's modules in a fresh host process."""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        '-m',
        module,
        *arguments,
        cwd=ROOT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        return 1, '', f"timed out after {timeout} seconds"
    return process.returncode, out.decode(), err.decode()
