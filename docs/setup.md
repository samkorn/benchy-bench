# Setting up

This is the long version of the README's quickstart: what each account
is for, what to click, and what to do when a step fails.

benchy-bench has been run on macOS with Modal sandboxes. Linux should
work the same way. Windows is untested; use WSL.

## What you need

| Thing | Why | Cost |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Installs Python 3.12 and every dependency | Free |
| An [OpenRouter](https://openrouter.ai/) account | One key that reaches every model | Pay as you go |
| A [Modal](https://modal.com/) account | Hosts the sandboxes the models work in | Free plan is enough to start |

You do not need Docker, a GPU, or accounts with the individual labs.

## 1. Install the code

Install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository:

```bash
git clone https://github.com/samkorn/benchy-bench.git
```

Move into it:

```bash
cd benchy-bench
```

Create the environment. Everything goes into a `.venv` folder inside the
repository; nothing is installed globally:

```bash
uv sync
```

Check that the command is there:

```bash
uv run benchy-bench --help
```

Every command in this guide starts with `uv run`, which runs it inside
that environment. You never need to activate anything.

## 2. OpenRouter

OpenRouter is a single API in front of many model providers. One key
reaches every model in the lineup, and OpenRouter bills you for what
each request cost.

1. Sign up at <https://openrouter.ai/>.
2. Add credit at <https://openrouter.ai/settings/credits>. Five dollars
   is plenty for the smoke test and a few cheap models. The first full
   edition (17 models, one run each) cost $35.
3. Create a key at <https://openrouter.ai/settings/keys>. Give it a
   **credit limit**. benchy-bench treats that limit as its budget: it
   refuses to start a run with less than $0.50 left and stops the sweep
   when the limit is reached.
4. Use the key for benchy-bench only while a sweep is running. The cost
   of each run is measured as the change in the key's usage, so other
   traffic on the same key would be counted against whichever model was
   running.

Put the key in a `.env` file. Start from the example:

```bash
cp .env.example .env
```

Then open `.env` in any editor and paste your key after
`OPENROUTER_API_KEY=`, with no quotes or spaces. `.env` is listed in
`.gitignore`, so it will not be committed.

Check that every model in the lineup can be reached. This sends each one
a single tiny request through the provider it is pinned to:

```bash
uv run benchy-bench preflight
```

Each line should say `ok  tool call: True`.

### If a model fails preflight

- **"No endpoints found" or a 404.** The model id or the provider tag in
  `lineup.toml` is wrong or out of date. Open the model's page on
  OpenRouter, check the id, and look at its list of providers.
- **A message about data policy or privacy.** Your OpenRouter privacy
  settings exclude that provider (for example, providers that may train
  on prompts). Either change the setting at
  <https://openrouter.ai/settings/privacy>, or pin the model to a
  different provider in `lineup.toml`. Pinning a different provider is
  a change to the lineup, so note it when you report results.
- **A 402 or "insufficient credits".** The key's limit or your account's
  credit has run out. Raising one does not raise the other.
- **`tool call: False`.** The model answered without calling the tool.
  It may not support tool calling through that provider, in which case
  it cannot do the task.

## 3. Modal

Each run happens inside a sandbox: a small Linux container with the CAD
tools installed and its network switched off. Modal runs those
containers in the cloud, so you need nothing installed locally.

1. Sign up at <https://modal.com/>. The free plan includes monthly
   credit; a run uses a 2-CPU, 4 GB sandbox for under an hour.
2. Link this machine to your account. The command opens a browser
   window and saves a token in `~/.modal.toml`:

```bash
uv run modal setup
```

Check the sandbox. This builds the image from `sandbox/Dockerfile`
(a few minutes the first time, cached afterwards), starts one sandbox,
builds a small part with build123d, CadQuery and OpenSCAD inside it,
and confirms that it cannot reach the internet:

```bash
uv run benchy-bench check-sandbox
```

The last line should be `Sandbox check passed.` No model is called and
no OpenRouter credit is used.

### If the sandbox check fails

- **Authentication errors.** Run `uv run modal setup` again.
- **The image build fails on `check_tools.py`.** A package in the
  sandbox is broken. This is the check doing its job: see
  "Changing the sandbox" in [CONTRIBUTING.md](../CONTRIBUTING.md).
- **An error naming an "image builder version".** benchy-bench sets
  `MODAL_IMAGE_BUILDER_VERSION=2025.06` because the sandbox plug-in
  needs an older Modal client. If you have set that variable yourself,
  unset it.
- **`Network from inside the sandbox: reachable`.** Do not run the
  benchmark. A model with internet access could download the answer.

### Looking at and stopping sandboxes

Sandboxes are stopped when a run ends. If a sweep is killed abruptly,
one can be left running. List what is running:

```bash
uv run modal container list
```

Stop a leftover one by the id shown in that list:

```bash
uv run modal container stop <container-id>
```

## 4. Smoke test

Run one cheap model at low effort through the whole pipeline:

```bash
uv run benchy-bench run --smoke
```

It takes a few minutes and a few cents. When it finishes you should
have `results/smoke/leaderboard.md` and, under
`runs/smoke/smoke-claude-haiku-5.5/run-01/`, a mesh in `out/`, a
picture of it in `submission.png` and a transcript in `logs/`.

## 5. A real sweep

Pick a name for the edition (a date works well) and how many runs each
model gets:

```bash
uv run benchy-bench run --edition 2026-12 --repeats 3
```

Things to know before starting:

- **Order.** Models run one at a time, in passes: every model once,
  then every model again. If you stop early you still have whole
  passes.
- **Resuming.** Run the same command again. Runs that have a score are
  skipped; runs that errored are tried again.
- **Budget.** Each run is capped at 30 turns, 150 minutes and $10 of
  inference. The worst case for a sweep is $10 × models × repeats; the
  first edition averaged about $2 per run.
- **Time.** The first edition took seven and a half hours for 17 runs.
- **Keep the machine awake.** The harness runs on your machine even
  though the sandboxes are remote. `scripts/start_sweep.sh` starts the
  sweep in a detached `tmux` session and, on macOS, stops the machine
  idling to sleep:

```bash
scripts/start_sweep.sh 2026-12 --repeats 3
```

Watch it:

```bash
tmux attach -t benchy-bench
```

Detach again with Ctrl-b then d. The sweep keeps running.

## Using Docker instead of Modal

The task uses a standard compose file, so Inspect's built-in Docker
sandbox can run it on your own machine:

```bash
uv run benchy-bench check-sandbox --sandbox docker
```

```bash
uv run benchy-bench run --smoke --sandbox docker
```

This path has not been tested: every run so far used Modal. If you try
it, run `check-sandbox` first and confirm it reports the network as
blocked.

## Running on a server with no display

Scoring needs no display. Rendering (the `render` tool, `gallery`,
`heatmap`) draws off-screen with VTK, which on a Linux machine with no
display may need a virtual one. If rendering fails there, try running
the command under `xvfb-run`. This has not been tested.
