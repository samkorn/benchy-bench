"""The models under test, in the order they run.

Each entry pins one OpenRouter provider (the lab's own endpoint where it
has one) with fallbacks off, and names the highest reasoning effort that
OpenRouter lists for the model. Catalogue read on 2026-11-30.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    slug: str
    label: str
    model: str
    provider: str
    effort: str
    vision: bool = True
    max_output: int = 128_000
    note: str = ''


LINEUP = (
    Entry('claude-fable-5.2', 'Claude Fable 5.2',
          'anthropic/claude-fable-5.2', 'anthropic', 'max'),
    Entry('gpt-6.2-astra', 'GPT-6.2 Astra',
          'openai/gpt-6.2-astra', 'openai', 'max'),
    Entry('gemini-4-neon', 'Gemini 4 Neon',
          'google/gemini-4-neon', 'google-vertex/global', 'xhigh'),
    Entry('muse-wonder', 'Muse Wonder',
          'meta/muse-wonder', 'meta', 'max',
          note="Most capable Muse model listed"),
    Entry('grok-4.7', 'Grok 4.7',
          'x-ai/grok-4.7', 'xai', 'xhigh'),
    Entry('kimi-k3.1-pro', 'Kimi K3.1 Pro',
          'moonshotai/kimi-k3.1-pro', 'moonshotai/mxfp4', 'max'),
    Entry('deepseek-v4-pro', 'DeepSeek V4 Pro (0813)',
          'deepseek/deepseek-v4-pro-0813', 'together', 'max',
          vision=False,
          note="Text-only model: no rendered images; served by Together"),
    Entry('glm-5.3', 'GLM 5.3',
          'z-ai/glm-5.3', 'z-ai/fp8', 'max',
          vision=False, note="Text-only model: no rendered images"),
    Entry('inkling-2-small', 'Inkling 2 Small',
          'thinkingmachines/inkling-2-small', 'fireworks', 'max',
          note="Largest Inkling 2 listed; no first-party endpoint"),
    Entry('gemini-4-carbon', 'Gemini 4 Carbon',
          'google/gemini-4-carbon', 'google-vertex/global', 'high',
          note="Highest effort offered is high"),
    Entry('claude-opus-5.5', 'Claude Opus 5.5',
          'anthropic/claude-opus-5.5', 'anthropic', 'max'),
    Entry('gpt-6.2-sol', 'GPT-6.2 Sol',
          'openai/gpt-6.2-sol', 'openai', 'max'),
    Entry('gemini-4-hydrogen', 'Gemini 4 Hydrogen',
          'google/gemini-4-hydrogen', 'google-vertex/global', 'xhigh'),
    Entry('claude-sonnet-5.5', 'Claude Sonnet 5.5',
          'anthropic/claude-sonnet-5.5', 'anthropic', 'max'),
    Entry('gpt-6-luna', 'GPT-6 Luna',
          'openai/gpt-6-luna', 'openai', 'max',
          note="No GPT-6.2 Luna exists; this is the newest Luna"),
    Entry('claude-haiku-5.5', 'Claude Haiku 5.5',
          'anthropic/claude-haiku-5.5', 'anthropic', 'max'),
    Entry('gpt-6.1-terra', 'GPT-6.1 Terra',
          'openai/gpt-6.1-terra', 'openai', 'max',
          note="No GPT-6.2 Terra exists; this is the newest Terra")
)

# Cheap model used only to shake down the harness; never on the board.
SMOKE = Entry('smoke-claude-haiku-5.5', 'Claude Haiku 5.5 (smoke test)',
              'anthropic/claude-haiku-5.5', 'anthropic', 'low')
