from llm import Llm

# Video variants always use Gemini.
VIDEO_VARIANT_MODELS = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GEMINI_3_1_PRO_PREVIEW_HIGH,
)

# All API keys available.

# Image (Create)

ALL_KEYS_MODELS_DEFAULT = (
    Llm.CLAUDE_OPUS_5_5_MEDIUM,
    Llm.GEMINI_3_FLASH_PREVIEW_HIGH,
    Llm.CLAUDE_OPUS_5_5_XHIGH,
    Llm.GPT_6_1_SOL_HIGH,
)

# Text (Create)

# Refreshed 2026-07-27 from the "Text evals v1" session (8 briefs x 7
# models): sol high and opus 5 high replace gpt-5.5 high and opus 4.8 high
# at similar cost/latency; 3-flash minimal keeps the fast slot (48s median,
# $0.05/brief) and 3.1-pro low stays for now.
ALL_KEYS_MODELS_TEXT_CREATE = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GPT_5_6_SOL_HIGH,
    Llm.CLAUDE_OPUS_5_HIGH,
    Llm.GEMINI_3_1_PRO_PREVIEW_LOW,
)

# Image + Text (Update)

ALL_KEYS_MODELS_UPDATE = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GPT_6_1_SOL_LOW,
)

# Key subset fallbacks.
GEMINI_ANTHROPIC_MODELS = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GEMINI_3_1_PRO_PREVIEW_LOW,
    Llm.CLAUDE_OPUS_4_8_MEDIUM,
    Llm.GEMINI_3_FLASH_PREVIEW_HIGH,
    Llm.GEMINI_3_1_PRO_PREVIEW_HIGH,
)
GEMINI_OPENAI_MODELS = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GEMINI_3_1_PRO_PREVIEW_LOW,
    Llm.GPT_5_5_HIGH,
    Llm.GPT_5_5_LOW,
)
OPENAI_ANTHROPIC_MODELS = (
    Llm.CLAUDE_OPUS_4_8_MEDIUM,
    Llm.GPT_5_5_HIGH,
    Llm.GPT_5_5_LOW,
)
GEMINI_ONLY_MODELS = (
    Llm.GEMINI_3_FLASH_PREVIEW_MINIMAL,
    Llm.GEMINI_3_1_PRO_PREVIEW_LOW,
    Llm.GEMINI_3_FLASH_PREVIEW_HIGH,
    Llm.GEMINI_3_1_PRO_PREVIEW_HIGH,
)
ANTHROPIC_ONLY_MODELS = (
    Llm.CLAUDE_OPUS_4_8_MEDIUM,
    Llm.CLAUDE_SONNET_4_6,
)
OPENAI_ONLY_MODELS = (
    Llm.GPT_5_5_HIGH,
    Llm.GPT_5_5_LOW,
)
# Stitch is billed through the user's Google Stitch account, not per token.
STITCH_ONLY_MODELS = (
    Llm.STITCH_GEMINI_3_8_FLASH,
    Llm.STITCH_GEMINI_3_5_FLASH_LITE,
)

# Stitch returns standalone HTML + Tailwind pages, so it only satisfies the
# html_tailwind stack contract.
STITCH_SUPPORTED_STACKS = ("html_tailwind",)


def is_stitch_only_provider(
    openai_api_key: str | None,
    anthropic_api_key: str | None,
    gemini_api_key: str | None,
    stitch_api_key: str | None,
) -> bool:
    """True when Google Stitch is the only generation provider available."""
    return bool(stitch_api_key) and not (
        openai_api_key or anthropic_api_key or gemini_api_key
    )
