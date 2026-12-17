# pyright: reportUnknownVariableType=false
import base64
import io
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from agent.providers.stitch import (
    StitchProviderSession,
    extract_stitch_screen_marker,
    inject_stitch_screen_meta,
)
from llm import Llm
from stitch_client import StitchError


def _generation_response(
    project_id: str,
    screen_id: str,
    html_file_name: str,
    text: str = "Created the screen.",
) -> dict[str, Any]:
    return {
        "outputComponents": [
            {
                "design": {
                    "screens": [
                        {
                            "name": f"projects/{project_id}/screens/{screen_id}",
                            "htmlCode": {"name": html_file_name},
                        }
                    ]
                }
            },
            {"text": text},
        ]
    }


class FakeStitchClient:
    def __init__(self) -> None:
        self.create_project = AsyncMock(return_value="111")
        self.upload_screen_image = AsyncMock(
            return_value={"name": "projects/111/screens/uploaded"}
        )
        self.generate_screen_from_text = AsyncMock(
            return_value=_generation_response("111", "222", "projects/111/files/333")
        )
        self.edit_screens = AsyncMock(
            return_value=_generation_response("111", "222", "projects/111/files/333")
        )
        self.get_screen = AsyncMock(
            side_effect=lambda name: {"name": name}
        )
        self.download_html = AsyncMock(
            return_value="<!DOCTYPE html><html><head><title>Page</title></head><body>Hello</body></html>"
        )
        self.create_design_system_from_design_md = AsyncMock(return_value="asset123")
        self.apply_design_system = AsyncMock(
            return_value=_generation_response("111", "222", "projects/111/files/333")
        )
        self.close = AsyncMock()


def _text_create_messages() -> list[Any]:
    return [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": (
                "Generate UI for a pricing page.\n"
                "Selected stack: html_tailwind.\n\n"
                "# Instructions\n"
                "- Make sure to make it look modern and sleek.\n"
                "Image generation is enabled for this request. Use generate_images for missing assets when needed."
            ),
        },
    ]


def _old_page_html() -> str:
    return (
        '<!DOCTYPE html><html><head>'
        '<meta name="stitch-screen" content="projects/111/screens/222">'
        "</head><body>old</body></html>"
    )


def _snapshot_update_messages(html: str, change_request: str) -> list[Any]:
    return [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": (
                'You are editing an existing file.\n\n'
                f'<current_file path="index.html">\n{html}\n</current_file>\n\n'
                f"<change_request>\n{change_request}\n</change_request>"
            ),
        },
    ]


def test_inject_and_extract_stitch_screen_marker() -> None:
    html = "<!DOCTYPE html><html><head><title>x</title></head><body></body></html>"
    marked = inject_stitch_screen_meta(html, "111", "222")

    assert (
        '<meta name="stitch-screen" content="projects/111/screens/222">' in marked
    )
    assert extract_stitch_screen_marker(marked) == ("111", "222")

    remarked = inject_stitch_screen_meta(marked, "333", "444")
    assert remarked.count("stitch-screen") == 1
    assert extract_stitch_screen_marker(remarked) == ("333", "444")


@pytest.mark.asyncio
async def test_text_create_sends_cleaned_prompt_and_returns_create_file() -> None:
    client = FakeStitchClient()
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=_text_create_messages(),
        client=client,  # type: ignore[arg-type]
    )
    events: list[Any] = []

    async def on_event(event: Any) -> None:
        events.append(event)

    turn = await session.stream_turn(on_event)

    assert client.create_project.await_args is not None
    assert client.create_project.await_args.args == ("Screenshot to Code",)
    assert client.generate_screen_from_text.await_args is not None
    generate_args, generate_kwargs = client.generate_screen_from_text.await_args
    assert generate_args[0] == "111"
    assert "Generate UI for a pricing page." in generate_args[1]
    assert "generate_images" not in generate_args[1]
    assert generate_kwargs["device_type"] == "DESKTOP"
    assert generate_kwargs["model_id"] == "GEMINI_3_8_FLASH"
    assert client.download_html.await_args is not None
    assert client.download_html.await_args.args == ("projects/111/files/333",)

    assert len(turn.tool_calls) == 1
    tool_call = turn.tool_calls[0]
    assert tool_call.name == "create_file"
    assert tool_call.arguments["path"] == "index.html"
    content = tool_call.arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "222")
    assert content.startswith("<!DOCTYPE html>")
    assert any(event.type == "thinking_delta" for event in events)

    final_turn = await session.stream_turn(on_event)
    assert final_turn.tool_calls == []
    assert final_turn.assistant_text == "Created the screen."

    await session.close()
    client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_image_create_uploads_screenshot_and_edits_the_uploaded_screen() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (40, 80), "white").save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    messages: list[Any] = [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                {
                    "type": "text",
                    "text": (
                        "Generate code for a web page that looks exactly like the provided screenshot(s).\n\n"
                        "Selected stack: html_tailwind.\n\n"
                        "## Replication instructions\n"
                        "- Use extract_assets to extract images.\n\n"
                        "Additional instructions: Make the header dark."
                    ),
                },
            ],
        },
    ]
    client = FakeStitchClient()
    client.edit_screens = AsyncMock(
        return_value=_generation_response(
            "111", "recreated", "projects/111/files/999"
        )
    )
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_5_FLASH_LITE,
        prompt_messages=messages,
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    upload_args = client.upload_screen_image.await_args
    assert upload_args is not None
    assert upload_args.args[0] == "111"
    assert upload_args.args[1].startswith(b"\x89PNG")
    assert upload_args.kwargs["title"] == "Uploaded screenshot"

    assert client.edit_screens.await_args is not None
    edit_args, edit_kwargs = client.edit_screens.await_args
    assert edit_args[0] == "111"
    assert edit_args[1] == ["uploaded"]
    assert "Recreate this screenshot" in edit_args[2]
    assert "Make the header dark." in edit_args[2]
    assert edit_kwargs["device_type"] == "MOBILE"
    assert edit_kwargs["model_id"] == "GEMINI_3_5_FLASH_LITE"

    content = turn.tool_calls[0].arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "recreated")


@pytest.mark.asyncio
async def test_update_with_marker_edits_the_existing_stitch_screen() -> None:
    client = FakeStitchClient()
    client.edit_screens = AsyncMock(
        return_value=_generation_response(
            "111", "333", "projects/111/files/444", "Updated the button."
        )
    )
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=_snapshot_update_messages(_old_page_html(), "Make the button blue"),
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    client.create_project.assert_not_awaited()
    assert client.edit_screens.await_args is not None
    edit_args, edit_kwargs = client.edit_screens.await_args
    assert edit_args[0] == "111"
    assert edit_args[1] == ["222"]
    assert edit_args[2] == "Make the button blue"
    assert edit_kwargs["model_id"] == "GEMINI_3_8_FLASH"
    client.get_screen.assert_awaited_once_with("projects/111/screens/333")

    content = turn.tool_calls[0].arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "333")


@pytest.mark.asyncio
async def test_update_without_stitch_marker_raises_a_clear_error() -> None:
    client = FakeStitchClient()
    html = "<!DOCTYPE html><html><head></head><body>from another model</body></html>"
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=_snapshot_update_messages(html, "Make the button blue"),
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    with pytest.raises(StitchError, match="can only refine"):
        await session.stream_turn(on_event)
    client.edit_screens.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_retries_once_when_the_edited_screen_is_not_readable() -> None:
    client = FakeStitchClient()
    client.edit_screens = AsyncMock(
        side_effect=[
            _generation_response("111", "333", "projects/111/files/444"),
            _generation_response("111", "555", "projects/111/files/666"),
        ]
    )
    client.get_screen = AsyncMock(
        side_effect=[StitchError("not found"), {"name": "projects/111/screens/555"}]
    )
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=_snapshot_update_messages(_old_page_html(), "Make it dark"),
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    assert client.edit_screens.await_count == 2
    content = turn.tool_calls[0].arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "555")


@pytest.mark.asyncio
async def test_text_create_with_design_system_uses_a_native_stitch_design_system() -> None:
    messages: list[Any] = [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": (
                "Generate UI for a pricing page.\n"
                "Selected stack: html_tailwind.\n\n"
                "<design_system>\n# DS\nUse teal accents.\n</design_system>\n\n"
                "# Instructions\n- Make sure it looks modern and sleek."
            ),
        },
    ]
    client = FakeStitchClient()
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=messages,
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    assert client.create_design_system_from_design_md.await_args is not None
    ds_args, ds_kwargs = client.create_design_system_from_design_md.await_args
    assert ds_args[0] == "111"
    assert "Use teal accents." in ds_args[1]
    assert ds_kwargs["device_type"] == "DESKTOP"
    assert client.generate_screen_from_text.await_args is not None
    gen_args, gen_kwargs = client.generate_screen_from_text.await_args
    assert "Use teal accents." not in gen_args[1]
    assert gen_kwargs["design_system"] == "assets/asset123"
    client.apply_design_system.assert_not_awaited()
    assert len(turn.tool_calls) == 1


@pytest.mark.asyncio
async def test_image_create_with_design_system_applies_it_to_the_generated_screen() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    messages: list[Any] = [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                {
                    "type": "text",
                    "text": (
                        "Generate code for a web page that looks exactly like the provided screenshot(s).\n\n"
                        "Selected stack: html_tailwind.\n\n"
                        "<design_system>\n# DS\nUse teal accents.\n</design_system>"
                    ),
                },
            ],
        },
    ]
    client = FakeStitchClient()
    client.edit_screens = AsyncMock(
        return_value=_generation_response("111", "222", "projects/111/files/333")
    )
    client.apply_design_system = AsyncMock(
        return_value=_generation_response(
            "111", "888", "projects/111/files/777", "Applied the design system."
        )
    )
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=messages,
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    assert client.apply_design_system.await_args is not None
    assert client.apply_design_system.await_args.args == (
        "111",
        "projects/111/screens/222",
        "asset123",
    )
    assert client.download_html.await_args is not None
    assert client.download_html.await_args.args == ("projects/111/files/777",)
    content = turn.tool_calls[0].arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "888")


@pytest.mark.asyncio
async def test_update_with_design_system_creates_and_applies_it() -> None:
    client = FakeStitchClient()
    client.edit_screens = AsyncMock(
        return_value=_generation_response("111", "333", "projects/111/files/444")
    )
    client.apply_design_system = AsyncMock(
        return_value=_generation_response("111", "777", "projects/111/files/888")
    )
    messages: list[Any] = [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": (
                'You are editing an existing file.\n\n'
                f'<current_file path="index.html">\n{_old_page_html()}\n</current_file>\n\n'
                "<design_system>\n# DS\nUse teal accents.\n</design_system>\n\n"
                "<change_request>\nMake the button blue\n</change_request>"
            ),
        },
    ]
    session = StitchProviderSession(
        api_key="key",
        model=Llm.STITCH_GEMINI_3_8_FLASH,
        prompt_messages=messages,
        client=client,  # type: ignore[arg-type]
    )

    async def on_event(event: Any) -> None:
        return None

    turn = await session.stream_turn(on_event)

    assert client.create_design_system_from_design_md.await_args is not None
    assert client.create_design_system_from_design_md.await_args.args[0] == "111"
    assert client.edit_screens.await_args is not None
    assert client.edit_screens.await_args.args[2] == "Make the button blue"
    assert client.apply_design_system.await_args is not None
    assert client.apply_design_system.await_args.args == (
        "111",
        "projects/111/screens/333",
        "asset123",
    )
    content = turn.tool_calls[0].arguments["content"]
    assert extract_stitch_screen_marker(content) == ("111", "777")
