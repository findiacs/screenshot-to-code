# pyright: reportUnknownVariableType=false
"""Google Stitch provider session.

Stitch is a UI design agent reached through its remote MCP server.  It does
not stream token deltas: one call returns a finished HTML screen.  The session
therefore runs a single generation call and hands the HTML to the agent loop as
a ``create_file`` tool call so the normal preview, recording and persistence
paths apply.

The generated page carries a ``stitch-screen`` meta tag with its Stitch screen
resource name.  Update requests read that marker back and call ``edit_screens``
on the same screen, which creates a new screen in the same project.
"""

from __future__ import annotations

import base64
import io
import re
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from openai.types.chat import ChatCompletionMessageParam

from agent.providers.base import (
    EventSink,
    ExecutedToolCall,
    ProviderSession,
    ProviderTurn,
    StreamEvent,
)
from agent.tools import ToolCall
from fs_logging.agent_runs import AgentRunRecorder
from llm import Llm, get_stitch_model_id
from stitch_client import (
    StitchClient,
    StitchError,
    extract_response_text,
    extract_screens,
    screen_html_file_name,
    screen_resource_name,
    split_screen_resource_name,
)

STITCH_SCREEN_META_NAME = "stitch-screen"

_SCREEN_REF_RE = re.compile(r"^projects/([^/]+)/screens/([^/]+)$")
_SCREEN_META_RE = re.compile(
    r'<meta\s+name=["\']'
    + STITCH_SCREEN_META_NAME
    + r'["\']\s+content=["\']([^"\']+)["\']\s*/?>',
    re.IGNORECASE,
)
_DESIGN_SYSTEM_RE = re.compile(
    r"<design_system>\s*(.*?)\s*</design_system>", re.DOTALL | re.IGNORECASE
)
_CURRENT_FILE_RE = re.compile(
    r"<current_file[^>]*>\s*(.*?)\s*</current_file>", re.DOTALL | re.IGNORECASE
)
_FILE_BLOCK_RE = re.compile(
    r'<file\s+path="[^"]*"[^>]*>\s*(.*?)\s*</file>', re.DOTALL | re.IGNORECASE
)
_CHANGE_REQUEST_RE = re.compile(
    r"<change_request>\s*(.*?)\s*</change_request>", re.DOTALL | re.IGNORECASE
)
_ADDITIONAL_INSTRUCTIONS_RE = re.compile(
    r"Additional instructions:\s*(.+)$", re.DOTALL | re.IGNORECASE
)
_DATA_URL_RE = re.compile(
    r"^data:(image/[A-Za-z0-9.+-]+);base64,(.*)$", re.DOTALL
)

_IMAGE_RECREATE_PROMPT = (
    "Recreate this screenshot as a complete, self-contained web page. "
    "Match the layout, spacing, colors, typography and visible text exactly. "
    "Ignore any device frame or browser chrome in the image. "
    "Use semantic HTML and CSS."
)
# Lines the screenshot-to-code prompt adds for its own tool-calling agent are
# meaningless (or misleading) to Stitch, which has no such tools.
_TOOL_ONLY_LINE_TOKENS = (
    "generate_images",
    "extract_assets",
    "edit_images",
    "remove_backgrounds",
    "screenshot_preview",
    "retrieve_option",
    "create_file",
    "edit_file",
)


def extract_stitch_screen_marker(html: str) -> Optional[tuple[str, str]]:
    """Return ``(project_id, screen_id)`` from the page's Stitch marker."""
    match = _SCREEN_META_RE.search(html)
    if not match:
        return None
    screen = _SCREEN_REF_RE.match(match.group(1).strip())
    if not screen:
        return None
    return screen.group(1), screen.group(2)


def inject_stitch_screen_meta(html: str, project_id: str, screen_id: str) -> str:
    """Write the Stitch screen reference into the page ``<head>``."""
    meta = (
        f'<meta name="{STITCH_SCREEN_META_NAME}" '
        f'content="projects/{project_id}/screens/{screen_id}">'
    )
    html = _SCREEN_META_RE.sub("", html)
    match = re.search(r"<head\b[^>]*>", html, re.IGNORECASE)
    if match:
        index = match.end()
        return html[:index] + "\n" + meta + html[index:]
    match = re.search(r"<html\b[^>]*>", html, re.IGNORECASE)
    if match:
        index = match.end()
        return html[:index] + "\n" + meta + html[index:]
    return meta + "\n" + html


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _content_images(content: Any) -> list[str]:
    images: list[str] = []
    if not isinstance(content, list):
        return images
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else None
        if isinstance(url, str) and url:
            images.append(url)
    return images


def _message_entries(
    messages: list[ChatCompletionMessageParam],
) -> list[tuple[str, str, list[str]]]:
    entries: list[tuple[str, str, list[str]]] = []
    for raw_message in messages:
        message: Any = raw_message
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content", "")
        entries.append(
            (
                role if isinstance(role, str) else "",
                _content_text(content),
                _content_images(content),
            )
        )
    return entries


def _find_previous_html(texts: list[str]) -> Optional[str]:
    previous: Optional[str] = None
    for text in texts:
        match = _CURRENT_FILE_RE.search(text)
        if match:
            previous = match.group(1).strip()
            continue
        matches = list(_FILE_BLOCK_RE.finditer(text))
        if matches:
            previous = matches[-1].group(1).strip()
            continue
        if previous is None and "<!doctype html" in text.lower():
            previous = text.strip()
    return previous


def _extract_design_system(texts: list[str]) -> Optional[str]:
    for text in texts:
        match = _DESIGN_SYSTEM_RE.search(text)
        if match:
            value = match.group(1).strip()
            if value:
                return value
    return None


def _last_user_text(entries: list[tuple[str, str, list[str]]]) -> str:
    for role, text, _ in reversed(entries):
        if role == "user" and text.strip():
            return text
    return ""


def _last_user_images(entries: list[tuple[str, str, list[str]]]) -> list[str]:
    for role, _, images in reversed(entries):
        if role == "user" and images:
            return images
    return []


def _clean_user_prompt(text: str) -> str:
    stripped = _DESIGN_SYSTEM_RE.sub("", text)
    kept = [
        line
        for line in stripped.splitlines()
        if not any(token in line for token in _TOOL_ONLY_LINE_TOKENS)
    ]
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_change_request(text: str) -> str:
    match = _CHANGE_REQUEST_RE.search(text)
    if match:
        return match.group(1).strip()
    return _clean_user_prompt(text)


def _extract_additional_instructions(text: str) -> str:
    match = _ADDITIONAL_INSTRUCTIONS_RE.search(text)
    if not match:
        return ""
    return _clean_user_prompt(match.group(1))


def _append_design_system(prompt: str, design_system: Optional[str]) -> str:
    if not design_system:
        return prompt
    # Stitch project design systems are not wired up yet, so hand the selected
    # DESIGN.md to the generation prompt directly.
    return f"{prompt}\n\nDesign system to follow:\n{design_system}"


def _device_type_from_prompt(prompt: str) -> str:
    if re.search(r"\b(mobile|smartphone|phone|ios|android)\b", prompt, re.IGNORECASE):
        return "MOBILE"
    return "DESKTOP"


def _device_type_for_image(image_bytes: bytes) -> str:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
    except Exception:
        return "DESKTOP"
    return "MOBILE" if height > width else "DESKTOP"


def _decode_image_data_url(url: str) -> tuple[bytes, str]:
    match = _DATA_URL_RE.match(url.strip())
    if not match:
        raise StitchError(
            "Google Stitch needs a base64 image attachment; this image URL is not supported."
        )
    try:
        data = base64.b64decode(match.group(2))
    except Exception as exc:
        raise StitchError("The attached screenshot could not be decoded.") from exc
    if not data:
        raise StitchError("The attached screenshot is empty.")
    return data, match.group(1).lower()


@dataclass
class _ScreenRef:
    project_id: str
    screen_id: str


@dataclass
class _PreparedRequest:
    prompt: str
    device_type: str
    edit_screen: Optional[_ScreenRef] = None
    image_bytes: Optional[bytes] = None
    image_mime_type: str = "image/png"
    design_md: Optional[str] = None


class StitchProviderSession(ProviderSession):
    def __init__(
        self,
        api_key: str,
        model: Llm,
        prompt_messages: list[ChatCompletionMessageParam],
        *,
        client: Optional[StitchClient] = None,
        recorder: Optional[AgentRunRecorder] = None,
        project_title: str = "Screenshot to Code",
    ) -> None:
        self._model = model
        self._model_id = get_stitch_model_id(model)
        self._messages = prompt_messages
        self._recorder = recorder
        self._project_title = project_title
        self._client = client if client is not None else StitchClient(api_key)
        self._owns_client = client is None
        self._generated = False
        self._final_text = ""

    async def stream_turn(self, on_event: EventSink) -> ProviderTurn:
        if self._generated:
            return ProviderTurn(assistant_text=self._final_text, tool_calls=[])

        prepared = self._prepare_request()
        if self._recorder is not None:
            self._recorder.record_llm_request(
                "stitch",
                self._model.value,
                {
                    "model": self._model.value,
                    "modelId": self._model_id,
                    "prompt": prepared.prompt,
                    "deviceType": prepared.device_type,
                    "mode": "edit" if prepared.edit_screen else "create",
                },
            )

        html, screen, response = await self._generate_screen(prepared, on_event)
        html = inject_stitch_screen_meta(html, screen.project_id, screen.screen_id)
        tool_call = ToolCall(
            id=f"stitch-{uuid.uuid4().hex[:8]}",
            name="create_file",
            arguments={"path": "index.html", "content": html},
        )
        self._generated = True
        self._final_text = (
            extract_response_text(response).strip() or "Generated with Google Stitch."
        )

        if self._recorder is not None:
            self._recorder.record_llm_response("", [tool_call], None)

        return ProviderTurn(assistant_text="", tool_calls=[tool_call])

    def _prepare_request(self) -> _PreparedRequest:
        entries = _message_entries(self._messages)
        texts = [text for _, text, _ in entries if text]
        design_system = _extract_design_system(texts)
        previous_html = _find_previous_html(texts)

        if previous_html is not None:
            screen_ref = extract_stitch_screen_marker(previous_html)
            if screen_ref is None:
                raise StitchError(
                    "Google Stitch can only refine screens it generated itself "
                    "(no Stitch screen reference was found in this page). "
                    "Generate a new screen with Stitch instead."
                )
            change_request = _extract_change_request(_last_user_text(entries))
            return _PreparedRequest(
                prompt=change_request,
                device_type=_device_type_from_prompt(change_request),
                edit_screen=_ScreenRef(screen_ref[0], screen_ref[1]),
                design_md=design_system,
            )

        images = _last_user_images(entries)
        last_user = _last_user_text(entries)
        if images:
            image_bytes, mime_type = _decode_image_data_url(images[0])
            prompt = _IMAGE_RECREATE_PROMPT
            additional = _extract_additional_instructions(last_user)
            if additional:
                prompt = f"{prompt}\n\nAdditional instructions: {additional}"
            return _PreparedRequest(
                prompt=prompt,
                device_type=_device_type_for_image(image_bytes),
                image_bytes=image_bytes,
                image_mime_type=mime_type,
                design_md=design_system,
            )

        prompt = _clean_user_prompt(last_user)
        if not prompt.strip():
            raise StitchError("Google Stitch needs a text prompt or a screenshot.")
        return _PreparedRequest(
            prompt=prompt,
            device_type=_device_type_from_prompt(prompt),
            design_md=design_system,
        )

    async def _generate_screen(
        self, prepared: _PreparedRequest, on_event: EventSink
    ) -> tuple[str, _ScreenRef, dict[str, Any]]:
        client = self._client
        design_asset_id: Optional[str] = None
        design_applied_by_generation = False

        if prepared.edit_screen is not None:
            project_id = prepared.edit_screen.project_id
            await on_event(
                StreamEvent(
                    type="thinking_delta",
                    text="Applying the change in Google Stitch (this can take a minute)…",
                )
            )
            response = await self._edit_with_verification(prepared)
            if prepared.design_md:
                design_asset_id = await self._create_design_system(
                    project_id, prepared, on_event
                )
        else:
            await on_event(
                StreamEvent(
                    type="thinking_delta", text="Creating a Google Stitch project…"
                )
            )
            project_id = await client.create_project(self._project_title)
            if prepared.design_md:
                design_asset_id = await self._create_design_system(
                    project_id, prepared, on_event
                )
            if prepared.image_bytes is not None:
                await on_event(
                    StreamEvent(
                        type="thinking_delta",
                        text="Uploading the screenshot to Google Stitch…",
                    )
                )
                uploaded = await client.upload_screen_image(
                    project_id,
                    prepared.image_bytes,
                    prepared.image_mime_type,
                    title="Uploaded screenshot",
                )
                uploaded_name = screen_resource_name(uploaded)
                if uploaded_name is None:
                    raise StitchError(
                        "Google Stitch did not return the uploaded screen id."
                    )
                _, uploaded_screen_id = split_screen_resource_name(uploaded_name)
                await on_event(
                    StreamEvent(
                        type="thinking_delta",
                        text="Recreating the screenshot with Google Stitch (this can take a minute)…",
                    )
                )
                response = await client.edit_screens(
                    project_id,
                    [uploaded_screen_id],
                    prepared.prompt,
                    device_type=prepared.device_type,
                    model_id=self._model_id,
                )
            else:
                await on_event(
                    StreamEvent(
                        type="thinking_delta",
                        text="Generating the screen with Google Stitch (this can take a minute)…",
                    )
                )
                response = await client.generate_screen_from_text(
                    project_id,
                    prepared.prompt,
                    device_type=prepared.device_type,
                    model_id=self._model_id,
                    design_system=(
                        f"assets/{design_asset_id}" if design_asset_id else None
                    ),
                )
                design_applied_by_generation = design_asset_id is not None

        screens = extract_screens(response)
        first_screen_name = screen_resource_name(screens[0]) if screens else None
        if (
            design_asset_id
            and not design_applied_by_generation
            and first_screen_name is not None
        ):
            # generate_screen_from_text accepts a designSystem directly, but
            # edit_screens / image flows do not, so apply it to the screen
            # afterwards (the official V1 "apply design system" step).
            await on_event(
                StreamEvent(
                    type="thinking_delta",
                    text="Applying the Google Stitch design system…",
                )
            )
            applied = await client.apply_design_system(
                project_id, first_screen_name, design_asset_id
            )
            if extract_screens(applied):
                response = applied
                screens = extract_screens(response)

        if not screens:
            detail = extract_response_text(response).strip()
            if detail:
                raise StitchError(f"Google Stitch did not generate a screen: {detail[:500]}")
            raise StitchError("Google Stitch did not generate a screen.")
        screen = screens[0]
        screen_name = screen_resource_name(screen)
        if screen_name is None:
            raise StitchError("Google Stitch did not return a screen id.")
        screen_project_id, screen_id = split_screen_resource_name(screen_name)
        html_file = screen_html_file_name(screen)
        if html_file is None:
            raise StitchError("Google Stitch did not return an HTML file for the screen.")
        await on_event(
            StreamEvent(
                type="thinking_delta",
                text="Downloading the generated HTML from Google Stitch…",
            )
        )
        html = await client.download_html(html_file)
        return html, _ScreenRef(screen_project_id, screen_id), response

    async def _create_design_system(
        self, project_id: str, prepared: _PreparedRequest, on_event: EventSink
    ) -> str:
        assert prepared.design_md is not None
        await on_event(
            StreamEvent(
                type="thinking_delta",
                text="Creating a Google Stitch design system from the selected design system…",
            )
        )
        return await self._client.create_design_system_from_design_md(
            project_id,
            prepared.design_md,
            device_type=prepared.device_type,
        )

    async def _edit_with_verification(
        self, prepared: _PreparedRequest
    ) -> dict[str, Any]:
        assert prepared.edit_screen is not None
        edit = prepared.edit_screen
        response = await self._client.edit_screens(
            edit.project_id,
            [edit.screen_id],
            prepared.prompt,
            device_type=prepared.device_type,
            model_id=self._model_id,
        )
        # edit_screens has been observed to report success without persisting
        # (google-labs-code/stitch-sdk#361).  Verify the returned screen can be
        # read back and retry the edit once if it cannot.
        screens = extract_screens(response)
        if screens:
            name = screen_resource_name(screens[0])
            if name is not None and not await self._screen_is_readable(name):
                response = await self._client.edit_screens(
                    edit.project_id,
                    [edit.screen_id],
                    prepared.prompt,
                    device_type=prepared.device_type,
                    model_id=self._model_id,
                )
        return response

    async def _screen_is_readable(self, screen_name: str) -> bool:
        try:
            payload = await self._client.get_screen(screen_name)
        except StitchError:
            return False
        return payload.get("name") == screen_name

    async def append_tool_results(
        self,
        turn: ProviderTurn,
        executed_tool_calls: list[ExecutedToolCall],
    ) -> None:
        return None

    def total_cost_usd(self) -> Optional[float]:
        # Stitch usage is billed by Google outside this app's price table.
        return None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()
