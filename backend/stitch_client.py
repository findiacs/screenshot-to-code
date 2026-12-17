# pyright: reportUnknownVariableType=false
"""Google Stitch client.

Google Stitch exposes a remote MCP server (JSON-RPC 2.0 over HTTPS).  This
module wraps the V1 tools the agent needs plus the REST endpoint Stitch uses
for image uploads (``screens:batchCreate``), which has no MCP tool equivalent.

Reference material:
- https://github.com/google-labs-code/stitch-skills (stitch-design skills)
- https://github.com/google-labs-code/stitch-sdk
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Optional

import httpx

from config import STITCH_MCP_URL

STITCH_RESEARCH_TOOL_TIMEOUT = 60.0
# Screen generation is a long-running operation (often 40-120 s).  Never retry
# a timed-out generation: the screen may still appear in the project.
STITCH_GENERATION_TIMEOUT = 600.0
# Creating a project design system from DESIGN.md is quick but involves two
# server-side processing steps.
STITCH_DESIGN_SYSTEM_TIMEOUT = 180.0

_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SCREEN_NAME_RE = re.compile(r"^projects/([^/]+)/screens/([^/]+)$")


class StitchError(Exception):
    """Raised when Stitch returns an error or an unusable response."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def api_base_url_from_mcp_url(mcp_url: str) -> str:
    """Return the Stitch REST base URL for an MCP endpoint URL."""
    base = mcp_url.strip().rstrip("/")
    for suffix in ("/mcp/v2", "/mcp/v1", "/mcp"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def _normalize_project_id(project_id: str) -> str:
    normalized = project_id.strip().removeprefix("projects/")
    if not _PROJECT_ID_RE.fullmatch(normalized):
        raise StitchError(f"Invalid Stitch project id: {project_id!r}")
    return normalized


def _content_text(result: dict[str, Any]) -> str:
    texts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return "\n".join(texts)


def _extract_tool_payload(result: dict[str, Any]) -> dict[str, Any]:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    text = _content_text(result)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def _describe_http_error(status_code: int, body: str) -> str:
    detail = ""
    try:
        parsed = json.loads(body) if body else None
        if isinstance(parsed, dict):
            error = parsed.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif isinstance(error, str):
                detail = error
    except ValueError:
        detail = body.strip()[:300]

    if status_code in (401, 403):
        hint = (
            "Check that STITCH_API_KEY is a valid Stitch API key from "
            "stitch.withgoogle.com (Settings → API Keys) and that it owns the project."
        )
        message = f"Google Stitch rejected the request (HTTP {status_code}). {hint}"
    else:
        message = f"Google Stitch request failed (HTTP {status_code})."
    if detail:
        message = f"{message} {detail}"
    return message


def _parse_rpc_response(response: httpx.Response, request_id: int) -> dict[str, Any]:
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        for raw_line in response.text.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data:
                continue
            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("id") == request_id:
                return message
        raise StitchError("Google Stitch returned an empty event stream response.")
    try:
        message = response.json()
    except ValueError as exc:
        raise StitchError(
            f"Google Stitch returned invalid JSON (HTTP {response.status_code}).",
            status_code=response.status_code,
        ) from exc
    if not isinstance(message, dict):
        raise StitchError("Google Stitch returned an unexpected response.")
    return message


def extract_screens(generation: dict[str, Any]) -> list[dict[str, Any]]:
    """Return screens from a generate/edit response."""
    components = generation.get("outputComponents")
    if not isinstance(components, list):
        components = generation.get("output_components")
    screens: list[dict[str, Any]] = []
    if not isinstance(components, list):
        return screens
    for component in components:
        if not isinstance(component, dict):
            continue
        design = component.get("design")
        if not isinstance(design, dict):
            continue
        for screen in design.get("screens") or []:
            if isinstance(screen, dict):
                screens.append(screen)
    return screens


def extract_response_text(generation: dict[str, Any]) -> str:
    """Return the text components (summary, clarification question) of a response."""
    components = generation.get("outputComponents")
    if not isinstance(components, list):
        components = generation.get("output_components")
    if not isinstance(components, list):
        return ""
    texts: list[str] = []
    for component in components:
        if isinstance(component, dict):
            text = component.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return "\n".join(texts)


def screen_resource_name(screen: dict[str, Any]) -> Optional[str]:
    name = screen.get("name")
    return name if isinstance(name, str) and name else None


def split_screen_resource_name(screen_name: str) -> tuple[str, str]:
    """Split ``projects/{project}/screens/{screen}`` into its ids."""
    match = _SCREEN_NAME_RE.match(screen_name)
    if not match:
        raise StitchError(f"Unexpected Stitch screen name: {screen_name!r}")
    return match.group(1), match.group(2)


def screen_html_file_name(screen: dict[str, Any]) -> Optional[str]:
    html_code = screen.get("htmlCode")
    if not isinstance(html_code, dict):
        html_code = screen.get("html_code")
    if isinstance(html_code, dict):
        name = html_code.get("name")
        if isinstance(name, str) and name:
            return name
    return None


class StitchClient:
    """Minimal async client for the Google Stitch MCP server and upload REST API."""

    def __init__(
        self,
        api_key: str,
        mcp_url: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        if not api_key:
            raise StitchError("Google Stitch API key is missing.")
        self._api_key = api_key
        self._mcp_url = (mcp_url or STITCH_MCP_URL).strip()
        self._api_base = api_base_url_from_mcp_url(self._mcp_url)
        self._http_client = http_client
        self._owns_client = http_client is None
        self._request_id = 0

    def _client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            timeout = httpx.Timeout(STITCH_GENERATION_TIMEOUT, connect=10.0)
            self._http_client = httpx.AsyncClient(timeout=timeout)
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None and self._owns_client:
            await self._http_client.aclose()

    def _mcp_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-Goog-Api-Key": self._api_key,
        }

    async def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        self._request_id += 1
        request_id = self._request_id
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
        client = self._client()
        try:
            response = await client.post(
                self._mcp_url,
                json=payload,
                headers=self._mcp_headers(),
                timeout=httpx.Timeout(timeout or STITCH_GENERATION_TIMEOUT, connect=10.0),
            )
        except httpx.TimeoutException as exc:
            raise StitchError(
                f"Google Stitch timed out while running {name}. It may still finish in "
                "your Stitch project; check stitch.withgoogle.com before retrying."
            ) from exc
        except httpx.HTTPError as exc:
            raise StitchError(f"Could not reach Google Stitch: {exc}") from exc

        if response.status_code >= 400:
            raise StitchError(
                _describe_http_error(response.status_code, response.text),
                status_code=response.status_code,
            )

        message = _parse_rpc_response(response, request_id)
        error = message.get("error")
        if error is not None:
            if isinstance(error, dict):
                detail = str(error.get("message") or error)
            else:
                detail = str(error)
            raise StitchError(f"Google Stitch error: {detail}")

        result = message.get("result")
        if not isinstance(result, dict):
            raise StitchError("Google Stitch returned an unexpected result.")
        if result.get("isError"):
            detail = _content_text(result)
            raise StitchError(
                f"Google Stitch tool {name} failed: {detail or 'unknown error'}"
            )
        return _extract_tool_payload(result)

    async def create_project(self, title: str) -> str:
        payload = await self.call_tool(
            "create_project", {"title": title}, timeout=STITCH_RESEARCH_TOOL_TIMEOUT
        )
        name = payload.get("name")
        if not isinstance(name, str) or not name.startswith("projects/"):
            raise StitchError("Google Stitch did not return a project id.")
        return _normalize_project_id(name)

    async def generate_screen_from_text(
        self,
        project_id: str,
        prompt: str,
        *,
        device_type: Optional[str] = None,
        model_id: Optional[str] = None,
        design_system: Optional[str] = None,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "projectId": _normalize_project_id(project_id),
            "prompt": prompt,
        }
        if device_type:
            arguments["deviceType"] = device_type
        if model_id:
            arguments["modelId"] = model_id
        if design_system:
            arguments["designSystem"] = design_system
        return await self.call_tool(
            "generate_screen_from_text", arguments, timeout=STITCH_GENERATION_TIMEOUT
        )

    async def edit_screens(
        self,
        project_id: str,
        screen_ids: list[str],
        prompt: str,
        *,
        device_type: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not screen_ids:
            raise StitchError("At least one Stitch screen id is required.")
        arguments: dict[str, Any] = {
            "projectId": _normalize_project_id(project_id),
            "selectedScreenIds": list(screen_ids),
            "prompt": prompt,
        }
        if device_type:
            arguments["deviceType"] = device_type
        if model_id:
            arguments["modelId"] = model_id
        return await self.call_tool(
            "edit_screens", arguments, timeout=STITCH_GENERATION_TIMEOUT
        )

    async def create_design_system_from_design_md(
        self,
        project_id: str,
        design_md: str,
        *,
        device_type: Optional[str] = None,
    ) -> str:
        """Upload DESIGN.md to a project and create a Stitch design system.

        Returns the bare asset id (``assets/{id}`` without the prefix).
        """
        if not design_md.strip():
            raise StitchError("The design system markdown is empty.")
        project = _normalize_project_id(project_id)
        encoded = base64.b64encode(design_md.encode("utf-8")).decode("ascii")
        uploaded = await self.call_tool(
            "upload_design_md",
            {"projectId": project, "designMdBase64": encoded},
            timeout=STITCH_DESIGN_SYSTEM_TIMEOUT,
        )
        instance_id = uploaded.get("id")
        source_screen = uploaded.get("sourceScreen")
        if (
            not isinstance(instance_id, str)
            or not instance_id
            or not isinstance(source_screen, str)
            or not source_screen
        ):
            raise StitchError(
                "Google Stitch did not return the uploaded DESIGN.md screen."
            )
        arguments: dict[str, Any] = {
            "projectId": project,
            "selectedScreenInstance": {
                "id": instance_id,
                "sourceScreen": source_screen,
            },
        }
        if device_type:
            arguments["deviceType"] = device_type
        payload = await self.call_tool(
            "create_design_system_from_design_md",
            arguments,
            timeout=STITCH_DESIGN_SYSTEM_TIMEOUT,
        )
        asset_id = payload.get("assetId")
        if not isinstance(asset_id, str) or not asset_id:
            name = payload.get("name")
            asset_id = name if isinstance(name, str) else None
        if not isinstance(asset_id, str) or not asset_id:
            raise StitchError("Google Stitch did not return a design system id.")
        return asset_id.removeprefix("assets/")

    async def apply_design_system(
        self,
        project_id: str,
        screen_name: str,
        asset_id: str,
    ) -> dict[str, Any]:
        """Apply a design system to an existing Stitch screen."""
        project = _normalize_project_id(project_id)
        _, screen_id = split_screen_resource_name(screen_name)
        bare_asset = asset_id.removeprefix("assets/")
        if not bare_asset:
            raise StitchError("Google Stitch design system id is missing.")
        arguments: dict[str, Any] = {
            "projectId": project,
            # Only id and sourceScreen are allowed here; position/dimension
            # fields make Stitch reject the request.
            "selectedScreenInstances": [
                {"id": screen_id, "sourceScreen": screen_name}
            ],
            "assetId": bare_asset,
        }
        return await self.call_tool(
            "apply_design_system", arguments, timeout=STITCH_GENERATION_TIMEOUT
        )

    async def list_screens(self, project_id: str) -> list[dict[str, Any]]:
        payload = await self.call_tool(
            "list_screens",
            {"projectId": _normalize_project_id(project_id)},
            timeout=STITCH_RESEARCH_TOOL_TIMEOUT,
        )
        screens = payload.get("screens")
        if isinstance(screens, list):
            return [screen for screen in screens if isinstance(screen, dict)]
        return []

    async def get_screen(self, screen_name: str) -> dict[str, Any]:
        return await self.call_tool(
            "get_screen",
            {"name": screen_name},
            timeout=STITCH_RESEARCH_TOOL_TIMEOUT,
        )

    async def download_file(self, name: str) -> dict[str, Any]:
        return await self.call_tool(
            "download_file", {"name": name}, timeout=STITCH_RESEARCH_TOOL_TIMEOUT
        )

    async def download_html(self, file_name: str) -> str:
        payload = await self.download_file(file_name)
        html = payload.get("html")
        if not isinstance(html, str) or not html.strip():
            raise StitchError("Google Stitch returned no HTML for the screen.")
        return html

    async def upload_screen_image(
        self,
        project_id: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        title: Optional[str] = None,
    ) -> dict[str, Any]:
        """Upload an image to a Stitch project via REST ``screens:batchCreate``.

        Returns the created screen dict (with its resource ``name``).  The
        upload has no MCP tool equivalent: Stitch's agent needs the image in
        the project before ``edit_screens`` can recreate it.
        """
        if not image_bytes:
            raise StitchError("Cannot upload an empty image to Google Stitch.")
        project = _normalize_project_id(project_id)
        url = f"{self._api_base}/v1/projects/{project}/screens:batchCreate"
        screen: dict[str, Any] = {
            "screenshot": {
                "fileContentBase64": base64.b64encode(image_bytes).decode("ascii"),
                "mimeType": mime_type,
            },
            "screenType": "IMAGE",
            "isCreatedByClient": True,
        }
        if title:
            screen["title"] = title
        body = {
            "parent": f"projects/{project}",
            "requests": [{"screen": screen}],
            "createScreenInstances": True,
        }
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self._api_key,
        }
        try:
            response = await self._client().post(
                url,
                json=body,
                headers=headers,
                timeout=httpx.Timeout(STITCH_RESEARCH_TOOL_TIMEOUT, connect=10.0),
            )
        except httpx.HTTPError as exc:
            raise StitchError(
                f"Could not upload the screenshot to Google Stitch: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise StitchError(
                _describe_http_error(response.status_code, response.text),
                status_code=response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise StitchError(
                "Google Stitch returned invalid JSON for the image upload."
            ) from exc
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or not results:
            raise StitchError("Google Stitch did not return the uploaded screen.")
        first = results[0]
        uploaded = first.get("screen") if isinstance(first, dict) else None
        if not isinstance(uploaded, dict):
            raise StitchError("Google Stitch returned an unexpected upload response.")
        name = uploaded.get("name")
        if not isinstance(name, str) or not name:
            raise StitchError("Google Stitch did not return the uploaded screen id.")
        return uploaded

    async def delete_project(self, project_id: str) -> None:
        await self.call_tool(
            "delete_project",
            {"name": f"projects/{_normalize_project_id(project_id)}"},
            timeout=STITCH_RESEARCH_TOOL_TIMEOUT,
        )
