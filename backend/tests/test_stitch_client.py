# pyright: reportUnknownVariableType=false
import base64
import json

import httpx
import pytest

from stitch_client import (
    StitchClient,
    StitchError,
    api_base_url_from_mcp_url,
    extract_response_text,
    extract_screens,
    screen_html_file_name,
    split_screen_resource_name,
)


def _make_client(handler) -> StitchClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    return StitchClient(
        api_key="test-stitch-key",
        mcp_url="https://stitch.googleapis.com/mcp",
        http_client=http_client,
    )


def _rpc_result(result: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={"jsonrpc": "2.0", "id": 1, "result": result},
        headers={"content-type": "application/json"},
    )


def test_api_base_url_strips_mcp_suffixes() -> None:
    assert (
        api_base_url_from_mcp_url("https://stitch.googleapis.com/mcp")
        == "https://stitch.googleapis.com"
    )
    assert (
        api_base_url_from_mcp_url("https://stitch.googleapis.com/mcp/v1/")
        == "https://stitch.googleapis.com"
    )
    assert (
        api_base_url_from_mcp_url("https://stitch.googleapis.com/mcp/v2")
        == "https://stitch.googleapis.com"
    )
    assert (
        api_base_url_from_mcp_url("https://stitch.googleapis.com")
        == "https://stitch.googleapis.com"
    )


@pytest.mark.asyncio
async def test_call_tool_sends_api_key_and_returns_structured_content() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return _rpc_result({"structuredContent": {"ok": True}, "content": []})

    client = _make_client(handler)
    payload = await client.call_tool("create_project", {"title": "Demo"})

    assert payload == {"ok": True}
    assert seen["url"] == "https://stitch.googleapis.com/mcp"
    assert seen["api_key"] == "test-stitch-key"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["method"] == "tools/call"
    assert body["params"] == {"name": "create_project", "arguments": {"title": "Demo"}}


@pytest.mark.asyncio
async def test_call_tool_parses_json_text_content_when_no_structured_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc_result(
            {
                "content": [
                    {"type": "text", "text": json.dumps({"screens": [{"name": "s"}]})}
                ]
            }
        )

    client = _make_client(handler)
    payload = await client.call_tool("list_screens", {"projectId": "123"})

    assert payload == {"screens": [{"name": "s"}]}


@pytest.mark.asyncio
async def test_call_tool_parses_sse_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"structuredContent": {"name": "projects/42"}},
        }
        body = f"event: message\ndata: {json.dumps(message)}\n\n"
        return httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )

    client = _make_client(handler)
    payload = await client.call_tool("create_project", {"title": "Demo"})

    assert payload == {"name": "projects/42"}


@pytest.mark.asyncio
async def test_call_tool_raises_on_tool_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc_result(
            {
                "isError": True,
                "content": [{"type": "text", "text": "Request contains an invalid argument."}],
            }
        )

    client = _make_client(handler)
    with pytest.raises(StitchError, match="invalid argument"):
        await client.call_tool("generate_screen_from_text", {"projectId": "1", "prompt": "x"})


@pytest.mark.asyncio
async def test_call_tool_raises_on_jsonrpc_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "boom"}},
        )

    client = _make_client(handler)
    with pytest.raises(StitchError, match="boom"):
        await client.call_tool("list_projects", {})


@pytest.mark.asyncio
async def test_call_tool_maps_http_401_to_actionable_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "API key not valid"}},
        )

    client = _make_client(handler)
    with pytest.raises(StitchError, match="HTTP 401") as exc_info:
        await client.call_tool("list_projects", {})
    assert "STITCH_API_KEY" in str(exc_info.value)
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_create_project_returns_bare_project_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc_result(
            {"structuredContent": {"name": "projects/123456", "title": "Demo"}}
        )

    client = _make_client(handler)
    assert await client.create_project("Demo") == "123456"


@pytest.mark.asyncio
async def test_upload_screen_image_posts_batch_create_payload() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "screen": {
                            "name": "projects/123/screens/uploaded-screen",
                            "screenType": "IMAGE",
                        }
                    }
                ]
            },
        )

    client = _make_client(handler)
    image = b"\x89PNG\r\n\x1a\nfake-image"
    screen = await client.upload_screen_image("123", image, "image/png", title="Shot")

    assert screen["name"] == "projects/123/screens/uploaded-screen"
    assert (
        seen["url"]
        == "https://stitch.googleapis.com/v1/projects/123/screens:batchCreate"
    )
    assert seen["api_key"] == "test-stitch-key"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["parent"] == "projects/123"
    assert body["createScreenInstances"] is True
    request_screen = body["requests"][0]["screen"]
    assert request_screen["screenType"] == "IMAGE"
    assert request_screen["isCreatedByClient"] is True
    assert request_screen["title"] == "Shot"
    assert request_screen["screenshot"]["mimeType"] == "image/png"
    assert request_screen["screenshot"]["fileContentBase64"] == base64.b64encode(
        image
    ).decode("ascii")


@pytest.mark.asyncio
async def test_upload_screen_image_rejects_invalid_project_id() -> None:
    client = _make_client(lambda request: httpx.Response(500))
    with pytest.raises(StitchError, match="Invalid Stitch project id"):
        await client.upload_screen_image("../escape", b"data")


@pytest.mark.asyncio
async def test_generate_screen_from_text_passes_optional_parameters() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content)["params"]["arguments"])
        return _rpc_result({"structuredContent": {"outputComponents": []}})

    client = _make_client(handler)
    await client.generate_screen_from_text(
        "123",
        "A dashboard",
        device_type="MOBILE",
        model_id="GEMINI_3_8_FLASH",
        design_system="assets/1",
    )

    assert captured == {
        "projectId": "123",
        "prompt": "A dashboard",
        "deviceType": "MOBILE",
        "modelId": "GEMINI_3_8_FLASH",
        "designSystem": "assets/1",
    }


@pytest.mark.asyncio
async def test_download_html_returns_html_and_rejects_empty() -> None:
    payloads = [{"html": "<!DOCTYPE html><html></html>"}, {}]

    def handler(request: httpx.Request) -> httpx.Response:
        return _rpc_result({"structuredContent": payloads.pop(0)})

    client = _make_client(handler)
    assert await client.download_html("projects/1/files/2") == "<!DOCTYPE html><html></html>"
    with pytest.raises(StitchError, match="no HTML"):
        await client.download_html("projects/1/files/2")


def test_extract_screens_and_text_from_generation_response() -> None:
    response = {
        "outputComponents": [
            {
                "design": {
                    "screens": [
                        {
                            "name": "projects/1/screens/2",
                            "htmlCode": {"name": "projects/1/files/3"},
                        }
                    ]
                }
            },
            {"text": "Created the screen."},
        ]
    }
    screens = extract_screens(response)
    assert len(screens) == 1
    assert screen_html_file_name(screens[0]) == "projects/1/files/3"
    assert extract_response_text(response) == "Created the screen."


def test_split_screen_resource_name() -> None:
    assert split_screen_resource_name("projects/123/screens/abc") == ("123", "abc")
    with pytest.raises(StitchError):
        split_screen_resource_name("not-a-screen")


@pytest.mark.asyncio
async def test_create_design_system_from_design_md_uploads_then_creates() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        params = body["params"]
        calls.append(params)
        name = params["name"]
        if name == "upload_design_md":
            return _rpc_result(
                {
                    "structuredContent": {
                        "id": "inst-1",
                        "sourceScreen": "projects/123/screens/inst-1",
                    }
                }
            )
        if name == "create_design_system_from_design_md":
            return _rpc_result({"structuredContent": {"assetId": "asset-abc"}})
        raise AssertionError(name)

    client = _make_client(handler)
    asset_id = await client.create_design_system_from_design_md(
        "123", "# Design System\nUse teal.", device_type="DESKTOP"
    )

    assert asset_id == "asset-abc"
    assert calls[0]["name"] == "upload_design_md"
    upload_args = calls[0]["arguments"]
    assert isinstance(upload_args, dict)
    assert upload_args["projectId"] == "123"
    assert base64.b64decode(upload_args["designMdBase64"]).decode() == (
        "# Design System\nUse teal."
    )
    assert calls[1]["name"] == "create_design_system_from_design_md"
    assert calls[1]["arguments"] == {
        "projectId": "123",
        "selectedScreenInstance": {
            "id": "inst-1",
            "sourceScreen": "projects/123/screens/inst-1",
        },
        "deviceType": "DESKTOP",
    }


@pytest.mark.asyncio
async def test_create_design_system_rejects_empty_markdown() -> None:
    client = _make_client(lambda request: httpx.Response(500))
    with pytest.raises(StitchError, match="empty"):
        await client.create_design_system_from_design_md("123", "   ")


@pytest.mark.asyncio
async def test_apply_design_system_uses_screen_id_and_bare_asset_id() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        captured["name"] = params["name"]
        captured["arguments"] = params["arguments"]
        return _rpc_result({"structuredContent": {"outputComponents": []}})

    client = _make_client(handler)
    await client.apply_design_system(
        "123", "projects/123/screens/screen-9", "assets/asset-abc"
    )

    assert captured["name"] == "apply_design_system"
    assert captured["arguments"] == {
        "projectId": "123",
        "selectedScreenInstances": [
            {"id": "screen-9", "sourceScreen": "projects/123/screens/screen-9"}
        ],
        "assetId": "asset-abc",
    }
