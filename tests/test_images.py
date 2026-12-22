"""Unit tests for image generation, reference-image editing, and MCP image tools."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx

from cliproxy_mcp.client import CLIProxyClient, CLIProxyConfig

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
TINY_PNG_B64 = base64.b64encode(TINY_PNG).decode("ascii")


async def test_client_generate_image_b64() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/images/generations"
        body = json.loads(request.content)
        assert body["model"] == "gpt-image-2.6"
        assert body["size"] == "1024x1024"
        assert body["quality"] == "medium"
        assert body["background"] == "transparent"
        return httpx.Response(
            200,
            json={
                "model": "gpt-image-2.6",
                "output_format": "png",
                "size": "1024x1024",
                "quality": "medium",
                "background": "transparent",
                "data": [{"b64_json": TINY_PNG_B64, "generation_id": "gen_1"}],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.generate_image(
        "A blue star icon",
        model="gpt-image-2.6",
        size="1024x1024",
        quality="medium",
        background="transparent",
    )
    assert resp.model == "gpt-image-2.6"
    assert len(resp.images) == 1
    assert resp.images[0].data == TINY_PNG
    assert resp.images[0].mime_type == "image/png"


async def test_client_edit_image_with_fallback() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.url.path == "/v1/images/edits"
        body_bytes = request.content
        if attempts == 1:
            assert b'name="image[]"' in body_bytes
            return httpx.Response(400, text="Unexpected field image[]")
        assert b'name="image"' in body_bytes
        return httpx.Response(
            200,
            json={
                "model": "gpt-image-2.6",
                "output_format": "png",
                "data": [{"b64_json": TINY_PNG_B64}],
            },
        )

    client = CLIProxyClient(
        CLIProxyConfig(base_url="http://localhost:8317/v1", api_key="k"),
        transport=httpx.MockTransport(handler),
    )

    resp = await client.edit_image(
        "Make it gold",
        [("ref.png", TINY_PNG, "image/png")],
        model="gpt-image-2.6",
        input_fidelity="high",
    )
    assert attempts == 2
    assert len(resp.images) == 1
    assert resp.images[0].data == TINY_PNG


async def test_save_register_and_app_read_image(tmp_path: Path) -> None:
    from cliproxy_mcp.client import GeneratedImage, ImageGenerationResponse
    from cliproxy_mcp.server import APP_URI, _save_and_register_images, app_read_image, mcp

    img_resp = ImageGenerationResponse(
        model="gpt-image-2.6",
        images=[GeneratedImage(data=TINY_PNG, mime_type="image/png")],
        output_format="png",
        size="1024x1024",
        quality="low",
    )
    out_file = tmp_path / "sample.png"
    saved = _save_and_register_images(img_resp, prompt="test", output_path=str(out_file), elapsed=1.5)
    assert len(saved) == 1
    assert out_file.is_file()
    assert out_file.read_bytes() == TINY_PNG

    read_res = await app_read_image(saved[0]["image_id"])
    assert read_res.structured_content is not None
    assert read_res.structured_content["data_url"].startswith("data:image/png;base64,")

    tools = {t.name: t for t in await mcp.list_tools()}
    assert {
        "generate_image",
        "edit_image",
        "app_generate_image",
        "app_edit_image",
        "app_read_image",
    } <= set(tools)
    assert tools["generate_image"].meta["ui"]["resourceUri"] == APP_URI
    assert tools["edit_image"].meta["ui"]["resourceUri"] == APP_URI
    assert tools["app_generate_image"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_edit_image"].meta["ui"]["visibility"] == ["app"]
    assert tools["app_read_image"].meta["ui"]["visibility"] == ["app"]
