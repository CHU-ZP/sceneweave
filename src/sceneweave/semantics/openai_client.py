"""Minimal multimodal chat client."""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .text import normalize_label


class OpenAIChatClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str,
        timeout_seconds: float,
        strict_schema: bool,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self.strict_schema = strict_schema

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def complete(
        self,
        *,
        task: str,
        prompt: str,
        schema: dict[str, Any],
        images: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_uri(image), "detail": "low"},
            }
            for image in images or []
        )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Output JSON matching the schema."},
                {"role": "user", "content": content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": normalize_label(task, "sceneweave")[:64],
                    "strict": self.strict_schema,
                    "schema": schema,
                },
            },
        }
        request = Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"VLM connection failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError("VLM returned invalid JSON") from exc
        return _message_object(payload)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.api_key_env) if self.api_key_env else None
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers


def _image_data_uri(frame: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _message_object(payload: Any) -> dict[str, Any]:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("VLM response has no message content") from exc
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict)
        )
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(content).strip())
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("VLM message is not valid JSON") from exc
    if not isinstance(result, dict):
        raise RuntimeError("VLM message must contain a JSON object")
    return result
