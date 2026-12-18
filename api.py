"""Shared OpenAI-compatible transport for chat, vision and embeddings."""

import base64
import io
import math
import os
from urllib.parse import urlsplit

import requests
from PIL import Image


class APIResponseError(Exception):
    """The endpoint returned an invalid response."""


def encode_vlm_image(image):
    if isinstance(image, bytes):
        return image
    buffer = io.BytesIO()
    picture = Image.fromarray(image)
    picture.thumbnail((640, 640))
    picture.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


ROLES = ("planner", "guard", "temporal", "embedding", "judge")


class ModelClient:
    def __init__(self, base_url, api_key, models, *, reasoning_effort="", forward_reasoning_effort=""):
        self.base_url = base_url.strip().rstrip("/")
        self._api_key = api_key.strip()
        self.models = {role: models.get(role, "").strip() for role in ROLES}
        self.reasoning_effort = reasoning_effort
        self.forward_reasoning_effort = forward_reasoning_effort
        self._embeddings = {}

    @classmethod
    def from_env(cls):
        return cls(
            os.getenv("BASE_URL", ""),
            os.getenv("API_KEY", ""),
            {role: os.getenv(role.upper() + "_MODEL", "") for role in ROLES},
            reasoning_effort=os.getenv("REASONING_EFFORT", ""),
            forward_reasoning_effort=os.getenv("FORWARD_REASONING_EFFORT", ""),
        )

    def validate(self, *roles):
        missing = [role.upper() + "_MODEL" for role in roles if not self.models[role]]
        if not self._api_key:
            missing.append("API_KEY")
        elif not self._api_key.isascii() or not self._api_key.isprintable() or " " in self._api_key:
            raise ValueError("Check API_KEY formatting")
        if not self.base_url:
            missing.append("BASE_URL")
        if missing:
            raise ValueError("Set " + ", ".join(missing))
        try:
            url = urlsplit(self.base_url)
            local = url.hostname in ("localhost", "127.0.0.1", "::1")
            if (
                not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or (url.scheme != "https" and not (url.scheme == "http" and local))
            ):
                raise ValueError
            _ = url.port
        except ValueError:
            raise ValueError(
                "Use an HTTPS BASE_URL or a local HTTP endpoint without credentials or query parameters"
            ) from None

    def _request(self, role, endpoint, payload):
        self.validate(role)
        response = requests.post(
            f"{self.base_url}/{endpoint}",
            json=dict(payload, model=self.models[role]),
            headers={"Authorization": "Bearer " + self._api_key},
            allow_redirects=False,
            timeout=(10, 150),
        )
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise APIResponseError(f"{role} returned HTTP {response.status_code}")
        try:
            data = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise APIResponseError(f"Invalid {role} response") from exc
        if not isinstance(data, dict) or data.get("error"):
            raise APIResponseError(f"Invalid {role} response")
        return data

    def chat(
        self,
        role,
        prompt,
        system=None,
        *,
        image=None,
        temperature=1.0,
        max_tokens=4096,
    ):
        messages = [{"role": "system", "content": system}] if system else []
        content = prompt
        if image is not None:
            encoded = base64.b64encode(encode_vlm_image(image)).decode("ascii")
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        messages.append({"role": "user", "content": content})
        payload = dict(messages=messages, temperature=temperature, max_tokens=max_tokens)
        effort = self.forward_reasoning_effort if role == "guard" else self.reasoning_effort
        if effort:
            payload["reasoning_effort"] = effort
        data = self._request(role, "chat/completions", payload)
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise APIResponseError(f"{role} exceeded its output limit")
            content = choice["message"]["content"]
        except (LookupError, TypeError, AttributeError) as exc:
            raise APIResponseError(f"Missing {role} message") from exc
        if not isinstance(content, str) or not content.strip():
            raise APIResponseError(f"Empty {role} message")
        return content

    def embed(self, texts):
        """Reuse vectors for repeated text during this run."""

        def valid(vector):
            return (
                isinstance(vector, list)
                and bool(vector)
                and all(type(n) in (int, float) and math.isfinite(n) for n in vector)
            )

        texts = list(texts)
        missing = [text for text in dict.fromkeys(texts) if text not in self._embeddings]
        dimension = len(next(iter(self._embeddings.values()))) if self._embeddings else None
        for offset in range(0, len(missing), 32):
            batch = missing[offset : offset + 32]
            response = self._request("embedding", "embeddings", {"input": batch})
            entries = response.get("data")
            if not isinstance(entries, list) or len(entries) != len(batch):
                raise APIResponseError("Incomplete embedding response")
            vectors = [None] * len(batch)
            for entry in entries:
                if not isinstance(entry, dict):
                    raise APIResponseError("Invalid embedding entry")
                index, vector = entry.get("index"), entry.get("embedding")
                if (
                    type(index) is not int
                    or index not in range(len(batch))
                    or vectors[index] is not None
                    or not valid(vector)
                ):
                    raise APIResponseError("Invalid embedding response")
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    raise APIResponseError("Inconsistent embedding dimensions")
                vectors[index] = vector
            self._embeddings.update(zip(batch, vectors))
        return [self._embeddings[text] for text in texts]
