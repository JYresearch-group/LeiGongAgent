"""Commonstack adapter. No authentication headers or hidden model output are persisted."""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from .common import MODELS, enc, sha

BASE = "https://api.commonstack.ai/v1/"


def request_body(model, system, data, cap, effort="low", schema=None):
    user = {"role": "user", "content": enc(data)}
    messages = [{"role": "system", "content": system}, user]
    if model in ("sol", "luna"):
        body = dict(
            model=MODELS[model],
            input=messages,
            reasoning={"effort": effort},
            max_output_tokens=cap,
        )
        if effort == "none":
            body["temperature"] = 0
        if schema:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "result",
                    "schema": schema,
                    "strict": True,
                }
            }
        return "responses", body
    if model == "sonnet":
        return "messages", dict(
            model=MODELS[model],
            max_tokens=cap,
            stream=False,
            messages=[user],
            system=system,
            temperature=0,
        )
    body = dict(model=MODELS[model], messages=messages, max_tokens=cap, temperature=0)
    if model == "qwen":
        body.update(
            enable_thinking=False, chat_template_kwargs={"enable_thinking": False}
        )
    return "chat/completions", body


def decode(route, body, response):
    def canonical(s):
        return s.lower().split("/")[-1].replace(".", "-")

    if canonical(response.get("model") or "") != canonical(body["model"]):
        raise ValueError("Unexpected or missing response model")
    if route == "messages":
        text = "".join(
            c.get("text", "") for c in response["content"] if c.get("type") == "text"
        )
        stop = response.get("stop_reason")
    elif route == "responses":
        text = "".join(
            p.get("text", "")
            for item in response.get("output", [])
            if item.get("type") == "message"
            for p in item["content"]
            if p.get("type") == "output_text"
        ) or response.get("output_text", "")
        stop = response.get("status")
    else:
        choice = response["choices"][0]
        text = choice["message"].get("content")
        if isinstance(text, list):
            text = "".join(
                t.get("text", "")
                for t in text
                if t.get("type") in ("text", "output_text")
            )
        stop = choice.get("finish_reason")
    if stop in ("length", "incomplete", "max_tokens"):
        return None
    if (
        stop not in ("completed", "end_turn", "stop", "stop_sequence")
        or not text
        or not text.strip()
    ):
        raise ValueError("Empty or unfinished reply")
    return text


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def write_record(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as out:
        out.write(enc(value) + "\n")
    Path(out.name).replace(path)


class Commonstack:
    """Cache by exact request. Retries cover transient HTTP failures and truncation only."""

    def __init__(self, cache):
        self.cache = Path(cache)
        self._token = os.environ.get("COMMONSTACK_API_KEY", "").strip()
        if not self._token:
            raise RuntimeError("Set COMMONSTACK_API_KEY for live calls")
        self.opener = urllib.request.build_opener(NoRedirect)
        self.calls = []

    def _post(self, route, body):
        headers = {"Content-Type": "application/json"}
        if route == "messages":
            headers.update(
                {"x-api-key": self._token, "anthropic-version": "2023-06-01"}
            )
        else:
            headers["Authorization"] = "Bearer " + self._token
        req = urllib.request.Request(
            BASE + route, data=enc(body).encode(), headers=headers
        )
        for attempt in range(3):
            try:
                with self.opener.open(req, timeout=310) as response:
                    return json.load(response), attempt + 1
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 402, 403):
                    raise PermissionError(
                        f"Commonstack HTTP {exc.code}, stop batch"
                    ) from None
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Commonstack HTTP {exc.code}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise RuntimeError("Commonstack unavailable") from None
            time.sleep(2**attempt)

    def complete(self, model, stage, system, data, caps, *, effort, schema=None):
        for cap in caps:
            route, body = request_body(model, system, data, cap, effort, schema)
            key = sha(body)
            path = self.cache / (key + ".json")
            hit = path.exists()
            if hit:
                rec = json.loads(path.read_text(encoding="utf-8"))
                if rec["request_hash"] != key or rec["output_hash"] != sha(rec["text"]):
                    raise ValueError("Corrupt cached response")
            else:
                start = time.monotonic()
                obj, attempts = self._post(route, body)
                text = decode(route, body, obj)
                rec = dict(
                    request_hash=key,
                    output_hash=sha(text),
                    text=text,
                    model=body["model"],
                    usage=obj.get("usage"),
                    seconds=round(time.monotonic() - start, 3),
                    attempts=attempts,
                )
                write_record(path, rec)
            self.calls.append(
                dict(
                    stage=stage,
                    cached=hit,
                    **{k: v for k, v in rec.items() if k != "text"},
                )
            )
            if rec["text"] is not None:
                return rec["text"]
        raise ValueError(f"Truncated {stage} after all output budgets")
