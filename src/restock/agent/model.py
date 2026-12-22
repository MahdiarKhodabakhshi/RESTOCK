"""OpenAI-compatible chat client for the student model."""

import itertools
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from restock.agent.prompt import SYSTEM

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


class ModelError(RuntimeError):
    """The student server did not return a usable completion."""


@dataclass(frozen=True)
class Exchange:
    """One call to the model: what was sent, what came back and what it cost."""

    messages: list[dict[str, Any]]
    reply: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Student:
    """Chat completions against one or more vLLM replicas."""

    def __init__(
        self,
        urls: Sequence[str],
        model: str = "student",
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 600,
        retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ):
        if not urls:
            raise ValueError("at least one server URL is required")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self._http = httpx.Client(timeout=timeout, transport=transport)
        self._urls = itertools.cycle(url.rstrip("/") for url in urls)
        self._lock = threading.Lock()

    def complete(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
        logit_bias: Mapping[int, float] | None = None,
    ) -> dict[str, Any]:
        """Return the assistant message dict from one chat completion."""
        return self.exchange(
            prompt, temperature=temperature, tools=tools, messages=messages, logit_bias=logit_bias
        ).reply

    def exchange(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
        logit_bias: Mapping[int, float] | None = None,
    ) -> Exchange:
        """One chat completion, with the messages sent and the token counts of the server.

        ``logit_bias`` shifts the score of single tokens, by their ids, for this call
        only. A large negative value keeps the model from writing a token at all.
        """
        with self._lock:
            url = next(self._urls)
        sent = messages or [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": sent,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools is not None:
            body["tools"] = tools
        if logit_bias:
            body["logit_bias"] = {str(token): bias for token, bias in logit_bias.items()}
        try:
            response = self._post(f"{url}/chat/completions", body)
            response.raise_for_status()
            payload = response.json()
            message = payload["choices"][0]["message"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ModelError(f"{url}: {error}") from error
        content = message.get("content") or ""
        usage = payload.get("usage") or {}
        return Exchange(
            messages=list(sent),
            reply={**message, "content": THINKING.sub("", content).strip()},
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
        )

    def _post(self, url: str, body: dict[str, Any]) -> httpx.Response:
        """Send a request, and send it again if the connection is dropped unanswered.

        A server closes connections that have been idle for a while. A request
        that goes out on one at that moment gets no response at all, and an
        episode would be scored as wrong for it.
        """
        for _ in range(self.retries):
            try:
                return self._http.post(url, json=body)
            except httpx.RemoteProtocolError:
                continue
        return self._http.post(url, json=body)

    def close(self) -> None:
        self._http.close()


@dataclass
class Session:
    """The student as one episode sees it.

    A policy calls ``complete`` as it would on the student. The session keeps
    every exchange, so an episode can be inspected after it has been scored.
    """

    student: Student
    exchanges: list[Exchange] = field(default_factory=list)

    def complete(self, prompt: str, **options: Any) -> dict[str, Any]:
        exchange = self.student.exchange(prompt, **options)
        self.exchanges.append(exchange)
        return exchange.reply

    @property
    def turns(self) -> int:
        """Number of times the model was called."""
        return len(self.exchanges)

    @property
    def prompt_tokens(self) -> int:
        return sum(exchange.prompt_tokens for exchange in self.exchanges)

    @property
    def completion_tokens(self) -> int:
        return sum(exchange.completion_tokens for exchange in self.exchanges)

    def transcript(self) -> list[dict[str, Any]]:
        """The conversation as it stood after the last call to the model.

        Each call sends the whole conversation so far, so the last one holds
        every earlier message.
        """
        if not self.exchanges:
            return []
        last = self.exchanges[-1]
        return [*last.messages, last.reply]
