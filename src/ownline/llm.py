"""Fast LLMs with one interface: the `claude` CLI, the Anthropic API, any OpenAI-compatible endpoint, or a local
MLX model. Chosen with --llm or OWNLINE_LLM; OWNLINE_LLM_MODEL names another model."""
import asyncio
import copy
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator

from .paths import MODELS
from .speech import on_mlx

LOCAL_MODEL = MODELS / "qwen3.5-4b-4bit"
CHOICES = ("claude", "anthropic", "openai", "local")
ALIASES = {"haiku": "claude"}       # the name of the first version
ANTHROPIC_MODEL = "claude-haiku-4-5"
OPENAI_URL = "https://api.openai.com/v1"
HTTP_TIMEOUT_SECS = 30


class LLMError(RuntimeError):
    pass


class HaikuCLI:
    """One `claude -p` process per call, fed turn by turn, so a turn does not pay the CLI's start-up.

    Every `reply` is one request against the subscription. The CLI keeps the history itself.
    """

    def __init__(self, system: str, model: str = "haiku") -> None:
        self.system, self.model = system, model
        self.requests = 0
        self.last_usage: dict = {}
        self._notes: list[str] = []
        self._proc = None
        self._pending = 0          # results the CLI still owes us, from replies we stopped reading

    async def start(self) -> None:
        # A nested-session environment would tie this process to the session that started it
        keep = ("CLAUDE_CONFIG_DIR",)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE", "CLAUDECODE", "ANTHROPIC_"))
               or k in keep}
        env.update(MAX_THINKING_TOKENS="0", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
        self._cwd = tempfile.TemporaryDirectory(prefix="ownline-llm-")   # no project files, no CLAUDE.md
        self._proc = await asyncio.create_subprocess_exec(
            "claude", "-p", "--model", self.model, "--safe-mode", "--tools", "", "--strict-mcp-config",
            "--system-prompt", self.system, "--input-format", "stream-json", "--output-format", "stream-json",
            "--include-partial-messages", "--verbose", "--no-session-persistence",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            cwd=self._cwd.name, env=env, limit=4 * 1024 * 1024)

    async def _event(self) -> dict:
        line = await self._proc.stdout.readline()
        if not line:
            raise LLMError("the claude CLI exited; check `claude` login and the usage limit")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {}

    async def reply(self, text: str) -> AsyncIterator[str]:
        if self._proc is None:
            await self.start()
        while self._pending:       # the rest of an interrupted reply
            if (await self._event()).get("type") == "result":
                self._pending -= 1
        if self._notes:
            text = "[NOTE, not said by them: " + "; ".join(self._notes) + "]\n" + text
            self._notes = []
        message = {"type": "user", "message": {"role": "user", "content": text}}
        self._proc.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
        await self._proc.stdin.drain()
        self.requests += 1
        self._pending += 1
        got = False
        while True:
            event = await self._event()
            if event.get("type") == "stream_event":
                delta = event["event"].get("delta", {})
                if delta.get("type") == "text_delta" and delta.get("text"):
                    got = True
                    yield delta["text"]
            elif event.get("type") == "result":
                self._pending -= 1
                self.last_usage = event.get("usage", {})
                if event.get("is_error") or not got:
                    raise LLMError(f"claude: {str(event.get('result'))[:200]}")
                return

    def remember(self, heard: str, said: str) -> None:
        """A turn answered without the model; it learns of it with the next message."""
        self._notes.append(f'They said: "{heard}". You answered: "{said}"')

    def note(self, text: str) -> None:
        """An instruction that goes with the next message."""
        self._notes.append(text)

    def heard_only(self, heard: str) -> None:
        """The reply was cut off after `heard`. The CLI's history cannot be edited, so the model is told."""
        self._notes.append(f'You were interrupted; they heard only: "{heard}"')

    async def close(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.stdin.close()
            try:
                await asyncio.wait_for(self._proc.wait(), 5)
            except TimeoutError:
                self._proc.kill()
        if self._proc:
            self._cwd.cleanup()


class History:
    """The conversation, for models that are sent all of it on every turn."""

    def __init__(self, system: str) -> None:
        self.system = system
        self.history: list[dict] = []
        self._notes: list[str] = []
        self.requests = 0

    def _turn(self, text: str) -> dict:
        """Add what they said; returns the answer, to be filled in as it streams."""
        if self._notes:
            text = "[NOTE, not said by them: " + "; ".join(self._notes) + "]\n" + text
            self._notes = []
        answer = {"role": "assistant", "content": ""}
        self.history += [{"role": "user", "content": text}, answer]
        self.requests += 1
        return answer

    def remember(self, heard: str, said: str) -> None:
        self.history += [{"role": "user", "content": heard}, {"role": "assistant", "content": said}]

    def note(self, text: str) -> None:
        self._notes.append(text)

    def heard_only(self, heard: str) -> None:
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] = heard or "..."


class LocalMLX(History):
    """A small model in this process. The system prompt is processed once; each turn copies that cache."""

    def __init__(self, system: str, path: str | os.PathLike = LOCAL_MODEL) -> None:
        super().__init__(system)
        self.path = str(path)
        self._model = self._tokenizer = None

    def _template(self, messages: list[dict]) -> list[int]:
        return self._tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, *messages], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=False)

    def _load(self) -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        self._model, self._tokenizer = load(self.path)
        # The part every turn starts with: the common start of two different conversations
        a, b = (self._template([{"role": "user", "content": x}]) for x in ("Алло", "Hello"))
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        self._prefix = a[:n]
        self._cache = make_prompt_cache(self._model)
        self._model(mx.array(self._prefix)[None], cache=self._cache)
        mx.eval([c.state for c in self._cache])
        list(self._generate(a, max_tokens=2))

    def _generate(self, tokens: list[int], max_tokens: int = 160):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        cached = tokens[:len(self._prefix)] == self._prefix
        kwargs = {"prompt_cache": copy.deepcopy(self._cache)} if cached else {}
        for r in stream_generate(self._model, self._tokenizer, tokens[len(self._prefix):] if cached else tokens,
                                 max_tokens=max_tokens, sampler=make_sampler(temp=0.3), **kwargs):
            yield r.text

    async def start(self) -> None:
        if self._model is None:
            await on_mlx(self._load)

    async def reply(self, text: str) -> AsyncIterator[str]:
        await self.start()
        answer = self._turn(text)
        generator = await on_mlx(lambda: self._generate(self._template(self.history[:-1])))
        try:
            # One token per submission, so speech synthesis can run in between
            while (piece := await on_mlx(next, generator, None)) is not None:
                answer["content"] += piece
                yield piece
        finally:
            await asyncio.shield(on_mlx(generator.close))

    async def close(self) -> None:
        pass


class HTTPModel(History):
    """A streaming HTTP API (server-sent events)."""

    name = "the API"

    def __init__(self, system: str, model: str, url: str, headers: dict) -> None:
        super().__init__(system)
        self.model, self.url, self.headers = model, url, headers
        self._client = None

    async def start(self) -> None:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECS)

    def body(self, messages: list[dict]) -> dict:
        raise NotImplementedError

    def piece(self, event: dict) -> str:
        raise NotImplementedError

    async def reply(self, text: str) -> AsyncIterator[str]:
        import httpx

        await self.start()
        answer = self._turn(text)
        # an empty reply (cut off before its first word) is not a valid message
        messages = [m for m in self.history[:-1] if m["content"]]
        try:
            async with self._client.stream("POST", self.url, headers=self.headers,
                                           json=self.body(messages)) as response:
                if response.status_code != 200:
                    error = (await response.aread()).decode(errors="replace")
                    raise LLMError(f"{self.name}: HTTP {response.status_code}: {error[:200]}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    if piece := self.piece(json.loads(line[5:])):
                        answer["content"] += piece
                        yield piece
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            raise LLMError(f"{self.name}: {type(e).__name__}: {e}") from None
        if not answer["content"]:
            raise LLMError(f"{self.name}: empty reply")

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None


class AnthropicAPI(HTTPModel):
    name = "Anthropic API"

    def __init__(self, system: str) -> None:
        if not (key := os.environ.get("ANTHROPIC_API_KEY")):
            raise LLMError("set ANTHROPIC_API_KEY, or choose another --llm")
        base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        super().__init__(system, os.environ.get("OWNLINE_LLM_MODEL") or ANTHROPIC_MODEL, f"{base}/v1/messages",
                         {"x-api-key": key, "anthropic-version": "2023-06-01"})

    def body(self, messages: list[dict]) -> dict:
        return {"model": self.model, "system": self.system, "messages": messages, "max_tokens": 300, "stream": True}

    def piece(self, event: dict) -> str:
        if event.get("type") == "error":
            raise LLMError(f"{self.name}: {event.get('error', {}).get('message')}")
        return event.get("delta", {}).get("text", "") if event.get("type") == "content_block_delta" else ""


def openai_settings() -> tuple[str, str, str]:
    """(base URL, key, model) of the OpenAI-compatible endpoint; a local server needs no key."""
    own = os.environ.get("OWNLINE_OPENAI_BASE_URL")
    base = (own or os.environ.get("OPENAI_BASE_URL") or OPENAI_URL).rstrip("/")
    # OPENAI_API_KEY belongs to OPENAI_BASE_URL (or OpenAI): it is not sent to a server named only for ownline
    key = os.environ.get("OWNLINE_OPENAI_API_KEY") or ("" if own else os.environ.get("OPENAI_API_KEY", ""))
    model = os.environ.get("OWNLINE_LLM_MODEL", "")
    if not model:
        raise LLMError("set OWNLINE_LLM_MODEL to the model of the OpenAI-compatible endpoint")
    if base == OPENAI_URL and not key:
        raise LLMError("set OPENAI_API_KEY, or OWNLINE_OPENAI_BASE_URL for another endpoint")
    return base, key, model


class OpenAICompatible(HTTPModel):
    name = "OpenAI-compatible API"

    def __init__(self, system: str) -> None:
        base, key, model = openai_settings()
        super().__init__(system, model, f"{base}/chat/completions",
                         {"Authorization": f"Bearer {key}"} if key else {})

    def body(self, messages: list[dict]) -> dict:
        return {"model": self.model, "messages": [{"role": "system", "content": self.system}, *messages],
                "stream": True}

    def piece(self, event: dict) -> str:
        if "error" in event:
            raise LLMError(f"{self.name}: {event['error']}")
        choices = event.get("choices") or [{}]
        return choices[0].get("delta", {}).get("content") or ""


def llm_name(name: str | None = None) -> str:
    name = name or os.environ.get("OWNLINE_LLM") or "claude"
    name = ALIASES.get(name, name)
    if name not in CHOICES:
        raise LLMError(f"unknown LLM {name!r}: use one of {', '.join(CHOICES)}")
    return name


def check_llm(name: str | None = None) -> str | None:
    """Why this LLM cannot be used, or None. Sends nothing."""
    try:
        name = llm_name(name)
        if name == "claude" and not shutil.which("claude"):
            return "the `claude` CLI is not on PATH: install Claude Code and log in, or set OWNLINE_LLM"
        if name == "anthropic":
            AnthropicAPI("")
        if name == "openai":
            openai_settings()
        if name == "local" and not (LOCAL_MODEL / "config.json").exists():
            return f"no local model in {LOCAL_MODEL}: run `ownline setup --local-llm`"
    except LLMError as e:
        return str(e)
    return None


def make_llm(name: str | None, system: str):
    name = llm_name(name)
    if name == "claude":
        return HaikuCLI(system, os.environ.get("OWNLINE_LLM_MODEL") or "haiku")
    return {"anthropic": AnthropicAPI, "openai": OpenAICompatible, "local": LocalMLX}[name](system)
