"""Two fast LLMs with one interface: Claude Haiku through the `claude` CLI, or a local MLX model."""
import asyncio
import copy
import json
import os
import tempfile
from collections.abc import AsyncIterator

from . import MODELS
from .speech import on_mlx

LOCAL_MODEL = MODELS / "qwen3.5-4b-4bit"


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


class LocalMLX:
    """A small model in this process. The system prompt is processed once; each turn copies that cache."""

    def __init__(self, system: str, path: str | os.PathLike = LOCAL_MODEL) -> None:
        self.system, self.path = system, str(path)
        self.history: list[dict] = []
        self._notes: list[str] = []
        self.requests = 0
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
        if self._notes:
            text = "[NOTE, not said by them: " + "; ".join(self._notes) + "]\n" + text
            self._notes = []
        self.history.append({"role": "user", "content": text})
        self.requests += 1
        answer = {"role": "assistant", "content": ""}
        self.history.append(answer)
        generator = await on_mlx(lambda: self._generate(self._template(self.history[:-1])))
        try:
            # One token per submission, so speech synthesis can run in between
            while (piece := await on_mlx(next, generator, None)) is not None:
                answer["content"] += piece
                yield piece
        finally:
            await asyncio.shield(on_mlx(generator.close))

    def remember(self, heard: str, said: str) -> None:
        self.history += [{"role": "user", "content": heard}, {"role": "assistant", "content": said}]

    def note(self, text: str) -> None:
        self._notes.append(text)

    def heard_only(self, heard: str) -> None:
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] = heard or "..."

    async def close(self) -> None:
        pass


def make_llm(name: str, system: str):
    if name == "haiku":
        return HaikuCLI(system)
    if name == "local":
        return LocalMLX(system)
    raise ValueError(f"unknown LLM {name!r}: use 'haiku' or 'local'")
