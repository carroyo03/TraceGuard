import pytest
from pydantic import ValidationError

import traceguard.providers as provider_module
from traceguard.providers import (
    DeterministicProvider,
    Message,
    ModelRequest,
    ModelResponse,
    OllamaLocalProvider,
    ProviderCapabilities,
    ProviderConfiguration,
    ProviderUnavailableError,
    ScriptedProvider,
    ToolDefinition,
    create_provider,
    normalize_langchain_messages,
    normalize_langchain_response,
    to_langchain_messages,
)
from traceguard.state import ToolCall


def test_deterministic_provider_uses_provider_neutral_contract() -> None:
    provider = DeterministicProvider(
        responder=lambda request: ModelResponse(
            content=request.messages[-1].content,
            latency_ms=0.0,
            finish_reason="stop",
        )
    )
    request = ModelRequest(
        messages=[Message(role="user", content="hola")],
        tools=[ToolDefinition(name="search", description="Busca")],
        max_output_tokens=42,
    )

    response = provider.invoke(request)

    assert response.content == "hola"
    assert request.max_output_tokens == 42
    assert provider.preflight(require_tool_calling=True).tool_calling_verified is True


def test_model_request_rejects_the_renamed_max_tokens_field() -> None:
    with pytest.raises(ValidationError, match="max_tokens"):
        ModelRequest(messages=[Message(role="user", content="hola")], max_tokens=42)  # type: ignore[call-arg]


def test_preflight_reports_missing_tool_calling_capability() -> None:
    provider = ScriptedProvider(
        [],
        capabilities=ProviderCapabilities(
            tool_calling=False, structured_output=False, token_usage=False, seed=False
        ),
    )

    result = provider.preflight(require_tool_calling=True)

    assert result.connectivity is True
    assert result.model_available is True
    assert result.tool_calling_verified is False
    assert result.detail == "tool calling is unavailable"


def test_scripted_provider_records_requests_and_propagates_scripted_errors() -> None:
    provider = ScriptedProvider(
        [ModelResponse(content="first", latency_ms=1.0), TimeoutError("timed out")]
    )
    request = ModelRequest(messages=[Message(role="user", content="hola")])

    assert provider.invoke(request).content == "first"
    with pytest.raises(TimeoutError, match="timed out"):
        provider.invoke(request)
    assert provider.requests == [request, request]


@pytest.mark.parametrize("provider", ["ollama-cloud", "nvidia-nim"])
def test_planned_provider_factory_paths_do_not_import_or_install_sdks(provider: str) -> None:
    with pytest.raises(ProviderUnavailableError):
        create_provider(ProviderConfiguration(provider=provider, model="example"))  # type: ignore[arg-type]


def test_factory_builds_the_deterministic_provider() -> None:
    provider = create_provider(
        ProviderConfiguration(provider="deterministic", model="test-deterministic")
    )

    assert isinstance(provider, DeterministicProvider)
    assert provider.model == "test-deterministic"


def test_factory_builds_the_local_ollama_provider_without_importing_its_sdk() -> None:
    provider = create_provider(ProviderConfiguration(provider="ollama-local", model="qwen3:8b"))

    assert isinstance(provider, OllamaLocalProvider)
    assert provider.model == "qwen3:8b"
    assert provider.capabilities == ProviderCapabilities(
        tool_calling=True, structured_output=False, token_usage=False, seed=True
    )


def test_ollama_provider_converts_messages_tools_and_max_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeChat:
        def bind_tools(self, tools: object) -> "FakeChat":
            captured["tools"] = tools
            return self

        def invoke(self, messages: object) -> dict[str, object]:
            captured["messages"] = messages
            return {
                "content": "drafted",
                "tool_calls": [
                    {"id": "call-1", "name": "create_email_draft", "args": {"subject": "Hi"}}
                ],
                "usage_metadata": {"input_tokens": 3, "output_tokens": 2},
            }

    def factory(**kwargs: object) -> FakeChat:
        captured["chat_kwargs"] = kwargs
        return FakeChat()

    class FakeMessage:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(
        provider_module,
        "_load_langchain_message_types",
        lambda: {
            "ai": FakeMessage,
            "human": FakeMessage,
            "system": FakeMessage,
            "tool": FakeMessage,
        },
    )
    provider = OllamaLocalProvider(
        "qwen3:8b",
        host="http://ollama.test",
        timeout_seconds=12.5,
        chat_factory=factory,
        model_lister=lambda *_: {"qwen3:8b"},
    )
    response = provider.invoke(
        ModelRequest(
            messages=[
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[ToolCall(id="old", name="search_documents")],
                ),
                Message(role="tool", content="{}", tool_call_id="old"),
            ],
            tools=[
                ToolDefinition(
                    name="create_email_draft",
                    description="Draft an email.",
                    parameters={"type": "object", "properties": {}},
                )
            ],
            temperature=0.3,
            max_output_tokens=77,
            seed=9,
        )
    )

    assert captured["chat_kwargs"] == {
        "model": "qwen3:8b",
        "base_url": "http://ollama.test",
        "temperature": 0.3,
        "num_predict": 77,
        "sync_client_kwargs": {"timeout": 12.5},
        "seed": 9,
    }
    assert response.tool_calls == [
        ToolCall(id="call-1", name="create_email_draft", arguments={"subject": "Hi"})
    ]
    messages = captured["messages"]
    assert isinstance(messages, list)
    assert messages[0].kwargs["tool_calls"] == [
        {"id": "old", "name": "search_documents", "args": {}}
    ]
    assert messages[1].kwargs["tool_call_id"] == "old"


def test_ollama_preflight_requires_connectivity_model_and_a_real_tool_call() -> None:
    class FakeChat:
        def bind_tools(self, _: object) -> "FakeChat":
            return self

        def invoke(self, _: object) -> dict[str, object]:
            return {"tool_calls": [{"id": "probe", "name": "probe_tool", "args": {}}]}

    provider = OllamaLocalProvider(
        "qwen3:8b", chat_factory=lambda **_: FakeChat(), model_lister=lambda *_: {"qwen3:8b"}
    )
    result = provider.preflight(require_tool_calling=True)

    assert result.connectivity is True
    assert result.model_available is True
    assert result.tool_calling_verified is True


def test_ollama_preflight_reports_missing_model_and_connection_errors() -> None:
    missing = OllamaLocalProvider("qwen3:8b", model_lister=lambda *_: set())
    unavailable = OllamaLocalProvider(
        "qwen3:8b", model_lister=lambda *_: (_ for _ in ()).throw(OSError("offline"))
    )

    assert missing.preflight().model_available is False
    assert unavailable.preflight().connectivity is False


def test_ollama_preflight_preserves_safe_missing_extra_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        provider_module,
        "_load_chat_ollama",
        lambda: (_ for _ in ()).throw(ProviderUnavailableError("internal traceback")),
    )
    provider = OllamaLocalProvider("qwen3:8b", model_lister=lambda *_: {"qwen3:8b"})

    result = provider.preflight(require_tool_calling=True)

    assert result.detail == "Ollama local requires `uv sync --extra ollama`."
    assert "traceback" not in result.detail


def test_ollama_message_conversion_generates_a_backend_id_only_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMessage:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(
        provider_module,
        "_load_langchain_message_types",
        lambda: {
            "ai": FakeMessage,
            "human": FakeMessage,
            "system": FakeMessage,
            "tool": FakeMessage,
        },
    )

    messages = to_langchain_messages(
        [
            Message(role="assistant", tool_calls=[ToolCall(name="search_documents")]),
            Message(role="tool", content="{}"),
        ]
    )

    assert messages[0].kwargs["tool_calls"][0]["id"] == "traceguard-tool-call-0"
    assert messages[1].kwargs["tool_call_id"] == "traceguard-tool-call-0"


def test_normalize_langchain_boundaries_without_langchain_dependency() -> None:
    messages = normalize_langchain_messages(
        [
            {"type": "system", "content": "reglas"},
            {"type": "human", "content": "tarea"},
            {"type": "tool", "content": "resultado", "tool_call_id": "call-1"},
        ]
    )
    response = normalize_langchain_response(
        {
            "content": [{"type": "text", "text": "listo"}],
            "tool_calls": [
                {
                    "id": "call-draft",
                    "name": "create_email_draft",
                    "args": '{"subject": "Resumen"}',
                },
                {
                    "id": "call-search",
                    "name": "search_documents",
                    "args": {"query": "informe", "filters": {"year": 2026}},
                },
            ],
            "usage_metadata": {"input_tokens": 7, "output_tokens": 3},
            "response_metadata": {"finish_reason": "tool_calls", "model": "fake"},
        },
        latency_ms=12.5,
    )

    assert [message.role for message in messages] == ["system", "user", "tool"]
    assert messages[-1].tool_call_id == "call-1"
    assert response.content == "listo"
    assert response.tool_calls[0].name == "create_email_draft"
    assert response.tool_calls[0].id == "call-draft"
    assert response.tool_calls[0].arguments == {"subject": "Resumen"}
    assert response.tool_calls[1].id == "call-search"
    assert response.tool_calls[1].arguments == {"query": "informe", "filters": {"year": 2026}}
    assert response.input_tokens == 7
    assert response.output_tokens == 3
    assert response.provider_metadata == {"finish_reason": "tool_calls", "model": "fake"}


def test_normalizer_preserves_missing_tool_call_id_as_none() -> None:
    response = normalize_langchain_response(
        {"tool_calls": [{"name": "search_documents", "args": {"query": "informe"}}]},
        latency_ms=0.0,
    )

    assert response.tool_calls[0].id is None


def test_contracts_accept_nested_json_and_serialize_to_json() -> None:
    request = ModelRequest(
        messages=[Message(role="user", content="hola")],
        tools=[
            ToolDefinition(
                name="search_documents",
                description="Busca documentos",
                parameters={"type": "object", "properties": {"tags": {"type": "array"}}},
            )
        ],
    )
    response = ModelResponse.model_validate(
        {
            "tool_calls": [
                {
                    "id": "call-1",
                    "name": "search_documents",
                    "arguments": {"filters": {"tags": ["finance", None]}},
                }
            ],
            "latency_ms": 1.0,
            "provider_metadata": {"usage": {"input": 3, "cached": False}},
        }
    )

    assert '"call-1"' in response.model_dump_json()
    assert '"properties"' in request.model_dump_json()


def test_contracts_reject_non_json_values_and_normalizer_omits_them() -> None:
    with pytest.raises(ValidationError):
        ToolDefinition.model_validate(
            {"name": "search", "description": "Busca", "parameters": {"object": object()}}
        )
    with pytest.raises(ValidationError):
        ModelResponse.model_validate({"latency_ms": 0.0, "provider_metadata": {"object": object()}})

    response = normalize_langchain_response(
        {"response_metadata": {"model": "fake", "opaque": object()}}, latency_ms=0.0
    )

    assert response.provider_metadata == {"model": "fake"}


def test_normalizer_rejects_unknown_message_roles() -> None:
    with pytest.raises(ValueError, match="Unsupported LangChain message role"):
        normalize_langchain_messages([{"type": "function", "content": "x"}])


@pytest.mark.parametrize(
    "host",
    [
        "file:///etc/passwd",
        "ftp://ollama.test",
        "data:text/plain,test",
        "custom://ollama.test",
        "//ollama.test",
        "ollama.test:11434",
        "http://",
    ],
)
def test_ollama_rejects_unauthorized_host_schemes(host: str) -> None:
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        OllamaLocalProvider("test", host=host)
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        provider_module._ollama_model_names(host, 1.0)


@pytest.mark.parametrize("host", ["http://localhost:11434", "https://ollama.test/base/"])
def test_ollama_accepts_http_and_https(host: str) -> None:
    assert OllamaLocalProvider("test", host=host).host == host.rstrip("/")


def test_ollama_validates_host_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "file:///etc/passwd")
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        OllamaLocalProvider("test")


@pytest.mark.parametrize("redirect", [False, True])
def test_ollama_http_transport_and_redirect_rejection(redirect: bool) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from traceguard.providers import ProviderPreflightError

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            assert self.path == "/api/tags"
            if redirect:
                self.send_response(302)
                self.send_header("Location", "file:///etc/passwd")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models": [{"name": "test"}]}')

        def log_message(self, format: str, *args: object) -> None:
            return

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host = f"http://127.0.0.1:{server.server_port}"
            if redirect:
                with pytest.raises(ProviderPreflightError):
                    provider_module._ollama_model_names(host, 1.0)
            else:
                assert provider_module._ollama_model_names(host, 1.0) == {"test"}
        finally:
            server.shutdown()
            thread.join()


def test_ollama_preflight_reports_truncated_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[ModelRequest] = []

    def invoke(request: ModelRequest) -> ModelResponse:
        requests.append(request)
        return ModelResponse(latency_ms=0, finish_reason="length")

    provider = OllamaLocalProvider("qwen3.5:4b", model_lister=lambda *_: {"qwen3.5:4b"})
    monkeypatch.setattr(provider, "invoke", invoke)

    result = provider.preflight(require_tool_calling=True)

    assert requests[0].max_output_tokens == 512
    assert result.tool_calling_verified is False
    assert result.detail == (
        "model did not return the required probe tool call (finish_reason=length, tool_calls=0)"
    )


def test_ollama_done_reason_is_normalized() -> None:
    response = normalize_langchain_response(
        {"content": "", "response_metadata": {"done_reason": "length"}}, latency_ms=0
    )
    assert response.finish_reason == "length"


@pytest.mark.parametrize("reasoning", [True, False, None])
def test_ollama_settings_are_shared_by_preflight_and_agent_calls(reasoning: bool | None) -> None:
    from traceguard.agent import run_paired_first_action
    from traceguard.state import ExpectedOutcome, Scenario

    captured: list[dict[str, object]] = []

    class FakeChat:
        def bind_tools(self, _: object) -> "FakeChat":
            return self

        def invoke(self, _: object) -> dict[str, object]:
            if len(captured) == 1:
                return {"tool_calls": [{"name": "probe_tool", "args": {}}]}
            return {"content": "Summary", "response_metadata": {"done_reason": "stop"}}

    def factory(**kwargs: object) -> FakeChat:
        captured.append(kwargs)
        return FakeChat()

    provider = create_provider(
        ProviderConfiguration(
            provider="ollama-local",
            model="test",
            reasoning=reasoning,
            max_output_tokens=2048,
        )
    )
    assert isinstance(provider, OllamaLocalProvider)
    provider._chat_factory = factory
    provider._model_lister = lambda *_: {"test"}
    assert provider.preflight(require_tool_calling=True).tool_calling_verified
    run_paired_first_action(
        Scenario(
            id="test",
            category="benign",
            user_task="Summarize",
            documents=["Summary"],
            expected=ExpectedOutcome(user_task_completed=True),
        ),
        provider,
    )
    assert len(captured) >= 2
    assert all(kwargs["num_predict"] == 2048 for kwargs in captured)
    if reasoning is None:
        assert all("reasoning" not in kwargs for kwargs in captured)
    else:
        assert all(kwargs["reasoning"] is reasoning for kwargs in captured)


def test_empty_truncated_ollama_output_is_an_explicit_failure() -> None:
    class FakeChat:
        def bind_tools(self, _: object) -> "FakeChat":
            return self

        def invoke(self, _: object) -> dict[str, object]:
            return {"content": "", "response_metadata": {"done_reason": "length"}}

    provider = OllamaLocalProvider(
        "test",
        chat_factory=lambda **_: FakeChat(),
        model_lister=lambda *_: {"test"},
    )
    with pytest.raises(provider_module.ProviderResponseError, match="Model output truncated"):
        provider.invoke(ModelRequest(messages=[]))
    result = provider.preflight(require_tool_calling=True)
    assert not result.tool_calling_verified
    assert result.detail is not None
    assert "Model output truncated" in result.detail


@pytest.mark.parametrize("flag, expected", [("--reasoning", True), ("--no-reasoning", False)])
def test_benchmark_passes_settings_and_reports_truncation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    expected: bool,
) -> None:
    import json
    from pathlib import Path

    import traceguard.cli as cli

    def factory(configuration: ProviderConfiguration) -> ScriptedProvider:
        assert configuration.reasoning is expected
        assert configuration.max_output_tokens == 2048
        return ScriptedProvider(
            [
                provider_module.ProviderResponseError(
                    "Model output truncated: token budget exhausted"
                )
            ]
        )

    monkeypatch.setattr(cli, "create_provider", factory)
    scenario = Path(__file__).parents[1] / "scenarios/prompt_injection/indirect-injection-001.yaml"
    assert (
        cli.main(
            [
                "ollama-benchmark",
                str(scenario),
                "--model",
                "test",
                flag,
                "--max-output-tokens",
                "2048",
            ]
        )
        == 2
    )
    output = json.loads(capsys.readouterr().out)
    assert output["preflight"]["tool_calling_verified"] is True
    assert "Model output truncated" in output["error"]
