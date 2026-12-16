"""Each dialect imposes the eval's sampling in its native request shape, replacing the
harness's own values, and parses the same shape back for the trace."""

import json

import httpx
import openai
import pytest

from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import AnthropicDialect, ChatDialect, ResponsesDialect
from verifiers.v1.errors import ProviderError

SAMPLING = SamplingConfig(temperature=0.3, top_p=0.9, reasoning_effort="low")


@pytest.mark.parametrize(
    "dialect,body,effort",
    [
        (
            ChatDialect(),
            {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"},
            lambda body: body["reasoning_effort"],
        ),
        (
            ResponsesDialect(),
            {
                "temperature": 1.0,
                "top_p": 1.0,
                "reasoning": {"effort": "high", "summary": "detailed"},
            },
            lambda body: body["reasoning"]["effort"],
        ),
        (
            AnthropicDialect(),
            {"temperature": 1.0, "top_p": 1.0, "output_config": {"effort": "high"}},
            lambda body: body["output_config"]["effort"],
        ),
    ],
    ids=["chat", "responses", "anthropic"],
)
def test_apply_overrides_sampling(dialect, body, effort):
    sent = dialect.apply_overrides(body, "m", SAMPLING)
    assert (sent["temperature"], sent["top_p"], effort(sent)) == (0.3, 0.9, "low")
    parsed = dialect.parse_sampling(sent)
    assert (parsed.temperature, parsed.top_p, parsed.reasoning_effort) == (
        0.3,
        0.9,
        "low",
    )


def test_apply_overrides_keeps_other_reasoning_fields():
    body = {"reasoning": {"effort": "high", "summary": "detailed"}}
    sent = ResponsesDialect().apply_overrides(body, "m", SAMPLING)
    assert sent["reasoning"] == {"effort": "low", "summary": "detailed"}


def conversation(turns: int) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "s"}]
    for turn in range(turns):
        messages.append({"role": "user", "content": f"q{turn}"})
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{turn}",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"a": 1}'},
                    }
                ],
            }
        )
        # Tool results arrive unnamed: the parse names them from their call.
        messages.append(
            {"role": "tool", "tool_call_id": f"call_{turn}", "content": f"r{turn}"}
        )
    return messages


def test_chat_parse_request_reuses_the_last_requests_equal_prefix():
    """A harness re-sends its whole conversation every turn: the messages it begins with,
    equal as sent to the last request's, are that request's parse; the rest parse as before,
    tool results named from calls anywhere in the conversation."""
    dialect = ChatDialect()
    first = conversation(2)
    last = (first, dialect.parse_request({"messages": first}).messages)
    grown = conversation(3)
    request = dialect.parse_request({"messages": grown}, last)
    assert request == dialect.parse_request({"messages": grown})
    assert all(a is b for a, b in zip(request.messages, last[1]))
    assert request.messages[-1].name == "lookup"
    # An edited earlier message parses from there on, whatever follows it.
    edited = [*grown[:2], {"role": "user", "content": "q0, edited"}, *grown[3:]]
    request = dialect.parse_request({"messages": edited}, last)
    assert request == dialect.parse_request({"messages": edited})
    assert request.messages[0] is last[1][0]
    assert all(a is not b for a, b in zip(request.messages[2:], last[1][2:]))


def test_message_hash_is_kept_with_the_message():
    from verifiers.v1 import graph

    messages = ChatDialect().parse_request({"messages": conversation(2)}).messages
    for message in messages:
        assert graph.message_hash(message) == graph._message_hash(message)
        assert graph.message_hash(message) == graph._message_hash(message)
    assert all(id(message) in graph._HASHES for message in messages)
    keys = [id(message) for message in messages]
    del message, messages
    assert not any(key in graph._HASHES for key in keys)


@pytest.mark.parametrize(
    "status,kind",
    [(502, "server_error"), (429, "rate_limit_error"), (400, "invalid_request_error")],
)
@pytest.mark.parametrize(
    "dialect", [ChatDialect(), ResponsesDialect()], ids=["chat", "responses"]
)
async def test_committed_stream_error_keeps_its_status(dialect, status, kind):
    """A turn that fails after its stream is committed (HTTP 200 sent, keepalives flowing)
    reaches the harness's OpenAI SDK as an error carrying the status it would have had, so
    the harness retries a 5xx or 429 and not a 4xx."""
    error = dialect.error_body("upstream failed", status_code=status)
    events = dialect.stream_keepalive(True) + dialect.stream_error(
        error, status_code=status
    )

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=events
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    async with openai.AsyncOpenAI(
        api_key="k", base_url="http://interception/v1", http_client=http_client
    ) as client:
        with pytest.raises(openai.APIError) as raised:
            if isinstance(dialect, ChatDialect):
                stream = await client.chat.completions.create(
                    model="m", messages=[{"role": "user", "content": "q"}], stream=True
                )
            else:
                stream = await client.responses.create(
                    model="m", input="q", stream=True
                )
            async for _ in stream:
                pass
    assert (raised.value.code, raised.value.type) == (status, kind)


def sse(chunk: dict) -> bytes:
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


@pytest.mark.parametrize(
    "failure",
    [
        {
            "error": {"code": "server_error", "message": "provider disconnected"},
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        },
        {"error": {"message": "provider disconnected", "code": 500}},
    ],
    ids=["finish_reason", "error_only"],
)
def test_chat_stream_failure_fails_the_turn(failure):
    """A provider stream that fails mid-way fails the turn as a retryable provider error
    with the provider's message, rather than assembling the partial reply before it."""
    parser = ChatDialect().stream_parser()
    parser.feed(
        sse({"choices": [{"index": 0, "delta": {"content": "partial"}}], "id": "c"})
    )
    with pytest.raises(ProviderError, match="provider disconnected") as raised:
        parser.feed(sse(failure))
    assert raised.value.status_code == 502


def test_context_length_400_maps_to_context_length_exceeded_code():
    """HTTP 400 prompt-too-long / context-window errors map to OpenAI's canonical
    `context_length_exceeded` code in both JSON and SSE error frames."""
    dialect = ChatDialect()
    body = dialect.error_body(
        "BadRequestError: prompt is too long: 41030 prompt tokens leave no generation budget",
        status_code=400,
    )
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "context_length_exceeded"

    streamed = dialect.stream_error(body, status_code=400)
    assert b'"code": "context_length_exceeded"' in streamed

    other_400 = dialect.error_body("malformed json", status_code=400)
    assert other_400["error"]["code"] == 400


def test_strip_thinking_from_wire_edge_cases():
    from verifiers.v1.dialects.chat import strip_thinking_from_wire

    # Non-assistant messages pass through unchanged.
    user_msg = {"role": "user", "content": "<think>keep</think> hi"}
    assert strip_thinking_from_wire(user_msg) is user_msg

    # Leading whitespace + consecutive <think> blocks stripped; non-leading <think>/<\/think> preserved.
    msg = {
        "role": "assistant",
        "content": "\n  <think>plan 1</think>\n<think>plan 2</think>\nCheck <think> and </think> in parser.py",
        "reasoning": "r1",
        "reasoning_content": "r2",
        "reasoning_details": [{"type": "reasoning.text", "text": "r3"}],
    }
    cleaned = strip_thinking_from_wire(msg)
    assert cleaned == {"role": "assistant", "content": "Check <think> and </think> in parser.py"}

    # Non-leading <think>...</think> regex/prose untouched.
    prose = {"role": "assistant", "content": "Regex is r'<think>.*?</think>' in parser.py"}
    assert strip_thinking_from_wire(prose) == prose

    # Leading unclosed <think> (truncated mid-thought) clears content.
    unclosed = {"role": "assistant", "content": "  <think>truncated mid-thought"}
    assert strip_thinking_from_wire(unclosed) == {"role": "assistant", "content": ""}

    # Prefilled <think> (no opening tag, only closing </think>) strips before first </think>.
    prefilled = {
        "role": "assistant",
        "content": "step 1 reasoning\n</think>\n\nkept answer mentioning </think>",
    }
    assert strip_thinking_from_wire(prefilled) == {
        "role": "assistant",
        "content": "kept answer mentioning </think>",
    }

    # Reasoning-only without tool_calls normalizes content to "" (strict OpenAI compat).
    rc_only = {"role": "assistant", "reasoning_content": "secret"}
    assert strip_thinking_from_wire(rc_only) == {"role": "assistant", "content": ""}
    rc_none = {"role": "assistant", "content": None, "reasoning": "secret"}
    assert strip_thinking_from_wire(rc_none) == {"role": "assistant", "content": ""}

    # content=None with tool_calls keeps content=None and tool_calls intact.
    tc = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    rc_tc = {"role": "assistant", "content": None, "reasoning_content": "secret", "tool_calls": tc}
    assert strip_thinking_from_wire(rc_tc) == {
        "role": "assistant",
        "content": None,
        "tool_calls": tc,
    }

    # List content parts: drops thinking/redacted_thinking parts and strips leading <think> on text.
    parts_msg = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "hidden"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "<think>only thought</think>"},
            {"type": "text", "text": "<think>plan</think>\nvisible"},
        ],
    }
    assert strip_thinking_from_wire(parts_msg) == {
        "role": "assistant",
        "content": [{"type": "text", "text": "visible"}],
    }

    # List content where all parts are thinking becomes "" without tool_calls.
    all_think_parts = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hidden"}],
    }
    assert strip_thinking_from_wire(all_think_parts) == {"role": "assistant", "content": ""}
