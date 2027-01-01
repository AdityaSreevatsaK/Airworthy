# Library defaults behind the rules

The wording and severity of rules 1, 3 and 8 depend on what each library does when a setting
is left out. These values were read from the source of the installed packages and, where noted,
confirmed by creating a request with a fake key and inspecting it before anything was sent.

Checked on 24 December 2026 with Python 3.12.4:
openai 3.76.1, groq 1.7.0, langchain 1.7.1, langchain-core 1.9.6, langchain-openai 1.8.11,
langchain-groq 1.2.1, langgraph 1.3.6. Checked on 28 December 2026 with the same Python:
anthropic 2.25.0, langchain-anthropic 1.9.3. Defaults change between versions, so check again when
upgrading.

litellm was checked on 1 January 2027 by reading the source of versions 1.60.0, 1.111.1 and 1.116.0.
It was not installed or run, so nothing about it below is confirmed by a request.

## Timeouts and retries

| Client | Timeout when not set | Retries | Timeout on the request |
|---|---|---|---|
| `OpenAI`, `AsyncOpenAI` | 600 s, connect 5 s | 2 | 600 s (confirmed) |
| `Groq`, `AsyncGroq` | 60 s, connect 5 s | 2 | 60 s (confirmed) |
| `Anthropic`, `AsyncAnthropic` | 600 s, connect 5 s | 2 | 600 s (confirmed, sync and async) |
| `ChatOpenAI` | none | 2 | none (confirmed, sync and async) |
| `ChatGroq` | none | 2 | none (confirmed, sync and async) |
| `ChatAnthropic` | none | 2 | none (confirmed: sync, async and both kinds of stream) |
| LangChain `OpenAI`, `AzureOpenAI`, `OpenAIEmbeddings`, `AzureOpenAIEmbeddings` | none | 2 | none on the SDK client (confirmed, sync and async) |

- Source: `openai/_constants.py`, `groq/_constants.py`, `anthropic/_constants.py`,
  `langchain_anthropic/chat_models.py`.
- In all three SDKs an explicit `timeout=None`, on the client or on a call, switches the limit off.
- LangChain's `request_timeout` (alias `timeout`) defaults to `None` and is always passed to the
  SDK client. The SDK treats that as an explicit `None`, so its own default does not apply. This is
  why rule 1 rates LangChain higher than the plain SDKs.
- `ChatOpenAI` also sets TCP keepalive options, which can detect a dead connection, and a
  120-second gap limit between chunks on async streams. Neither limits a slow but live request.
- The SDK timeouts apply to each attempt and each wait for data, not to the whole call. "About 30
  minutes" (OpenAI and Anthropic) and "about 3 minutes" (Groq) are three attempts at the default.
- An SDK client given an `http_client` uses that client's timeout, unless it equals httpx's default
  of 5 s, which is taken as not set. So a plain `httpx.Client()` leaves the SDK's own default: 600 s
  for OpenAI, 60 s for Groq (`openai/_base_client.py` and `groq/_base_client.py`; confirmed by
  building the clients). Groq takes only `httpx` clients, OpenAI takes `httpx` and `httpx2` ones,
  and Anthropic only `httpx2` ones: it raises `TypeError` for an `httpx` client. Airworthy reports
  the missing timeout for a client that is plainly `httpx.Client()` or `httpx.AsyncClient()` (or, for
  OpenAI and Anthropic, the `httpx2` ones) with no `timeout`. An explicit 5 s on the `http_client` is
  still counted as a limit, although the SDK ignores it.
- `timeout` is accepted by the client, `with_options` and each call. In LangChain it is accepted by
  the constructor, `init_chat_model`, `.bind()` and `invoke`.

### Anthropic

Confirmed with a fake key and a transport that answers inside the process:

- While a streamed answer is read, the default wait for data is 300 s instead of 600 s
  (`anthropic/_base_client.py`). An explicit timeout replaces both.
- A call that is not streamed and has `max_tokens` above 21,333 raises `ValueError` ("Streaming is
  required...") before anything is sent. The limit is lower, 8,192, for some Claude Opus 4 and 4.1
  models. This check runs only while the client has the default timeout. With any explicit timeout,
  on the client or the call, or with `None`, the request is sent. So once a fix adds a timeout, such
  a call no longer fails at once, but may run into the time limit.
- `ChatAnthropic` passes `timeout=None` to its client unless one is set, as `timeout` or
  `default_request_timeout`. A timeout of 0 or less is ignored, and the SDK's 600 s applies.
- `ChatAnthropic` makes its SDK client when it is first used, not when it is created. A
  `default_request_timeout` set in between applies, also when it is `None`. One set after the first
  use has no effect, for sync and async calls alike (confirmed). The model has no field called
  `timeout`, so `model.timeout = 45` raises `ValueError`. `ChatOpenAI` makes its client at once, so
  a later `request_timeout` has no effect (confirmed).
- An `http_client` with a timeout of its own is honoured if the model has none. With `client` or
  `async_client`, the model's own timeout and retries are ignored and those of the client apply.
  Rule 1 then says that the timeout could not be checked.
- `ChatAnthropic` also stops an async stream if it does not open, or nothing arrives, for 120 seconds
  (`stream_chunk_timeout`). Rule 1 does not count this, as for `ChatOpenAI`.

`AnthropicBedrock`, `AnthropicVertex` and the other clients for clouds were not checked.

### litellm

For `litellm.completion` and `litellm.acompletion`:

| Setting | 1.60.0 | 1.111.1 and 1.116.0 |
|---|---|---|
| No timeout, or `timeout=None` | 600 s | 600 s (in 1.116.0, 6,000 s for `a2a/` agents) |
| `request_timeout` on the call | used if `timeout` is not set | the same |
| `timeout=0` | 600 s | kept as 0 |
| `litellm.request_timeout`, `REQUEST_TIMEOUT` | ignored | used if the call sets no timeout |
| `stream_timeout` on the call | ignored | used for streamed answers |
| `httpx.Timeout(None)` | no limit for OpenAI, Azure and Bedrock, 600 s for others | no limit for providers that accept it, 600 s for others |

- Source: `litellm/main.py`, and in the newer versions `litellm/litellm_core_utils/completion_timeout.py`.
- The limit applies to each attempt. Retries differ by provider: 2 were found for OpenAI and none for
  Anthropic.
- Rule 1 says "could not be checked" where the versions differ, because the one an app uses is not
  known.
- Every error that litellm raises for a provider is based on the matching class in `openai`. So
  `litellm.APIError` is one error beside `RateLimitError` and `Timeout`, while `openai.APIError`
  includes them all (`litellm/exceptions.py`).
- `success_callback` is accepted on the call in all three versions, `callbacks` only in the newer
  ones.

### Waiting for a future

Read in Python 3.12's `concurrent.futures`:

- `Future.result(timeout=20)` raises `TimeoutError` in the code that waits. It does not stop the thread,
  which goes on until the AI call ends. `cancel()` has no effect on work that has started.
- `Executor.__exit__` calls `shutdown(wait=True)`, which joins the threads. So after a time-out inside
  `with ThreadPoolExecutor() as pool:`, the error leaves the block only when the AI call has ended.
  `shutdown(wait=False)` does not wait.
- Python joins the threads of every executor when it exits, so a script cannot end before the call does.

So rule 1 credits the limit only if the executor is made outside a `with` block and is not shut down
with a wait in the same function. This is the same credit that `asyncio.wait_for` gets around
`asyncio.to_thread`, which also leaves its thread running. `asyncio.run_coroutine_threadsafe(...)` returns
the same kind of future but has no executor, so its `result(timeout=...)` counts.

## Output token limits

No limit is set by default in the OpenAI and Groq clients, apart from the two noted below the table.

| API | Parameter used in fixes | Also accepted |
|---|---|---|
| OpenAI Chat Completions | `max_completion_tokens` | `max_tokens` (deprecated, not for o-series models) |
| OpenAI Responses | `max_output_tokens` | |
| Groq Chat Completions | `max_completion_tokens` | `max_tokens` (deprecated) |
| `ChatOpenAI` | `max_tokens` (sent as `max_completion_tokens`) | `max_completion_tokens` |
| `ChatGroq` | `max_tokens` | `max_completion_tokens`, with a warning, through `model_kwargs` |
| OpenAI Assistants runs | `max_completion_tokens` | |
| OpenAI Completions (older API) | none offered | `max_tokens` |

- For an Assistants run the limit covers every turn of the run. A run that reaches it ends with the
  status `incomplete`.
- The older Completions API applies a default of its own, which the installed library does not state.
  A call that leaves `max_tokens` out is therefore listed as "could not be checked".
- LangChain's `OpenAI` and `AzureOpenAI`, which use that API, set `max_tokens` to 256 themselves, so
  rule 3 does not apply to them.

Rule 3 does not apply to Anthropic:

- `messages.create`, `parse`, `stream` and `tool_runner` require `max_tokens`. Without it, `create`
  raises `TypeError` before anything is sent (confirmed). So does `None`, while the client has its
  default timeout. Each request in a batch needs a limit too.
- `ChatAnthropic` fills in `max_tokens` if it is left out or `None`. It uses the model's own maximum
  from the package's list, which is 64,000 or 128,000 for the models it knows, and 4,096 for any
  other (confirmed).

litellm takes `max_tokens` and `max_completion_tokens`, and passes both on for OpenAI and Groq:

- For Anthropic's models it fills in a limit: 4,096 in 1.60.0, and the model's own maximum in the
  newer versions. So rule 3 does not apply to them, as for `ChatAnthropic`.
- It sets none for OpenAI, Azure OpenAI and Groq. Other providers were not checked, so a finding for
  them is "possible".

## Other AI calls

These calls are followed for timeouts, error handling and logging. They have no argument that limits
the length of an answer, so rule 3 leaves them alone. The signatures were read from openai 3.76.1.

- `images.generate`, `edit` and `create_variation`
- `audio.speech.create`, `audio.transcriptions.create` and `audio.translations.create`
- `embeddings.create`, `moderations.create`, `videos.create` and `create_and_poll`
- `submit_tool_outputs` on an Assistants run, and its polling and streaming forms, because the limit
  is set when the run is created
- LangChain's `embed_query` and `embed_documents`, and their async forms

A test checks that every method listed in `analysis.py` exists in the installed OpenAI library and
accepts the limit that a fix would add. Another checks the Anthropic methods, and that they require one.

From anthropic 2.25.0, these are followed: `messages.create`, `parse` and `stream`, the same under
`beta.messages`, `beta.messages.tool_runner`, and `messages.batches.create`. `count_tokens` and
`models.list` generate nothing, so they are not counted as AI calls. This version has no
`completions.create`. A call to it, to `beta.messages.thread`, or to managed agent sessions,
deployments and dreams is listed as "could not be checked".

## Tracing for the whole app

Read on 1 January 2027 in the source of the published packages, which were not installed or run. Rule 4
credits an instrumentor only with the calls in this table.

| Package and version | Class | Records |
|---|---|---|
| `openinference-instrumentation-openai` 0.1.81 | `openinference.instrumentation.openai.OpenAIInstrumentor` | every request of `OpenAI`, `AsyncOpenAI` and the Azure clients (it replaces `request`) |
| `openinference-instrumentation-groq` 0.1.47 | `openinference.instrumentation.groq.GroqInstrumentor` | `chat.completions.create` |
| `openinference-instrumentation-anthropic` 3.4.3 | `openinference.instrumentation.anthropic.AnthropicInstrumentor` | `messages` and `beta.messages`: `create`, `parse`, `stream` |
| `openinference-instrumentation-langchain` 0.1.94 | `openinference.instrumentation.langchain.LangChainInstrumentor` | everything that runs with LangChain callbacks |
| `opentelemetry-instrumentation-openai` 0.64.2 | `opentelemetry.instrumentation.openai.OpenAIInstrumentor` | `create` and `parse` of chat completions and responses, `completions.create`, `embeddings.create` |
| `opentelemetry-instrumentation-openai-v2` 2.4b0 | `opentelemetry.instrumentation.openai_v2.OpenAIInstrumentor` | `chat.completions.create`, `embeddings.create` |
| `opentelemetry-instrumentation-groq` 0.64.2 | `opentelemetry.instrumentation.groq.GroqInstrumentor` | `chat.completions.create` |
| `opentelemetry-instrumentation-anthropic` 0.64.2 | `opentelemetry.instrumentation.anthropic.AnthropicInstrumentor` | `messages` and `beta.messages`: `create`, `stream` |
| `opentelemetry-instrumentation-langchain` 0.64.2 | `opentelemetry.instrumentation.langchain.LangchainInstrumentor` | everything that runs with LangChain callbacks |

- The two LangChain classes differ in one letter: `LangChain` in OpenInference, `Langchain` in
  OpenTelemetry.
- All of them replace methods on the library's classes, so clients made earlier are covered too. What
  counts is that `instrument()` runs before the call. The OpenAI ones do not touch the `groq` package, and
  the LangChain ones do not record calls made directly on an SDK client. LangChain's embeddings have no
  callbacks, so they are not recorded either.
- A LangChain model uses its provider's SDK, so an SDK instrumentor may record its calls. This was not
  followed through, so rule 4 marks such a call "possible".
- litellm sends the requests for OpenAI and some other providers through the `openai` package, but not
  for all, and it does not use the `groq` or `anthropic` packages. So with an OpenAI instrumentor, rule 4
  marks a litellm call "possible". Instrumentors of litellm itself were not read, so they give the same.
- `instrument()` alone keeps nothing. Until a tracer provider is set, `opentelemetry-api` 1.46.2 hands
  out a tracer whose spans do nothing, and `TracerProvider` of `opentelemetry-sdk` 1.46.2 starts with no
  span processor, so its spans go nowhere. That is why rule 4 also looks for an exporter.
  `phoenix.otel.register()` (`arize-phoenix-otel` 0.17.5) always adds one, and sets the provider for the
  whole app unless `set_global_tracer_provider=False`. A processor added to that provider later takes the
  place of its own, so the calls are then credited only if the new one plainly exports.
- Only the first `set_tracer_provider` counts, and a second `instrument()` does nothing.
- `uninstrument()`, `suppress_tracing`, `suppress_instrumentation`, a sampler and the variables
  `OTEL_SDK_DISABLED` and `OTEL_TRACES_SAMPLER` can all leave calls out.
- If the installed version of a library does not suit the instrumentor, `instrument()` logs an error and
  does nothing.

## Agent step limits

| Agent | Default |
|---|---|
| `langchain.agents.create_agent` | `recursion_limit` 9,999 (`langchain/agents/factory.py`) |
| LangGraph graphs, `create_react_agent` | 10,007, or `LANGGRAPH_DEFAULT_RECURSION_LIMIT` |
| Either of these in a batch, a chain, `with_fallbacks`, `astream_events` or `astream_log` | 25 (`langchain_core/runnables/config.py`) |
| Anthropic's `tool_runner` | no limit unless `max_iterations` is set (`anthropic/lib/tools/_beta_runner.py`) |
| `AgentExecutor` | Not checked: it is in `langchain-classic`, which was not installed |

`langchain-core` fills in its own default of 25 when it prepares the config for a batch or for a
step in a chain. The agent receives that 25 as if you had asked for it. Confirmed by reading the
limit inside a running agent and graph with a fake model:

| How the agent is run | Limit that applies |
|---|---|
| `agent.invoke(x)` | 9,999 |
| `agent.with_config(recursion_limit=50).invoke(x)` | 50 |
| `agent.batch([x])`, `(prepare \| agent).invoke(x)` | 25 |
| `agent.with_config(recursion_limit=50).batch([x])` | 25: the 50 is lost |
| `(prepare \| agent.with_config(recursion_limit=50)).invoke(x)` | 25: the 50 is lost |
| `agent.batch([x], config={"recursion_limit": 50})` | 50 |
| `(prepare \| agent).with_config(recursion_limit=50).invoke(x)` | 50 |

`RunnableParallel`, `RunnableBranch`, `RunnablePassthrough.assign` and `RunnableWithMessageHistory`
also hand on a limit of 25 or just below it (confirmed with a step that records its config).

So rule 8 does not flag an agent that is only run where 25 applies, because that is a practical
limit. It gives a Minor finding where a limit set with `with_config` is lost.

Middleware, confirmed with a fake model that never stops asking for tools:

- `ModelCallLimitMiddleware` stops the run with either `exit_behavior`.
- `ToolCallLimitMiddleware` stops it only with `exit_behavior="end"` or `"error"`, which raises
  `ToolCallLimitExceededError`. The default, `"continue"`, refuses further tool calls but lets the
  model keep asking until the recursion limit. With `tool_name` set, the agent can still loop using
  other tools, so rule 8 marks that "possible".

The older chains, such as `RetrievalQA` and `LLMChain`, are in `langchain-classic`, which was not
installed. They are recognised by name and by the model they are given, and their own defaults were
not checked. The same goes for the older import paths `langchain.chat_models` and `langchain_community`.

Because the `AgentExecutor` default was not checked, rule 8 only flags an explicit
`max_iterations=None`.
