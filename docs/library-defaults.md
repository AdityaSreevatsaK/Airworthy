# Library defaults behind the rules

The wording and severity of rules 1, 3 and 8 depend on what each library does when a setting
is left out. These values were read from the source of the installed packages and, where noted,
confirmed by creating a request with a fake key and inspecting it before anything was sent.

Checked on 24 December 2026 with Python 3.12.4:
openai 3.76.1, groq 1.7.0, langchain 1.7.1, langchain-core 1.9.6, langchain-openai 1.8.11,
langchain-groq 1.2.1, langgraph 1.3.6. Defaults change between versions, so check again when
upgrading.

## Timeouts and retries

| Client | Timeout when not set | Retries | Timeout on the request |
|---|---|---|---|
| `OpenAI`, `AsyncOpenAI` | 600 s, connect 5 s | 2 | 600 s (confirmed) |
| `Groq`, `AsyncGroq` | 60 s, connect 5 s | 2 | 60 s (confirmed) |
| `ChatOpenAI` | none | 2 | none (confirmed, sync and async) |
| `ChatGroq` | none | 2 | none (confirmed, sync and async) |
| LangChain `OpenAI`, `AzureOpenAI`, `OpenAIEmbeddings`, `AzureOpenAIEmbeddings` | none | 2 | none on the SDK client (confirmed, sync and async) |

- Source: `openai/_constants.py`, `groq/_constants.py`.
- In both SDKs an explicit `timeout=None`, on the client or on a call, switches the limit off.
- LangChain's `request_timeout` (alias `timeout`) defaults to `None` and is always passed to the
  SDK client. The SDK treats that as an explicit `None`, so its own default does not apply. This is
  why rule 1 rates LangChain higher than the plain SDKs.
- `ChatOpenAI` also sets TCP keepalive options, which can detect a dead connection, and a
  120-second gap limit between chunks on async streams. Neither limits a slow but live request.
- The SDK timeouts apply to each attempt and each wait for data, not to the whole call. "About 30
  minutes" (OpenAI) and "about 3 minutes" (Groq) are three attempts at the default.
- `timeout` is accepted by the client, `with_options` and each call. In LangChain it is accepted by
  the constructor, `init_chat_model`, `.bind()` and `invoke`.

## Output token limits

No limit is set by default in any of these clients, apart from the two noted below the table.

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
accepts the limit that a fix would add.

## Agent step limits

| Agent | Default |
|---|---|
| `langchain.agents.create_agent` | `recursion_limit` 9,999 (`langchain/agents/factory.py`) |
| LangGraph graphs, `create_react_agent` | 10,007, or `LANGGRAPH_DEFAULT_RECURSION_LIMIT` |
| Either of these in a batch, a chain, `with_fallbacks`, `astream_events` or `astream_log` | 25 (`langchain_core/runnables/config.py`) |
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
limit. It gives a low finding where a limit set with `with_config` is lost.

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
