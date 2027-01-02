# Airworthy

Airworthy reads the code of a Python GenAI app, looks for ten missing production safeguards,
grades the app from A to F and proposes fixes. It works offline, uses no AI and never runs the
code it scans.

It supports the OpenAI SDK, the Groq SDK, the Anthropic SDK, LangChain (including LangGraph agents)
and litellm's `completion` and `acompletion`. LangChain models are fully checked only if they are
OpenAI, Azure OpenAI, Groq or Anthropic ones. See [Supported LangChain
models](#supported-langchain-models).

> **Early version.** Commit or back up your project before you run `airworthy fix`. Review each
> change, and run your own tests afterwards. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Setup

Needs Python 3.11 or later.

```
python -m venv .venv
source .venv/Scripts/activate        # Git Bash. PowerShell: .venv\Scripts\Activate.ps1
pip install -e .                     # the tool
pip install -e ".[dev]"              # also needed for the demo and the tests
```

## Use

```
airworthy scan PATH                  # terminal summary and an HTML report
airworthy scan PATH -o report.html   # choose where the report goes
airworthy scan PATH --pdf report.pdf # save the report as a PDF instead
airworthy fix PATH                   # review fixes one at a time
airworthy fix PATH --only timeout --timeout 20
airworthy fix PATH --only tokens --max-tokens 1500
```

The report is written to `airworthy-report.html` in the current folder unless you choose another
place. An existing file is replaced only if it is an earlier Airworthy report.

The report is one page that works offline and can be printed on A4. It starts with a plain answer, the
score on a scale of the grades, and what to do first. It then lists everything to do, in order, with the
points that each check costs today. Next, it asks each of the ten checks as a question, with the results
below, shows how 100 points became the score, line by line, and describes each finding.

- **Pass:** nothing was found in the code that was checked. It is not a guarantee.
- **Gap:** a safeguard is missing.
- **Possible:** it may be a gap. A person needs to confirm it, and it costs half the points.
- **Not checked:** some or all of it is out of sight or could not be read.

Each finding has a [level](#levels), and is marked "Easy fix" if `airworthy fix` would offer the change, or
"Needs a developer" if not, with the reason if there is one to give.

The report shows the `airworthy fix` command. A relative path, such as `apps/shop`, is shown as you typed
it. For a path that is absolute, starts with `~` or contains `..`, only the last folder or file name is
shown, so the folders around the project, which may hold your user name, stay out of the report. Names of
files and folders inside the project are always shown.

`--pdf` needs Microsoft Edge, Chrome or Chromium on the computer. It runs the browser without a window,
with a temporary profile and no network access. Add `-o` to get the HTML report as well. An existing PDF is
replaced only if Airworthy made it and it has not been changed since, for example by adding notes. If no PDF
can be made, open the HTML report in a browser and print it. A Chromium installed as a snap may not be able to
read the temporary files.

## Demo script

The sample app, `examples/messy_app`, is a small support helper for an invented bookshop. Its
customers are made up and its key is fake. Work on a copy so the original stays messy. Delete the
`demo` folder first if you have run this before.

```
mkdir demo
cp -r examples/messy_app demo/messy_app
```

1. **It works, so what is wrong?** Run it with a fake AI: no network, no key.
   `python examples/run_with_fake_ai.py demo/messy_app`
2. **Scan it.** Open `demo/before.html` and start with the answer, the score and the main reasons.
   `airworthy scan demo/messy_app -o demo/before.html`
3. **Fix it.** Answer `y` to accept each change, or press Enter to decline.
   `airworthy fix demo/messy_app`
4. **It still works, and now each AI call leaves a record** without prompt or answer text.
   `python examples/run_with_fake_ai.py demo/messy_app`
5. **Errors stay private too.** Every request now fails with a message that repeats the prompt.
   The app stops, because one call has no error handling (rule 2), but the `ai_call` records hold
   only the error type and status.
   `python examples/run_with_fake_ai.py demo/messy_app --fail`
6. **Scan again.** The grade goes from F to D. It cannot go higher while the key is in the code.
   `airworthy scan demo/messy_app -o demo/after.html`
7. **Compare with a well-built app**, which gets an A.
   `airworthy scan examples/tidy_app -o demo/tidy.html`

## The ten rules

| # | Rule | Level | Automatic fix |
|---|---|---|---|
| 1 | No explicit timeout | Serious for LangChain or `timeout=None`, Significant for OpenAI, Anthropic and litellm, Minor for Groq | Yes |
| 2 | Failed AI calls not handled | Serious, or Significant if errors are silently ignored | |
| 3 | No limit on answer length | Significant | Yes |
| 4 | AI call not logged | Moderate | Yes |
| 5 | Secret written in code | Urgent | |
| 6 | Prompts scattered through the code | Housekeeping | |
| 7 | Model name repeated across files | Housekeeping | |
| 8 | Agent loop with no step limit | Serious or Significant, Minor if a limit is set but not used | |
| 9 | Possible personal data in prompts or logs | Significant, always "possible" | |
| 10 | No tests of answer quality | Moderate | |

Findings that cannot be settled by reading the code are marked "possible". This includes a missing
timeout on a client that no call could be linked to, and a setting whose default is `None` in a
settings class. Levels for rules 1 and 8 follow each library's real defaults, listed with versions in
[docs/library-defaults.md](docs/library-defaults.md).

### Levels

| Level | What it means | Points |
|---|---|---|
| Urgent | A key or password appears to be in the code; deal with it today. | 20 |
| Serious | The app can hang, crash or run on without a stop. | 10 |
| Significant | Long waits, large bills or exposed personal details are plausible. | 5 |
| Moderate | The app may work, but the team could not see or measure a problem. | 5 |
| Minor | A limit exists, but it is not the one you chose. | 2 |
| Housekeeping | Nothing is failing; this makes later changes safer. | 2 |

A level says what is at stake, not how certain the finding is. That is what "possible" is for.

### Details of the rules

- **Rule 1:** a limit set around an async call, such as `asyncio.wait_for` or `asyncio.timeout`,
  counts as a timeout. So does `future.result(timeout=...)` for a call given to an executor, but only if
  the code that waits is then free to go on. Leaving a `with ThreadPoolExecutor()` block, or calling
  `shutdown()`, waits for the AI call anyway, so the finding stays. If this is not plain, the finding is
  "possible".
- **Rule 2:** catching an error, logging it and raising it again counts as handled, unless every
  caller can be seen and none of them catches it. Raising it again without logging it does not
  count. For streamed answers, the place where the stream is read is checked too, because errors can
  occur part-way through.
- **Rule 2, graphs:** errors handled inside the nodes of a LangGraph graph count for `graph.invoke(...)`
  and `graph.ainvoke(...)` if all of these can be seen. Otherwise the call is judged by the code around it
  alone, and the finding is "possible":
  - the graph is built in one function or file, as for rule 8 below, and its nodes and path functions are
    functions of the project
  - every failed AI call that they can reach is either dealt with there, or ends in an error that the code
    around `graph.invoke` catches, in the same function. An error that is caught and ignored does not count
  - every object, function and error type on the way can be followed. An AI call on an object that cannot
    be followed counts only inside `except Exception`.
- **Rule 3:** the Anthropic SDK does not make a call without `max_tokens`, and `ChatAnthropic`
  always sets a limit itself, so this rule does not apply to them.
- **Rule 4:** a call whose failures are logged but whose successes are not is still reported. Any
  finding of this rule is "possible" if there is a log line anywhere in the same file, if the app
  imports a tracing library such as Langfuse or OpenTelemetry, if the call's LangChain callbacks
  cannot be followed, if its SDK client cannot be traced, or if it runs a LangGraph graph.
- **Rule 4, tracing for the whole app:** the OpenInference and OpenTelemetry instrumentors for OpenAI,
  Groq, Anthropic and LangChain, as in `OpenAIInstrumentor().instrument()`, count as logging for the
  calls they record. For that, all of these have to be plain from the code. Otherwise the finding is
  "possible":
  - a tracer provider with an exporter is set up, with Phoenix's `register()` or with OpenTelemetry's
    `TracerProvider` and `add_span_processor`. Without one, nothing is recorded
  - both steps run before the AI call, each time and in every script that can reach the call. They may
    be in a function, if it is plainly called
  - nothing switches tracing off, such as `uninstrument()`, `suppress_tracing` or a sampler.
- **Rule 5:** only complete, random-looking keys in known formats are confirmed, and only outside test
  files. Everything else is "possible", including a complete key in a test. Placeholders, such as
  `api_key="ollama"` for a local server, are not reported.
- **Rule 7:** constants and `os.getenv` defaults count too. A name that looks like a key or password
  is reported but not shown.
- **Rule 8:** Anthropic's tool runner needs `max_iterations`, because the library sets no limit. If
  the code that reads it may stop it, for example with `break`, the finding is "possible". In a
  hand-written loop, a pause does not count as an end if only failed attempts lead to another turn.
- **Rule 8, graphs:** a LangGraph graph is reported, as "possible", unless it can be seen that it
  never leads back to an earlier node. For that, all of these have to hold:
  - the graph is built in one function or file, which only adds to it and compiles it
  - no edge is added under a condition, and every destination is written out where the edge is added,
    or returned as plain text by a path function in the same file
  - every node is a lambda or an undecorated function of the project, and returns only a dictionary
    or plain value written in place, so it cannot return a `Command`
  - the app does not call `invoke`, `stream` or similar on an object from a package that Airworthy does
    not know, because that may be a graph that chooses where the outer one goes next.
- **litellm:** `timeout=None` counts as not set, because litellm then uses its default of 10 minutes.
  `litellm.APIError` does not include rate limits or timeouts, so rule 2 counts it as catching only
  some errors; `openai.APIError` includes them all. Rule 3 does not apply to Anthropic's models, for
  which litellm sets a limit itself, and is "possible" if the provider cannot be told from the model
  name. Callbacks count for rule 4 only if they are plainly set before the call. `set_verbose` does
  not count.

### Supported LangChain models

Rules 1 and 3 check the timeout and answer length limit of these classes:

- `ChatOpenAI`, `AzureChatOpenAI`, `OpenAI` and `AzureOpenAI`. The last two limit answers themselves
- `ChatGroq`
- `ChatAnthropic` from `langchain_anthropic`, for the timeout only, because it always limits answers
  itself
- `OpenAIEmbeddings` and `AzureOpenAIEmbeddings`, for the timeout only
- `init_chat_model` and `create_agent`, if they are given an OpenAI, Groq or Anthropic model name.

Models of other providers, such as `ChatOllama`, `ChatGoogleGenerativeAI` and `ChatBedrock`, and
Anthropic's older `AnthropicLLM`, are recognised, but their defaults have not been verified. The
report names the class under "Could not be checked" instead of guessing. A LangChain chain or agent
built on one is still checked for error handling, logging and the other rules. A call made on the
model itself, or on a `prompt | model` chain, is only listed. Rule 7 counts their model names.

### Could not be checked

Sometimes a setting is out of sight: the client comes from another package, is passed in as a
parameter by a caller that cannot be seen, or gets its options through `**options` that cannot be
followed. A dictionary is followed if
it is made in the same function, returned by a project function, or passed in by callers that can all
be seen, and nothing may change it out of sight. If only some ways through the code set an option, the
finding is marked "possible". Sometimes a whole AI call cannot be followed, so
its error handling and logging are out of sight too. Airworthy does not call that a gap, because the
safeguard may well be there. It lists each one under "Could not be checked" in both reports, and
limits the grade to B, because it is not a clean result either. A client created in another file of
the project is followed.

### Tests, links and skipped folders

- Everything in a `test` or `tests` folder counts as a test, and so does `conftest.py`. Files named
  like `test_x.py`, `x_test.py` or `eval_x.py`, and files in an `evals` or `evaluation` folder,
  count only if they contain an `assert`, a `test_` function or a test library.
- Tests are checked only for secrets. The report names those that make AI calls. To check one as
  part of the app, scan that file by itself.
- Links to files and folders are not followed. The report names them, and any skipped folders, such
  as `.venv` and `build`.

## How the grade works

Each app starts at 100 and loses points for every finding:

- Urgent 20, Serious 10, Significant and Moderate 5, Minor and Housekeeping 2. A "possible" finding costs half.
- One rule can cost at most twice its most expensive finding, so one repeated issue does not
  decide the grade.
- **A** is 95 or more, **B** 80, **C** 65, **D** 40 and **F** below 40.
- A confirmed key in the code limits the grade to D, however many other fixes are made.
- Any other finding rated Urgent or Serious, even a possible one, limits the grade to B. That includes a key
  in a test file, which costs 10 points instead of 20.
- Settings and safeguards that could not be checked cost no points, but limit the grade to B, and
  the verdict says so if the app would otherwise have had an A.
- If any file or folder could not be read, the grade is limited to C and the report says so.
- If no supported AI calls were found, the app is not graded.

The weights are a judgement, not a measurement. Use the grade to start a conversation and compare
an app with its own earlier scans, not to rank teams.

## What the fixes do

Each change is shown as a diff and applied only if you answer `y`. No answer means no change.
Comments, formatting, encoding and line endings are kept, and a file that changed after the scan is
not overwritten. A change is refused if the result would not compile.

Diffs hide likely secrets and personal data. A change inside hidden text is refused.

- **Timeout:** 60 seconds, or 30 for Groq. By default, the libraries retry twice, so the longest
  wait is about three times that. Reasoning models and long answers may need more; use `--timeout`
  to change it.
- **Answer length:** for OpenAI and Groq models only, also through litellm. 2,048 tokens, 8,192 for
  known reasoning models and 4,096 if the model is not recognised. These are starting points. Too
  tight a limit cuts answers off, and a reasoning model can spend the whole limit thinking and
  return an empty answer.
- **Logging:** copies one file, `airworthy_log.py`, into the app and passes AI calls through it. It
  needs only the standard library, so the app does not depend on Airworthy. It records model, time
  taken, tokens, error type and status code. For Anthropic, the input tokens include those written
  to or read from the prompt cache, as they do for OpenAI. It does not record prompts, answers or
  error messages, which can repeat a prompt or key. Records go to the `airworthy.calls` logger, or
  to stderr while the app has no logging set up. If the app has already loaded LangChain, its own
  usage counter gives the tokens used inside chains and agents. The file never imports LangChain
  itself.

If a file may be run as a script or imported from a package, the import is added twice, inside `try`
and `except ImportError`, so that it works both ways.

These are listed for you to change by hand:

- streaming calls, batches and Anthropic's tool runner, although their client can still be given a
  timeout
- clients that cannot be traced, or that may be either sync or async
- token limits for Azure or custom servers
- files whose import layout is unclear
- logging for a file ending in `.PY` in a subfolder, unless it is run as a script, because only Windows
  can import it.

Read-only files, files in an encoding that cannot be written back exactly, and files with more than
about 300 levels of nesting (such as 300 strings joined with `+`) are left alone. At about 3,000
joined strings, a file cannot be scanned either, and is listed as not read.

## Limitations

- It reads code; it does not observe the app. A good grade means these ten gaps were not found. It
  does not show that the app is secure, accurate or compliant.
- Only Python files (`.py` and `.pyw`) are read. Keys in `.env`, notebooks, YAML or version history
  are not found, and settings made in gateways, proxies or environment variables are not seen.
- Only the OpenAI SDK, Groq SDK, Anthropic SDK, LangChain and litellm are recognised, and only the
  LangChain models [listed above](#supported-langchain-models) are fully checked. AI calls through
  these are listed under "Could not be checked":
  - model providers: Amazon Bedrock and its agents (`boto3`, `aioboto3`, `aiobotocore`), `google-genai`,
    `google.generativeai`, `vertexai`, `azure-ai-inference`, `mistralai`, `cohere`, `ollama` and
    `huggingface_hub`
  - `transformers`, for its pipelines and `generate`
  - agent frameworks: OpenAI Agents SDK, CrewAI, AutoGen, LlamaIndex, Pydantic AI, DSPy, Google ADK,
    Claude Agent SDK, Semantic Kernel and Haystack
  - requests sent with `requests` or `httpx` to the address of a well-known AI service, or to Ollama's
    port 11434
  - all of litellm except `completion` and `acompletion`, such as its `Router`, `responses` and
    `embedding`
  - the timeouts of Anthropic's clients for other clouds, such as `AnthropicBedrock` and
    `AnthropicVertex`, and calls to its managed agent sessions, message threads and older
    `completions.create`.

  Calls through any other library are not mentioned. The report also lists files that import a supported library but show no
  call that could be followed. A file that only names a client as a type counts if it is an
  Anthropic client and the file passes it somewhere that cannot be followed.
- Clients passed in as parameters, and models passed to agents, are checked where they are created,
  but only if every caller can be followed. Otherwise they are listed as "could not be checked". If
  callers pass different clients, or the client is kept in Streamlit's `session_state`, a missing
  timeout is marked "possible". A LangChain model that is passed in and run directly, as in
  `llm.invoke(q)`, is followed only if the parameter has a type such as `ChatOpenAI`.
- `**options` that cannot be followed, such as a global or `self.options` dictionary, are listed as
  "could not be checked". A call that takes them may also turn streaming on without this being seen.
- Error handling is traced through callers, and for coroutines, tasks and LangChain streams to the
  place where they are awaited or read. A method call counts only if the object can be traced to its
  class. Otherwise the finding is marked "possible". A decorator is seen through only if the project
  defines it and it plainly runs the function and returns its result. Framework-level handlers, such
  as web middleware, are not seen, so check findings marked "possible".
- Any log line in the function that makes a call, or in a decorator from the same project, counts as
  logging, even if it records little, unless it is in an `except` block. Lines there record only
  failures, so if there are no others, the call is still reported. Any LangChain callback counts.
- Personal data is guessed from names such as `email` and from email addresses in text. It will miss
  some cases and flag some harmless ones.
- Secrets are matched by known key formats, by names such as `api_key`, after the word "Bearer" and
  in addresses such as `postgres://user:password@host`. Others can be missed, and can then show in a
  diff, so check any output before you share it.
- A test that calls an AI function and checks the result counts as an answer test. Whether it is a
  good one is for you to judge.
- Large apps are not scored relative to their size.
- Library defaults were checked for one set of versions. Older versions may differ.

## Development

`python -m pytest` runs the tests. Source is in `src/airworthy`:

- `source.py` reads the files, and `analysis.py` finds AI calls. `later.py` follows coroutines and
  streams to where they are awaited or read.
- `other_libraries.py` finds AI calls made through libraries that are not supported, which are listed in
  `library_calls.py`. `http_calls.py` finds requests sent straight to an AI service.
- `litellm_rules.py` holds rules 1 and 3 for litellm, and `litellm_calls.py` reads its settings.
- `call_rules.py` and `project_rules.py` hold the rules. They use `values.py` for the values of
  settings, `passed.py` for clients passed as parameters, `reach.py` for the clients that a changed
  setting may belong to, `deadlines.py` and `futures.py` for limits set around a call, `tracing.py` for
  tracing of the whole app, `loops.py` for hand-written agent loops, `graphs.py` for LangGraph graphs and
  `node_errors.py` for errors inside their nodes.
- `privacy.py` keeps secrets and personal data out of the output, and `grading.py` works out the
  score.
- `report_text.py` writes the terminal summary, and `report_html.py` the HTML report, with its styles in
  `report_style.py`. `report_pdf.py` saves it as a PDF.
- `fixer.py` makes the changes, and `layout.py` decides where the logging file goes.

## Related work

- [production-ai-readiness](https://github.com/uzairkhatri/production-ai-readiness): production
  readiness for AI applications.
- [Semgrep](https://semgrep.dev): a static analysis tool with AI best-practice rules.
- [ShipReady](https://github.com/TalhaJadoon123/shipready): readiness checks before shipping.
- SpecDetect4LLM: research on detecting code smells in applications that use LLMs
  ([arXiv 2512.18020](https://arxiv.org/abs/2512.18020),
  [arXiv 2605.22976](https://arxiv.org/abs/2605.22976)).

## Licence

[MIT](LICENSE).
