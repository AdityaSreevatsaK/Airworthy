# Known issues and status

Last updated 2 January 2027.

**Status:** this is an early version. The sample demo works (F 4, 13 accepted fixes, D 44, and A for
the tidy app), and all 943 tests pass. The original acceptance set was not found, so it was rebuilt
on 31 December 2026: 16 fix cases with recovered inputs and 26 new scan cases. Its results are a new
baseline, not a repeat of earlier ones. On this version, 16 of 16 fix cases and 26 of 26 scan cases
pass. One scan case was written when litellm was not supported. Its expectations for that call were
updated.

Before you run `airworthy fix` on a real project, commit or back it up. Review each change, and run
the project's own tests afterwards.

The faults listed here before, which included fixes that broke apps and scans that hung, have been
fixed. The items below are still open. The acceptance set is kept outside this repository.

## Fixes

- **Files loaded by path:** where `fix` adds the logging import inside `try` and
  `except ImportError`, it fails if the file is loaded by its path (`spec_from_file_location`) and
  its folder is not importable.
- **Older logging file:** `airworthy_log.py` from another version of Airworthy is not updated. `fix`
  says how to do it by hand.
- **Logging set up late:** `dictConfig` or `fileConfig` turns the `airworthy.calls` logger off if it
  runs after `airworthy_log` is imported. Pass `disable_existing_loggers=False` to keep the records.
- **Temporary copy left behind:** if another program holds the temporary file for longer than about
  half a second, the change is not made and a `.airworthy-*.tmp` copy of the source stays in the
  folder. Delete it by hand.
- **New error after a token limit:** `chat.completions.parse` raises `LengthFinishReasonError` when
  an answer is cut off, and `except APIError` does not catch it. This was seen in the library's
  source, not in a real call.
- **Long Anthropic calls:** the SDK refuses a call that is not streamed and has `max_tokens` above
  21,333, but only while the client has its default timeout. After a timeout is added, the call is
  sent, and may stop at that limit. Stream long answers.
- **Answer text in a log:** a custom LangChain integration that puts text without spaces, such as a
  one-word answer, in `response_metadata["model_name"]` has it logged as the model name.

## Secrets and personal data in output

Check any output before you share it. These can still be shown:

- in the diffs from `fix`, a secret with no telling name, known key format or context
- in the diffs from `fix`, a person's name that is part of a variable name or key
- a short random string used as a model name: about 12% of those with 8 characters and under 1% of
  those with 20
- short or ordinary-word parts of a secret that is joined from constants in several files
- in file and folder names, a phone number that does not start with `+` and a country code.

## Findings that are missed or wrong

AI calls:

- The OpenAI interface from before version 1, such as `openai.ChatCompletion.create`, is not
  checked. Each call is listed as "could not be checked", even if its settings are written in place.
- Calls through unsupported libraries are listed as "could not be checked" only for the libraries named
  in the README, under "Limitations". Others are not mentioned. Nor is one that is loaded with
  `importlib.import_module`, which goes for litellm too.
- Names and calls of these libraries were read from one or two versions of each. A call that another
  version names differently is listed only by its import, or not at all.
- For a library that does more than run models, a file is listed if it makes or uses something that runs
  one, such as `InferenceClient` or `Crew`. These uses are not mentioned:
  - a `transformers` model run directly, as in `model(**inputs)`, because training code does the same, or
    one loaded in one file and asked to `generate` in another
  - agents of the OpenAI Agents SDK, if no file uses its `Runner`
  - a Semantic Kernel `kernel.invoke(...)`, or a Haystack pipeline, in a file that does not make the
    model it runs. The file that makes the model is listed
  - searches with a LlamaIndex retriever, and DSPy's optimisers and `Evaluate`, by themselves
  - agents hosted on Amazon Bedrock AgentCore or Vertex AI Agent Engine.
- A file that only makes a model or agent of such a library, for another file to run, is listed too.
- An app that uses Google ADK and imports only types from `google.genai` is also listed for
  `google-genai`.
- If the project has a file with the same name as a library, such as `agents.py`, an import of a name
  that both define is taken for the project's own, wherever that file is.
- Requests sent straight to an AI service are listed only if they use `requests` or `httpx`, are plainly
  POST, and the address can be seen. Not mentioned are `aiohttp`, `urllib` and websockets, an address
  from a dictionary or a setting without a default, and models on other servers, such as llama.cpp or
  vLLM on `localhost:8000`.
- `client.chat.completions.create` on a client of `huggingface_hub` is checked as an OpenAI-style call
  that could not be traced, so its findings may be wrong.
- litellm: only `completion` and `acompletion` are checked, and only if they are called by their
  imported names. A call through a variable, an attribute or a parameter, as in
  `self.llm = litellm`, is listed as "could not be checked". So is every call if the app puts its own
  function in place of litellm's.
- litellm: three versions were read, 1.60.0, 1.111.1 and 1.116.0. Where they differ, the setting is
  listed as "could not be checked": a time limit set with `litellm.request_timeout` or
  `REQUEST_TIMEOUT`, and `stream_timeout`. Settings in the environment or in a proxy are not seen.
- litellm: `timeout=0` counts as a limit, but version 1.60.0 uses 10 minutes instead.
- In a file that imports `anthropic`, `client.messages.create(**options)` on a client that cannot be
  traced is taken for an AI call, even if it sends a text message through a library such as Twilio.
- A file that names an OpenAI or Groq client only as a type, and passes the object on to another
  package, is not listed.
- A file that names an Anthropic client only as a type is listed if it passes the object somewhere
  that cannot be followed. It is not listed if another call or client in the same file is followed,
  if a different file takes the object from a variable or attribute and passes it on, or if a method
  hands back a client it stored and the caller passes that on.
- The results of an Anthropic message batch are not followed, so requests in it that fail are not
  mentioned.
- If a client of one of these libraries is created in one project file and used in another, the
  report lists the file that imports the library, not the call.
- If one call to such a library in a file can be followed, others in that file that cannot be are not
  mentioned.
- App code in a file with a test-like name, such as `test_drive.py`, is treated as a test if it
  contains an `assert`. The report names the file if it makes AI calls.
- A call made by handing the method to a helper, as in
  `helper(client.chat.completions.create, ...)`, is not checked. It is listed as "could not be
  checked".
- `conftest.pyw` is not treated as a test file, so AI calls in it are checked as part of the app.
- In a file that imports LangChain, a call such as `stream_events` on an object of unknown origin is
  listed as "could not be checked", even if the object has nothing to do with AI.
- A client created in a base class is not followed from its subclass. It is listed as "could not be
  checked". If the subclass is in another file, a LangChain model's calls can be missed completely.
- With an annotated parameter, `client or OpenAI(timeout=20)` is also listed as "could not be
  checked".
- In a file that imports `openai`, a database call such as `survey.responses.create(...)` is taken
  for an AI call.
- LangChain tools, such as `TavilySearch(...).invoke(q)`, are listed as AI calls that could not be
  checked.
- Calls made directly on a LangChain model of another provider, as in `ChatOllama(...).invoke(q)` or
  `(prompt | ChatOllama(...)).invoke(q)`, are listed but not checked for error handling or logging.
  Older methods, such as `predict`, are not listed on these models.
- A LangChain model class from a package that Airworthy does not know, or `init_chat_model` with
  another provider's model, is listed as "could not be traced" even if it is created in plain sight.
- If one variable holds a supported model and later another provider's, every call made on it is
  listed as using an unsupported class, including those before the change.

Clients and models passed as parameters:

- They are followed only to rules 1 and 3. Error handling and logging are judged as before, and `fix`
  does not add logging to such a call.
- They are listed as "could not be checked" if a caller is out of sight, or if the function is
  decorated, shares its name with another, or is handed to other code, as in
  `Thread(target=ask, args=(client,))`. The same goes for a parameter that is given another value, as
  in `client = client or OpenAI()`, a setting changed on it, as in `client.timeout = 20`, a data class
  field, a class with subclasses, and an attribute read from outside its class, as in
  `service.client`.
- All calls of a project function are taken to be in the project, as for `**` arguments below.
- A LangChain model is followed into an agent, or into a parameter with a LangChain type. Without a
  type, a call such as `llm.invoke(q)` stays "could not be checked". So does an agent whose model is
  passed in with options added, as in `make(model.bind(max_tokens=500))`.
- Streamlit's `session_state` is followed by key, with every value the project gives that key. It is
  not followed at all if it is given another name or passed to a function, or if a key is worked out
  in any way other than a loop over a dictionary that the project writes out and does not import from
  another file. If every client kept under a key has a timeout, nothing is listed.

Settings changed after a client or model is made:

- `client.timeout = 20`, `setattr(client, "timeout", 20)` and
  `object.__setattr__(client, "timeout", 20)` are read. Other ways are not seen, so a finding can be
  wrong: `client.__setattr__(...)`, `patch.object`, writing to `client.__dict__` or `vars(client)`,
  and `setattr` under another name.
- The last change that is sure to run before a call wins. Where the order cannot be seen and the
  values disagree on whether there is a limit, the setting is listed as "could not be checked".
  That happens with changes in different functions, such as `__init__` and another method, in
  different files, or in both branches of an `if`, and with a change in one branch of an `if` when
  the call is in the other, even though that change cannot run first.
- An `if` with an `else` that both set a limit, on a client made without one, is still listed as
  "could not be checked".
- In a loop, a change written after the call counts for the next time round. A function that is
  called again, and changes a shared client after its call, is not seen that way.
- `ChatAnthropic` reads `default_request_timeout` once, when it is first used, so a change after that
  has no effect. A change counts only if it is sure to come before the first use. Otherwise the
  timeout is listed as "could not be checked", even where the order is plain to a reader:
  - after a call that is handed the model, such as `print(model)`, or an earlier AI call in the same
    function that may be skipped or is streamed
  - in a different function from the one that makes the model, if other functions use it, as when
    `main()` sets it and then calls `ask()`
  - after a call in a loop.
- A file imported between making a client or model and changing its timeout may use it first, so the
  timeout is listed as "could not be checked", even if that file never does.
- If a client is made with a limit that is later set to `None`, and no AI call in sight uses it, the
  change is listed as "possible".
- If a project function or `lambda` changes `timeout` on an SDK client or the `openai` module, or
  `default_request_timeout` on a `ChatAnthropic`, whether that happens before the AI call is not
  followed. The same goes for a client that it gets in a list, tuple, dictionary, `*args` or
  `**kwargs`, or through an attribute, also one set from outside its class:
  - A missing limit where the client is made is always "possible", even if the function plainly sets
    one first, and `fix` does not add one.
  - A limit that the function takes away is always "possible", and is listed at the line that does it.
    If nothing in sight uses the client, it is not listed. If the function puts a
    limit back afterwards, it is still listed.
  - If not every call of the function can be read, as when it has a decorator or is given to a thread,
    anything passed in a call of it, or along with it, counts as possibly changed.
  - Objects of one class are not told apart. If `a.client` and `b.client` are two clients, a change
    made through `b` also leaves doubt about the first. An attribute of an object of unknown class is
    matched by its name alone.
  - If such changes lead through too much code to follow, as in some functions that call themselves
    with nested lists, any client or model in the project counts as possibly changed.
- Such a change is not seen, so a missing limit can wrongly be certain and `fix` can add one that is
  replaced, if it is made by an object that is called like a function (`__call__`), by a `lambda` that
  another `lambda` returns, by a function that only another package calls, as after
  `@hooks.register`, on a client unpacked from a named tuple, as in `client, n = pair`, or on the
  `openai` module from `importlib.import_module`.
- A copy with its own limit, as in `fast = client.with_options(timeout=5)`, is taken to keep it, so a
  later `fast.timeout = None` is missed.
- `model.timeout = 45` on a `ChatAnthropic` is ignored. The library raises `ValueError` for it.
- `object.__setattr__(model, "default_request_timeout", None)` on a `ChatAnthropic` whose
  `http_client` has a timeout is reported, although the timeout of the `http_client` still applies.
- If the name given to `setattr` is worked out as the code runs, the timeout or answer length limit
  that it may change is listed as "could not be checked".

Options passed as `**` arguments:

- A dictionary is not followed, and the setting is listed as "could not be checked", if it is kept
  on `self`, in a class or at module level, has computed keys or entries that cannot be seen, is
  given another name, or is handed to other code. So is one built by a decorated or overridden
  method, or by a method of a base class or another object.
- All calls of a project function are taken to be in the project. A caller outside it, such as a
  framework or a program that imports it, is not seen.
- Conditions are not compared. An option set and used under the same `if` is still "possible".
- A dictionary that sets `extra_body` or `model_kwargs` leaves the answer length limit unchecked.

Rules:

- **Timeouts (1):** `future.result(timeout=...)` frees the code that waits, but the thread goes on until
  the AI call ends. It is credited all the same, so these are not reported: threads that pile up until
  the executor has none left, and a script that cannot end until the call does. The finding stays
  "possible" if futures are kept in a list, returned or passed on, if the executor comes from a
  parameter or another package, or is given to other code or another name, or if `result` is asked
  again in a loop. A method handed over directly, as in
  `pool.submit(client.chat.completions.create, ...)`, is still "could not be checked".
  `ChatAnthropic(timeout=0)` counts as a limit, but the library ignores it and waits up to 10 minutes. A limit on the `http_client` given to `ChatAnthropic` is credited to its
  async calls too, which do not use it.
- **Error handling (2):** tasks kept on `self`, or unpacked into several names, are marked
  "possible" even if their errors are handled. Context managers from other packages are assumed not
  to catch errors. Functions stay "possible" under a decorator that comes from another package, takes
  arguments, retries, or runs the function only under a condition. So do calls inside a lambda or
  generator expression in any decorated function, even one that is used up before the function ends.
  An AI call in the node of a LangGraph graph stays "possible" even if errors are caught where the graph
  is run. Errors handled inside the nodes are credited to `graph.invoke(...)` only in the plain cases
  described in the README, so it is still reported, although they are all handled, if:
  - the nodes' own errors are caught further up than the function that runs the graph
  - a node is a `ToolNode`, another graph, a method, a generator, or made by a function that is called
    or by another package, or the graph is run with `stream` or `batch`
  - a node uses something that Airworthy does not know, such as `requests`, `asyncio`, `getattr` or a
    search in a vector store, even if it runs no AI model
  - a function that can fail on an AI call also raises an error of another kind, for any reason, that the
    code around the graph does not catch.

  Such a call is wrongly credited if a plain HTTP request in a node (`urllib.request.urlopen`) fails with
  an `http.client.HTTPException`, as for a reply that is cut off, where only `OSError` is caught.
  Nor are two rare things seen: a function of another package that the type of the graph's state names, and a
  node replaced in the compiled graph, as in `graph.nodes["ask"] = other`.

  If a method shares its name with another function or method in the project, its callers count only
  where the code shows which class the object is from. The finding stays "possible", although every
  real caller may catch the error, if a call with that name that does not catch it is on:
  - `self`, or a parameter annotated with a base class, when a subclass has its own version of the
    method
  - an object from a function, a loop, a `with` block, a container or an unannotated parameter, or
    a name that may hold objects of two classes.

  It also stays "possible" if no call is plainly on the right class, if a method with that name is
  handed to other code, as in `Thread(target=model.send)`, or looked up by its name, as in
  `getattr(model, "send")`, and for methods that Python runs itself, such as `__init__`. So it does
  if the class may not run the method as written, as with a decorator on the class other than
  `dataclass`, or a base class that sets an attribute with the method's name. A coroutine or stream
  that such a method returns is not followed to its callers.

  Two rare changes are not seen, so a finding can be wrong: a method replaced on an object of unknown
  class, by a `lambda` or by `setattr` with a name worked out as the code runs, and a method that one
  class takes from another, as in `go = Mailer.go`.
- **Logging (4):** any LangChain callback counts as logging, even one that only prints.
  `logger.warn(...)` does not count. Logging inside the nodes of a LangGraph graph is not credited
  to `graph.invoke(...)`, so that call is still reported. Tracing that is switched on once for a whole
  app is credited only in the plain cases described in the README. These calls are recorded, but stay
  "possible":
  - those of an app whose tracing is set up in a `try`, a loop, a method, a decorated function or a web
    framework's startup function, or with a processor or exporter of its own
  - those of an app that leaves the setup to Langfuse, Logfire, Traceloop, `register(auto_instrument=True)`
    or the `opentelemetry-instrument` command
  - a LangChain model's, if only its provider's SDK is instrumented
  - litellm's, if the `openai` package is instrumented, or through an instrumentor of litellm
  - all of them, if the app calls `shutdown()` on its tracing anywhere, even at its very end.

  A call is wrongly taken to be recorded if the instrumentor refuses the installed version of the
  library (it only logs an error), if an environment variable switches tracing off or samples it, if
  nothing receives what is exported, or if something outside the Python files starts the app in
  another way, such as a console script in `pyproject.toml` that skips `if __name__ == "__main__"`.
- **Secrets (5):**
  - A key in a plain name such as `KEY` is missed if the name is assigned twice or the key is read
    from a dictionary, unless it has a known format.
  - About 1 to 4% of random GitLab, Slack and Stripe keys are not reported.
  - A plain word in a dictionary, as in `{"password": "sunshine"}`, is taken for a label. So is text
    that is only a setting's name, as in `("OPENAI_API_KEY=", "GROQ_API_KEY=")`. Such a label may
    still be hidden in output.
  - A key that stands after its label in a list, as in `["OPENAI_API_KEY=", "..."]`, or in the same
    text, as in `"OPENAI_API_KEY=..."`, is reported only if it has a known format.
- **Model names (7):** a name passed as an argument to the project's own functions is not followed.
  For models of other providers, only names given as `model`, `model_name` or `model_id` count.
  Names inside the requests of an Anthropic message batch do not.
- **Agent loops (8):** functions that call themselves are not checked. A loop is not looked at if it
  runs the model through a chain or object that cannot be followed, as with
  `self.runnable.invoke(state)` on a value passed in; the call is listed as "could not be checked".
  A wait at prompt_toolkit's `session.prompt()` is seen only if the code makes the `PromptSession` or
  annotates the session as one. Otherwise the chat loop is reported as "possible". A retry in
  `while answer is None:` counts as ending on success only if the value is plainly not `None`, such
  as the result of `.strip()`. For LangGraph graphs:
  - One that cannot loop is still reported, as "possible", if something the check needs is not written
    in place. Common cases are destinations kept in a constant or worked out, a graph that is built in
    one chain, kept on `self` or returned by a function before it is compiled, methods or chains used
    as nodes, and nodes that return the result of another function.
  - One that does lead back is reported even if a counter in the state stops it.
  - One that can loop is missed if a node calls a function of an installed package that itself runs a
    graph and sends the outer graph elsewhere, or if such a package puts a `Send` in the state for a
    path function to return. It is also missed if another file replaces a node with `setattr`.
- **Personal data (9):** streamed chunks, printed answers and text rewritten by another function are
  not followed. A prompt logged in a module that makes no AI call itself, or printed through the
  project's own helper, such as `print_log(prompt)`, is missed.
- **Answer tests (10):** tests that go through a web endpoint are not recognised, so the finding
  stays, marked "possible". Tests are matched to the project's AI functions by name alone. If one is
  called `generate`, a test that checks another `generate`, such as a method of an unrelated object
  or another function in the project, counts too, and the finding is missed. So does a test of a mock
  set up only through text, as in `provider="mock"`, or of a hand-written test double whose name has
  no "fake", "mock" or "stub", such as `ScriptedClient`. If no AI call in the project could be followed,
  this rule is skipped. The HTML report then marks it "Not checked", but the terminal summary does
  not mention it.

## One unexplained crash

On 24 December 2026, during an acceptance run under heavy load, the fixed demo app printed all the
right output, and then Python ended with a memory access error (0xC0000005) while closing. It did
not happen again in 426 repeat runs: 212 of the fixed app and 214 of the original. The cause is
unknown.

## Not checked

CI runs the test suite on Ubuntu and Windows with Python 3.11 and 3.12. It does not run the
acceptance set. These have not been checked:

- Real AI calls.
- macOS, and Python versions other than 3.11 and 3.12.
- The HTML report's appearance in browsers other than Microsoft Edge. It was checked in Edge at
  desktop and phone widths, and printed on A4, on 2 January 2027.
- Real symbolic links. Windows junctions were checked.
- The `langchain-classic` package, including `AgentExecutor`'s default step limit.
- LangChain versions other than the one listed in
  [docs/library-defaults.md](docs/library-defaults.md).
