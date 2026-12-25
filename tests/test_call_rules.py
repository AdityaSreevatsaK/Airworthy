"""Pairs of code that is safe and near misses that only look safe, for the rules in call_rules.py.

Each `#:` line starts a case with what one rule should say: ok (no finding), possible, certain, or
unchecked (listed as "could not be checked"). ASK stands for an AI call with every setting it needs,
and TURN for one turn of an agent, which returns when the model asks for no more tools.
"""

import re

import pytest

from airworthy.scanner import scan

HEAD = """import asyncio, contextlib, functools, httpx, itertools, logging, openai, queue, time
from openai import OpenAI, AsyncOpenAI
from langchain_openai import ChatOpenAI
"""
SAFE = HEAD + "client = OpenAI(timeout=20)\nllm = ChatOpenAI(timeout=5, max_tokens=5)\n"
ASK = "client.chat.completions.create(model='m', messages=q, max_tokens=5)"
TURN = r"\1r = client.chat.completions.create(model='m', messages=q, max_tokens=5, tools=t)\n\1if not r.tool_calls: return r"


def cases(text):
    found = []
    for block in text.strip().split("#: ")[1:]:
        title, _, code = block.partition("\n")
        code = re.sub(r"^( *)TURN$", TURN, code, flags=re.MULTILINE).replace("ASK", ASK)
        found.append(pytest.param(title.split()[0], code, id=title.replace(" ", "-")))
    return found


def judge(folder, rule, code):
    (folder / "app.py").write_text(code, encoding="utf-8")
    result = scan(folder)
    assert result.ai_calls and not result.unread
    if any(u.rule_id == rule for u in result.unchecked):
        return "unchecked"
    found = [f for f in result.findings if f.rule_id == rule]
    return "ok" if not found else "possible" if all(f.possible for f in found) else "certain"


@pytest.mark.parametrize("expected, code", cases("""
#: ok counter written n = n + 1
    n = 0
    while True:
        TURN
        n = n + 1
        if n >= 10: break
#: certain counter never compared
    n = 0
    while True:
        TURN
        n = n + 1
#: certain counter reset each turn
    while True:
        n = 0
        TURN
        n += 1
        if n >= 10: break
#: certain compared but never moved
    n = 0
    while True:
        TURN
        if n >= 10: break
#: certain counter only used for progress
    n = 0
    while True:
        TURN
        n += 1
        if n % 10 == 0: print(n)
#: possible limit reached but only printed
    n = 0
    while True:
        TURN
        n += 1
        if n >= 10: print('slow')
#: possible limit needs something else too
    n = 0
    while True:
        TURN
        n += 1
        if n >= 10 and q: break
#: possible counts the wrong way
    n = 9
    while n > 0:
        TURN
        n += 1
#: possible only errors are counted
    n = 0
    while True:
        try:
            TURN
        except openai.APIError:
            n += 1
            if n > 3: raise
#: ok counted on the only path that goes on
    n = 0
    while True:
        r = ASK
        if r.tool_calls:
            n += 1
            if n > 3: break
            continue
        return r
#: ok counter on self
    self.n = 0
    while True:
        TURN
        self.n += 1
        if self.n >= 10: raise ValueError
#: ok number of messages
    while True:
        TURN
        q.append(r)
        if len(q) > 20: break
#: certain messages trimmed each turn
    while True:
        TURN
        q.append(r)
        q = q[-10:]
        if len(q) > 20: break
#: ok time limit
    start = time.time()
    while time.time() - start < 60:
        TURN
#: certain clock restarted each turn
    while True:
        start = time.time()
        TURN
        if time.time() - start > 60: break
#: ok waits for the user through a helper
    while True:
        q = read_question()
        TURN
#: ok waits for a websocket
    while True:
        q = sock.receive_json()
        TURN
#: ok waits for a queue
    jobs = queue.Queue()
    while True:
        q = jobs.get()
        TURN
#: certain a dictionary is not a queue
    jobs = {}
    while True:
        q = jobs.get('next')
        TURN
#: possible asks the user only sometimes
    while True:
        TURN
        if r.unclear: q = input()
#: possible tool calls skip the wait
    while True:
        r = ASK
        if r.tool_calls:
            continue
        q = input()
#: certain itertools.count is endless
    for _ in itertools.count():
        TURN
#: ok itertools.count with a limit
    for n in itertools.count():
        TURN
        if n >= 10: break
#: ok a for loop that ends
    for _ in itertools.repeat(None, 5):
        TURN
#: ok waits for the user in a thread
    while True:
        q = await asyncio.to_thread(input, '> ')
        TURN
#: possible each turn answers something fetched by an unknown call
    while True:
        q = self.feed.next_job()
        TURN
#: certain only the tools are fetched each turn
    while True:
        t = self.registry.list_tools()
        TURN
        q.append(self.registry.run(r.tool_calls))
#: possible a pause does not end a tool loop
    while True:
        TURN
        time.sleep(1)
"""))
def test_agent_loops(tmp_path, expected, code):
    helper = "def read_question():\n    return input('> ')\n"
    code = code.replace("        r = ASK", "        r = " + ASK)
    assert judge(tmp_path, 8, f"{SAFE}{helper}async def run(self, q, t, sock):\n{code}") == expected


@pytest.mark.parametrize("expected, code", cases("""
#: ok module timeout
openai.timeout = 20
def f(q): return openai.ASK
#: certain module timeout None
openai.timeout = None
def f(q): return openai.ASK
#: certain module timeout set after the call
r = openai.ASK
openai.timeout = 20
#: unchecked module timeout in a function nothing calls
def setup(): openai.timeout = 20
def f(q): return openai.ASK
#: certain module timeout does not reach a separate client
openai.timeout = 20
client = OpenAI()
def f(q): return ASK
#: ok wait_for
client = AsyncOpenAI()
async def f(q): return await asyncio.wait_for(ASK, timeout=10)
#: ok wait_for around the only caller
client = AsyncOpenAI()
async def f(q): return await ASK
async def g(q): return await asyncio.wait_for(f(q), 10)
#: certain only one caller waits with a limit
client = AsyncOpenAI()
async def f(q): return await ASK
async def g(q): return await asyncio.wait_for(f(q), 10)
async def h(q): return await f(q)
#: certain wait_for without a limit
client = AsyncOpenAI()
async def f(q): return await asyncio.wait_for(ASK, None)
#: certain answered before wait_for starts
client = AsyncOpenAI()
async def f(q): return await asyncio.wait_for(save(await ASK), 10)
#: ok asyncio.timeout
client = AsyncOpenAI()
async def f(q):
    async with asyncio.timeout(10):
        return await ASK
#: certain asyncio.timeout cannot stop a sync call
client = OpenAI()
async def f(q):
    async with asyncio.timeout(10):
        return ASK
#: ok wait_for around tasks gathered from a list
client = AsyncOpenAI()
async def f(q):
    tasks = [ASK for _ in q]
    return await asyncio.wait_for(asyncio.gather(*tasks), 10)
#: certain tasks gathered from a list without a limit
client = AsyncOpenAI()
async def f(q):
    tasks = [ASK for _ in q]
    return await asyncio.wait_for(asyncio.gather(*tasks), None)
#: possible no call is known to use the client
client = OpenAI()
def f(client, q): return client.chat.completions.create(model='m', messages=q, timeout=5)
#: unchecked wait_for around a method that only has the same name
client = AsyncOpenAI()
class Bot:
    async def run(self, q): return await ASK
async def ping(db): return await asyncio.wait_for(db.run(1), 5)
#: possible settings object with None by default
class Settings:
    limit: float | None = None
settings = Settings()
client = OpenAI(timeout=settings.limit)
def f(q): return ASK
#: ok settings object with a number by default
class Settings:
    limit: float | None = 20
settings = Settings()
client = OpenAI(timeout=settings.limit)
def f(q): return ASK
#: ok settings object given a number
class Settings:
    limit: float | None = None
settings = Settings(limit=20)
client = OpenAI(timeout=settings.limit)
def f(q): return ASK
#: certain httpx.Timeout(None)
client = OpenAI(timeout=httpx.Timeout(None, connect=5))
def f(q): return ASK
#: ok only connecting is unlimited
client = OpenAI(timeout=httpx.Timeout(20, connect=None))
def f(q): return ASK
#: certain constant None
LIMIT = None
client = OpenAI(timeout=LIMIT)
def f(q): return ASK
#: ok None replaced later
LIMIT = None
if q: LIMIT = 20
client = OpenAI(timeout=LIMIT)
def f(q): return ASK
"""))
def test_timeouts(tmp_path, expected, code):
    code = code.replace("openai." + ASK, ASK.replace("client", "openai"))
    assert judge(tmp_path, 1, HEAD + code) == expected


@pytest.mark.parametrize("expected, code", cases("""
#: possible default None and no known caller
def f(q, limit=None): return LIMITED
#: certain a caller leaves it out
def f(q, limit=None): return LIMITED
f('a', limit=5)
f('b')
#: ok every caller sets it
def f(q, limit=None): return LIMITED
f('a', 5)
#: ok None is replaced first
def f(q, limit=None):
    if limit is None: limit = 100
    return LIMITED
#: ok None is refused first
def f(q, limit=None):
    if limit is None: raise ValueError
    return LIMITED
#: ok default is a number
def f(q, limit=100): return LIMITED
"""))
def test_token_limits(tmp_path, expected, code):
    limited = ASK.replace("max_tokens=5", "max_tokens=limit")
    assert judge(tmp_path, 3, SAFE + code.replace("LIMITED", limited)) == expected


@pytest.mark.parametrize("code, message, edited", [
    ("client = OpenAI(max_retries=0)\ndef f(q): return ASK\n", "no retries, so a user could wait about 10 minutes", True),
    ("client = OpenAI(max_retries=1)\ndef f(q): return ASK\n", "1 retry, so a user could wait about 20 minutes", True),
    ("client = OpenAI()\ndef f(q): return ASK\n", "2 retries, so a user could wait about 30 minutes", True),
    ("client = OpenAI(max_retries=N)\ndef f(q): return ASK\n", "any retries add to that", True),
    # A named setting is changed where it is set, not overwritten in the call.
    ("LIMIT = None\nclient = OpenAI(timeout=LIMIT)\ndef f(q): return ASK\n", "used here is None", False),
])
def test_timeout_wording_and_edits(tmp_path, code, message, edited):
    (tmp_path / "app.py").write_text(HEAD + code.replace("ASK", ASK), encoding="utf-8")
    finding = next(f for f in scan(tmp_path).findings if f.rule_id == 1)
    assert message in finding.message and (finding.edit is not None) is edited


@pytest.mark.parametrize("client, edited", [
    ("OpenAI(timeout=5).with_options(base_url='http://localhost:8000/v1')", False),
    ("OpenAI(timeout=5).with_options(max_retries=1)", True),
])
def test_token_edits_are_not_offered_for_custom_servers(tmp_path, client, edited):
    code = f"client = {client}\ndef f(q): return {ASK.replace(', max_tokens=5', '')}\n"
    (tmp_path / "app.py").write_text(HEAD + code, encoding="utf-8")
    finding = next(f for f in scan(tmp_path).findings if f.rule_id == 3)
    assert (finding.edit is not None) is edited


@pytest.mark.parametrize("expected, code", cases("""
#: ok logger made in place
def f(q):
    r = ASK
    logging.getLogger(__name__).info('ai %s', r.usage)
#: ok bound logger
from loguru import logger
def f(q):
    r = ASK
    logger.bind(used=r.usage).info('ai')
#: ok loguru success
from loguru import logger
def f(q):
    r = ASK
    logger.success('answered')
#: certain bind on something else
def f(q):
    r = ASK
    shape.bind(used=r.usage).info('ai')
#: certain a catalogue is not a log
def f(q):
    r = ASK
    catalog.info(r.id)
#: ok callbacks by position
def f(q): return llm.invoke(q, {'callbacks': [H()]})
#: ok callbacks in a variable
config = {'callbacks': [H()]}
def f(q): return llm.invoke(q, config)
#: certain config without callbacks
config = {'tags': ['a']}
def f(q): return llm.invoke(q, config)
#: certain no callbacks in the list
def f(q): return llm.invoke(q, config={'callbacks': []})
#: possible config out of sight
def f(q, config): return llm.invoke(q, config)
"""))
def test_logging(tmp_path, expected, code):
    assert judge(tmp_path, 4, SAFE + code) == expected


@pytest.mark.parametrize("expected, code", cases("""
#: ok lambda given to a helper that catches
def safely(run):
    try: return run()
    except Exception: return None
def f(q): return safely(lambda: ASK)
f(1)
#: certain helper only catches something else
def safely(run):
    try: return run()
    except KeyError: return None
def f(q): return safely(lambda: ASK)
f(1)
#: certain helper runs it outside the try
def safely(run):
    r = run()
    try: return r.id
    except Exception: return None
def f(q): return safely(lambda: ASK)
f(1)
#: possible helper from another library
from elsewhere import safely
def f(q): return safely(lambda: ASK)
f(1)
#: certain bare raise
def f(q):
    try: return ASK
    except Exception: raise
f(1)
#: certain cleanup then raise
def f(q):
    try: return ASK
    except Exception as error:
        q.clear()
        raise error
f(1)
#: certain suppresses some other error
def f(q):
    with contextlib.suppress(KeyError): return ASK
f(1)
#: possible bare raise with no known caller
def f(q):
    try: return ASK
    except Exception: raise
#: ok bare raise but the caller catches it
def f(q):
    try: return ASK
    except Exception: raise
try: f(1)
except Exception: print('sorry')
#: ok logged and left to a caller out of sight
def f(q):
    try: return ASK
    except Exception:
        logging.exception('failed')
        raise
#: certain logged but no caller catches it
def f(q):
    try: return ASK
    except Exception:
        logging.exception('failed')
        raise
f(1)
#: ok turned into an error of the app
def f(q):
    try: return ASK
    except Exception as error: raise Unavailable('try later') from error
f(1)
#: possible the last attempt raises
def f(q):
    for attempt in range(3):
        try: return ASK
        except Exception:
            if attempt == 2: raise
f(1)
#: possible rate limits are let through
def f(q):
    try: return ASK
    except openai.RateLimitError: raise
    except Exception: return None
f(1)
#: ok own context manager catches
@contextlib.contextmanager
def guarded():
    try: yield
    except Exception: print('sorry')
def f(q):
    with guarded(): return ASK
f(1)
#: certain own context manager only cleans up
@contextlib.contextmanager
def timed():
    try: yield
    finally: print('done')
def f(q):
    with timed(): return ASK
f(1)
#: ok LangChain stream read inside the try
def f(q):
    parts = llm.stream(q)
    try:
        for part in parts: print(part)
    except Exception: print('sorry')
f(1)
#: ok answers transformed as they arrive, read inside the try
def f(parts):
    answers = llm.transform(parts)
    try:
        for part in answers: print(part)
    except Exception: print('sorry')
f(1)
#: certain LangChain stream only created inside the try
def f(q):
    try: parts = llm.stream(q)
    except Exception: return
    for part in parts: print(part)
f(1)
#: possible an unrelated method with the same name is handled
class Bot:
    def run(self, q): return ASK
def ping(db):
    try: db.run(1)
    except Exception: return False
#: possible an unrelated method with the same name is not handled
class Bot:
    def run(self, q): return ASK
cache = {}
cache.run(1)
#: certain an object of the class is not handled
class Bot:
    def run(self, q): return ASK
bot = Bot()
bot.run(1)
#: ok an object passed in is handled
class Bot:
    def run(self, q): return ASK
def main(bot):
    try: bot.run(1)
    except Exception: print('sorry')
main(Bot())
#: certain a decorator that only times the call
def timed(run):
    @functools.wraps(run)
    def inner(*args):
        begun = time.time()
        result = run(*args)
        print(run.__name__, time.time() - begun)
        return result
    return inner
@timed
def f(q): return ASK
f(1)
#: ok a decorator that catches
def guarded(run):
    def inner(*args):
        try: return run(*args)
        except Exception: return 'sorry'
    return inner
@guarded
def f(q): return ASK
f(1)
#: possible a decorator that may not run it
def once(run):
    seen = {}
    def inner(q):
        if q not in seen: seen[q] = run(q)
        return seen[q]
    return inner
@once
def f(q): return ASK
f(1)
#: possible a decorator that also keeps it for other callers
def route(run):
    def inner(*args): return run(*args)
    ROUTES.append(inner)
    return inner
@route
def f(q): return ASK
f(1)
#: possible a decorator around code that runs later
def guarded(run):
    def inner(*args):
        try: return run(*args)
        except Exception: return 'sorry'
    return inner
@guarded
def f(q):
    for part in llm.stream(q): yield part
for part in f(1): print(part)
"""))
def test_error_handling(tmp_path, expected, code):
    assert judge(tmp_path, 2, SAFE + code) == expected


GUARDED = SAFE + """either = AsyncOpenAI(timeout=20) if x else client
def guarded(run):
    def inner(*args):
        try: return run(*args)
        except Exception: return 'sorry'
    return inner
"""


@pytest.mark.parametrize("expected, code", cases("""
#: ok it fails while the function runs
@guarded
def f(q): return ASK
f(1)
#: possible in a lambda that is returned
@guarded
def f(): return lambda q: ASK
f()(1)
#: possible in a function that a returned lambda uses
def ask(q): return ASK
@guarded
def f(): return lambda q: ask(q)
f()(1)
#: possible in a generator expression that is returned
@guarded
def f(qs): return (ASK for q in qs)
for a in f([1]): print(a)
#: ok what a generator expression goes through is worked out at once
@guarded
def f(q): return ' '.join(c.text for c in ASK.choices)
f(1)
#: possible a coroutine is returned if the client is an async one
@guarded
def f(q): return either.chat.completions.create(model='m', messages=q, max_tokens=5)
f(1)
#: ok an answer read in the function is not a coroutine
@guarded
def f(q): return either.chat.completions.create(model='m', messages=q, max_tokens=5).choices[0]
f(1)
"""))
def test_a_decorator_handles_only_what_fails_while_the_function_runs(tmp_path, expected, code):
    assert judge(tmp_path, 2, GUARDED + code) == expected


@pytest.mark.parametrize("expected, code", cases("""
#: ok gather gives the errors back
    tasks = [one(t) for t in 'ab']
    print(await asyncio.gather(*tasks, return_exceptions=True))
#: ok gathered inside the try
    tasks = []
    for t in 'ab': tasks.append(asyncio.create_task(one(t)))
    try: print(await asyncio.gather(*tasks))
    except Exception: print('sorry')
#: ok each awaited inside the try
    tasks = [asyncio.create_task(one(t)) for t in 'ab']
    for done in asyncio.as_completed(tasks):
        try: print(await done)
        except Exception: print('sorry')
#: certain gathered outside the try
    try: tasks = [one(t) for t in 'ab']
    except Exception: return
    print(await asyncio.gather(*tasks))
#: certain the task group raises after its block
    async with asyncio.TaskGroup() as group:
        try: group.create_task(one('a'))
        except Exception: print('sorry')
#: possible results looked at later
    done, _ = await asyncio.wait([asyncio.create_task(one('a'))])
    for task in done: print(task.exception())
#: possible run by a helper that may catch
    print(await guarded(one('a')))
"""))
def test_errors_appear_where_a_coroutine_is_awaited(tmp_path, expected, code):
    start = "client = AsyncOpenAI(timeout=20)\nasync def one(q): return await " + ASK + "\nasync def main():\n"
    assert judge(tmp_path, 2, HEAD + start + code + "\nasyncio.run(main())\n") == expected


@pytest.mark.parametrize("expected, code", cases("""
#: possible limit added to the config afterwards
config = {'tags': ['a']}
config['recursion_limit'] = 15
agent.invoke('x', config)
#: certain something else added to the config afterwards
config = {}
config['tags'] = ['a']
agent.invoke('x', config)
#: ok AgentExecutor sets the limit
AgentExecutor(agent=agent, tools=t, max_iterations=5).invoke('x')
#: certain executor without a limit
AgentExecutor(agent=agent, tools=t, max_iterations=None).invoke('x')
#: certain agent also run by itself
AgentExecutor(agent=agent, tools=t, max_iterations=5).invoke('x')
agent.invoke('x')
"""))
def test_agent_step_limits(tmp_path, expected, code):
    agent = "from langchain.agents import AgentExecutor, create_react_agent\nagent = create_react_agent(llm, t, p)\n"
    assert judge(tmp_path, 8, SAFE + agent + code) == expected


GRAPH = SAFE + """from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
class Unavailable(Exception): pass
g = StateGraph(dict)
"""


@pytest.mark.parametrize("expected, code", cases("""
#: ok straight line
g.add_edge(START, 'plan').add_edge('plan', 'answer').add_edge('answer', END)
#: possible straight line with one edge back
g.add_edge(START, 'plan').add_edge('plan', 'answer').add_edge('answer', 'plan')
#: ok path map leads forward
g.add_conditional_edges('plan', lambda s: s['kind'], {'a': 'answer', 'b': END})
#: possible path map leads back
g.add_edge('plan', 'answer').add_conditional_edges('answer', lambda s: s['ok'], {True: END, False: 'plan'})
#: ok names from a dictionary and a loop
ROUTES = {'bill': 'answer', 'other': 'answer'}
g.add_conditional_edges('plan', lambda s: ROUTES[s['kind']], sorted(set(ROUTES.values())))
for name in ('answer', 'other'): g.add_edge(name, END)
#: possible the dictionary is filled in elsewhere
ROUTES = {'bill': 'answer'}
ROUTES[extra] = 'plan'
g.add_conditional_edges('plan', lambda s: ROUTES[s['kind']], list(ROUTES.values()))
#: ok destinations read from the path function
def route(s): return 'answer' if s else END
g.add_conditional_edges('plan', route)
#: possible path function returns something out of sight
def route(s): return s['next']
g.add_conditional_edges('plan', route)
#: possible tools_condition leads to tools and back
g.add_node('tools', ToolNode([])).add_conditional_edges('plan', tools_condition).add_edge('tools', 'plan')
#: possible a node chooses the next one through a helper
from langgraph.types import Command
def back(): return Command(goto='plan')
def check(s): return back()
g.add_node('check', check).add_edge('plan', 'check')
#: possible a node of an inner graph leads out of it
from langgraph.types import Command
inner = StateGraph(dict)
inner.add_node('leave', lambda s: Command(goto='plan', graph=Command.PARENT)).add_edge(START, 'leave')
part = inner.compile()
g.add_node('part', part).add_edge('plan', 'part')
#: possible the tools are out of sight
def add_tools(tools): g.add_node('tools', ToolNode(tools))
add_tools(load())
#: possible Send gets round the path map
from langgraph.types import Send
def route(s): return [Send('plan', s)]
g.add_edge('plan', 'answer').add_conditional_edges('answer', route, {'end': END})
#: possible other code is given the graph
g.add_edge('plan', 'answer')
add_more_edges(g)
#: possible the edges of a zip cannot be told apart
for a, b in zip(['plan', 'answer'], ['answer', 'other']): g.add_edge(a, b)
"""))
def test_a_graph_needs_a_step_limit_unless_it_cannot_loop(tmp_path, expected, code):
    nodes = "def plan(s): return {'n': 1}\ndef answer(s): return {'a': llm.invoke('x')}\n"
    code = f"{nodes}g.add_node(plan).add_node('answer', answer)\n{code}\ngraph = g.compile()\ngraph.invoke(q)\n"
    assert judge(tmp_path, 8, GRAPH + code) == expected


def test_a_visible_loop_is_named_but_stays_possible(tmp_path):
    code = "g.add_node('a', lambda s: s).add_edge('a', 'b').add_edge('b', 'a')\ng.compile().invoke(q)\n"
    (tmp_path / "app.py").write_text(GRAPH + code, encoding="utf-8")
    [found] = [f for f in scan(tmp_path).findings if f.rule_id == 8]
    assert "can loop (a -> b -> a)" in found.message and "If it can loop" not in found.message
    assert found.possible and found.severity == "medium"  # a counter in the state may stop it


RUN = "g.add_node('answer', answer)\ngraph = g.compile()\n"
CAUGHT = RUN + "def main(q):\n    try: return graph.invoke(q)\n    except Unavailable: return 'sorry'\nmain(1)\n"


@pytest.mark.parametrize("expected, code", cases("""
#: ok the node catches everything
def answer(s):
    try: return {'a': llm.invoke(s)}
    except Exception: return {'a': 'sorry'}
RUN
graph.invoke(q)
#: possible the node catches nothing
def answer(s): return {'a': llm.invoke(s)}
RUN
graph.invoke(q)
#: ok handled where the graph is run
def answer(s): return {'a': llm.invoke(s)}
RUN
try: graph.invoke(q)
except Exception: print('sorry')
#: possible only one of two runs is handled
def answer(s): return {'a': llm.invoke(s)}
RUN
try: graph.invoke(q)
except Exception: print('sorry')
graph.invoke(q)
#: ok turned into an error of the app that is caught around the graph
class Provider:
    def generate(self, q):
        try: return llm.invoke(q)
        except Exception as error: raise Unavailable() from error
def get_provider(): return Provider()
def answer(s): return {'a': get_provider().generate(s)}
CAUGHT
#: possible one of two helpers lets errors out
class Provider:
    def generate(self, q):
        try: return llm.invoke(q)
        except Exception as error: raise Unavailable() from error
class Plain:
    def generate(self, q): return llm.invoke(q)
def pick(name): return Provider() if name else Plain()
def answer(s): return {'a': pick(s).generate(s)}
CAUGHT
#: possible a second call in the node is not covered
def answer(s):
    try: first = llm.invoke(s)
    except Exception: first = ''
    return {'a': llm.invoke(first)}
RUN
graph.invoke(q)
#: ok an async node is awaited inside its try
async def ask(q): return await llm.ainvoke(q)
async def answer(s):
    try: return {'a': await ask(s)}
    except Exception: return {'a': 'sorry'}
RUN
graph.invoke(q)
#: possible a stream made in the try is read outside it
def answer(s):
    try: parts = llm.stream(s)
    except Exception: parts = []
    return {'a': [p for p in parts]}
RUN
graph.invoke(q)
#: ok a decorated node, handled where the graph is run
def timed(run):
    def inner(*args): return run(*args)
    return inner
@timed
def answer(s): return {'a': llm.invoke(s)}
RUN
try: graph.invoke(q)
except Exception: print('sorry')
#: possible a decorated node only returns code that calls the AI later
def timed(run):
    def inner(*args): return run(*args)
    return inner
@timed
def answer(s): return {'a': lambda: llm.invoke(s)}
RUN
try: graph.invoke(q)
except Exception: print('sorry')
#: unchecked what the node calls is out of sight
def make(run):
    def answer(s):
        run(s)
        try: return {'a': llm.invoke(s)}
        except Exception as error: raise Unavailable() from error
    return answer
answer = make(load())
CAUGHT
"""))
def test_errors_are_followed_through_the_nodes_of_a_graph(tmp_path, expected, code):
    code = f"{code}\n".replace("RUN\n", RUN).replace("CAUGHT\n", CAUGHT)
    assert judge(tmp_path, 2, GRAPH + code) == expected


@pytest.mark.parametrize("expected, code", cases("""
#: ok the node logs
def answer(s):
    r = llm.invoke(s)
    logging.info('answered')
    return {'a': r}
#: possible only a node without an AI call logs
def plan(s): logging.info('planning')
def answer(s): return {'a': llm.invoke(s)}
g.add_node(plan)
#: possible the node logs failures only
def answer(s):
    try: return {'a': llm.invoke(s)}
    except Exception: logging.exception('failed')
"""))
def test_logging_in_a_node_counts_for_the_graph(tmp_path, expected, code):
    assert judge(tmp_path, 4, f"{GRAPH}{code}\n{RUN}graph.invoke(q)\n") == expected


INFERENCE = "from openinference.instrumentation"


@pytest.mark.parametrize("expected, main, app", [
    ("ok", f"{INFERENCE}.langchain import LangChainInstrumentor\nLangChainInstrumentor().instrument()", "llm.invoke(q)"),
    ("ok", f"{INFERENCE}.openai import OpenAIInstrumentor\ndef setup(p):\n    t = OpenAIInstrumentor()\n"
           "    t.instrument(tracer_provider=p)\nsetup(1)", ASK),
    ("ok", "from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor\nOpenAIInstrumentor().instrument()", ASK),
    # It covers another library, may not run, or only has the same name.
    ("possible", f"{INFERENCE}.openai import OpenAIInstrumentor\nOpenAIInstrumentor().instrument()", "llm.invoke(q)"),
    ("possible", f"{INFERENCE}.langchain import LangChainInstrumentor\nLangChainInstrumentor().instrument()", ASK),
    ("possible", f"{INFERENCE}.langchain import LangChainInstrumentor\nif x: LangChainInstrumentor().instrument()",
     "llm.invoke(q)"),
    ("possible", f"{INFERENCE}.langchain import LangChainInstrumentor\ndef setup(): LangChainInstrumentor().instrument()",
     "llm.invoke(q)"),
    ("certain", "from elsewhere import LangChainInstrumentor\nLangChainInstrumentor().instrument()", "llm.invoke(q)"),
])
def test_tracing_switched_on_for_the_whole_app_counts_as_logging(tmp_path, expected, main, app):
    (tmp_path / "main.py").write_text(f"import app\n{main}\napp.ask(1)\n", encoding="utf-8")
    code = f"{SAFE}def ask(q): return {app}\n"
    assert judge(tmp_path, 4, code) == expected
    if expected == "ok":  # another program uses the same code without it
        (tmp_path / "worker.py").write_text("import app\napp.ask(1)\n", encoding="utf-8")
        assert judge(tmp_path, 4, code) == "possible"
