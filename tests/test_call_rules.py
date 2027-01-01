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
#: ok retry that drops a message until none is left
    answer = None
    while answer is None:
        try:
            answer = (ASK).choices[0].message.content
            answer = answer.strip()
        except openai.BadRequestError:
            if len(q) == 0: raise
            q = q[1:]
#: ok retry that takes a message until the list is empty
    while True:
        try:
            return ASK
        except openai.RateLimitError:
            q.pop(1)
            time.sleep(1)
#: ok waits at a prompt session passed in
    session: PromptSession = t['session']
    while True:
        session.prompt()
        TURN
#: possible retries for ever with a pause
    while True:
        try:
            return ASK
        except openai.OpenAIError:
            time.sleep(10)
"""))
def test_agent_loops(tmp_path, expected, code):
    helper = "def read_question():\n    return input('> ')\n"
    code = code.replace("        r = ASK", "        r = " + ASK)
    assert judge(tmp_path, 8, f"{SAFE}{helper}async def run(self, q, t, sock):\n{code}") == expected


def test_a_recursive_function_is_followed_although_another_file_has_one_like_it(tmp_path):
    walk = "def walk(q):\n    for part in q:\n        if part: walk(part)\n        else: f(part)\n"
    guarded = f"{walk}try: walk(1)\nexcept Exception: print('sorry')\n"
    (tmp_path / "other.py").write_text("from app import f\n" + guarded, encoding="utf-8")
    assert judge(tmp_path, 2, f"{SAFE}def f(q): return {ASK}\n{guarded}") == "ok"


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
#: certain an httpx client without a timeout leaves the SDK's own
client = OpenAI(http_client=httpx.Client())
def f(q): return ASK
#: ok an httpx client with a timeout
client = OpenAI(http_client=httpx.Client(timeout=20))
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
#: ok a function that calls itself and whose outer caller catches
def f(q): return ASK
def walk(q):
    for part in q:
        if part: walk(part)
        else: f(part)
try: walk(1)
except Exception: print('sorry')
#: certain a function that calls itself and whose outer caller does not
def f(q): return ASK
def walk(q):
    for part in q:
        if part: walk(part)
        else: f(part)
walk(1)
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


MODEL = SAFE + """class Mailer:
    def send(self, q): return len(q)
class Model:
    def send(self, q):
        try: return ASK
        except openai.RateLimitError: return None
""".replace("ASK", ASK)


@pytest.mark.parametrize("expected, code", cases("""
#: ok the caller of the right one catches the rest
model = Model()
try: model.send(1)
except Exception: print('sorry')
Mailer().send('a')
#: possible the caller of the right one does not
try: Mailer().send('a')
except Exception: print('sorry')
Model().send(1)
#: possible only the other one has a caller that catches
def f(model): model.send(1)
try: Mailer().send('a')
except Exception: print('sorry')
#: possible an object out of sight does not prove anything
def f(thing):
    try: thing.send(1)
    except Exception: print('sorry')
#: possible the name may hold either
def f(x):
    if x: tool = Model()
    else: tool = Mailer()
    try: tool.send(1)
    except Exception: print('sorry')
#: ok a subclass with its own method does not run this one
class Fake(Model):
    def send(self, q): return 'x'
Fake().send(1)
try: Model().send(1)
except Exception: print('sorry')
#: possible super runs this one
class Louder(Model):
    def send(self, q): return super().send(q)
Louder().send(1)
try: Model().send(1)
except Exception: print('sorry')
#: possible self may be of a subclass with its own method
class Service(Model):
    def run(self):
        try: self.send(1)
        except Exception: print('sorry')
class Fake(Service):
    def send(self, q): return 'x'
Fake().run()
#: possible making the object runs __init__ too
class Mail:
    def __init__(self, q): self.q = q
class Talk:
    def __init__(self, q): self.a = ASK
class Safe(Talk):
    def __init__(self, q):
        try: super().__init__(q)
        except Exception: print('sorry')
Talk(1)
#: possible a base class may put a safe function in its place
class Base:
    def __init__(self, safe): self.say = safe
class Mail:
    def say(self, q): return q
class Talk(Base):
    def say(self, q): return ASK
Talk(safe).say(1)
#: possible the object comes from __enter__
class Box(Mailer):
    def __enter__(self): return Model()
    def __exit__(self, *error): pass
try: Model().send(1)
except Exception: print('sorry')
with Box() as x: x.send(1)
#: possible the name may be from another package
try: from theirs import tool
except ImportError: tool = Mailer()
try: Model().send(1)
except Exception: print('sorry')
tool.send(1)
#: possible the method is also looked up by its name
try: Model().send(1)
except Exception: print('sorry')
getattr(Model(), 'send')(1)
#: possible self is a parameter like any other
class Service(Mailer):
    @staticmethod
    def run(self): self.send(1)
try: Model().send(1)
except Exception: print('sorry')
Service.run(Model())
"""))
def test_callers_of_a_method_that_shares_its_name(tmp_path, expected, code):
    assert judge(tmp_path, 2, MODEL + code) == expected


def test_an_unhandled_caller_is_certain_only_if_it_is_plainly_on_the_right_object(tmp_path):
    code = MODEL.replace("        try: return", "        return").replace("        except openai.RateLimitError: return None\n", "")
    assert judge(tmp_path, 2, code + "Model().send(1)") == "certain"
    assert judge(tmp_path, 2, code + "def f(x): x.send(1)\nMailer().send('a')") == "possible"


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
from langgraph.types import Command
def ask(s): return {'a': llm.invoke(s['q'])}
def other(s): return {'n': 1}
g = StateGraph(dict)
g.add_node('ask', ask)
"""
BUILD = "graph = g.compile()\ngraph.invoke(q)\n"


def judge_graph(folder, code):
    """What the step limit rule says about a graph. Text after `--- name` goes in another file."""
    app, *files = re.split(r"^--- (\S+)\n", code, flags=re.MULTILINE)
    for name, text in zip(files[::2], files[1::2]):
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "app.py").write_text(GRAPH + app.rstrip() + "\n" + ("" if BUILD in app else BUILD), encoding="utf-8")
    result = scan(folder)
    assert not result.unread
    return [f for f in result.findings if f.rule_id == 8]


@pytest.mark.parametrize("expected, code", cases("""
#: ok straight line
g.add_edge(START, 'ask').add_edge('ask', END)
#: loop an edge leads back
g.add_node('other', other).add_edge('ask', 'other').add_edge('other', 'ask')
#: possible an edge leads back after waiting for another node
g.add_node('other', other).add_edge(['ask', 'other'], 'last').add_edge('last', 'other')
#: ok path map leads forward
g.add_conditional_edges('ask', lambda s: s['kind'], {'a': 'other', 'b': END})
#: loop path map leads back
g.add_conditional_edges('ask', lambda s: s['ok'], {True: END, False: 'ask'})
#: possible path map leads back but the path function does not
g.add_conditional_edges('ask', lambda s: END, ['ask', END])
#: ok the path function returns only names
def route(s): return 'other' if s else END
g.add_conditional_edges('ask', route)
#: ok edges added in a loop
for name, after in [('ask', 'other'), ('other', END)]: g.add_edge(name, after)
#: ok tools that return text
def look(q): return f'{q}'
g.add_node('tools', ToolNode([look])).add_conditional_edges('ask', tools_condition).add_edge('tools', END)
"""))
def test_a_graph_is_reported_unless_it_plainly_cannot_loop(tmp_path, expected, code):
    found = judge_graph(tmp_path, code)
    answers = ["loop" if "lead back" in f.message else "possible" for f in found]
    assert answers == ([] if expected == "ok" else [expected]) and all(f.possible for f in found)


@pytest.mark.parametrize("code", [
    # Loops that depend on something other than what is written where the edge is added.
    "EXITS = ('other', END)\ng.add_conditional_edges('ask', lambda s: s['n'], EXITS)\n",
    "g.add_conditional_edges('ask', lambda s: s['n'], {})\n",
    "from routes import EXITS\ng.add_conditional_edges('ask', lambda s: s['n'], EXITS)\n"
    "--- routes.py\nEXITS = ['other']\nmore = EXITS\nmore.append('ask')\n",
    "def link(a, b): g.add_edge(a, b)\nlink('ask', 'other')\nconnect = link\nconnect('other', 'ask')\n",
    "g.add_edge('ask', 'other')\n--- plugin.py\nfrom app import g as base\nbase.add_edge('other', 'ask')\n",
    "from tools import TOOLS\ng.add_node('tools', ToolNode(TOOLS)).add_edge('ask', 'tools')\n"
    "--- tools.py\nTOOLS = []\ndef register(tool): TOOLS.append(tool)\n",
    "class Go:\n    BACK = Command(goto='ask')\ndef jump(s): return Go.BACK\ng.add_node('jump', jump)\n",
    "from langgraph.types import *\ndef jump(s): return Command(goto='ask')\ng.add_node('jump', jump)\n",
    "HANDLERS = {}\ndef jump(s):\n    run = HANDLERS.get(s['n'])\n    return run(s)\ng.add_node('jump', jump)\n",
    "from inner import part\ndef sub(s):\n    part(s)\n    return {'n': 1}\ng.add_node('sub', sub)\n"
    "--- inner.py\nfrom langgraph.types import Command\nLEAVE = Command(goto='ask', graph=Command.PARENT)\n",
    "match nodes:\n    case [other]: pass\ng.add_node('other', other).add_edge('ask', 'other')\n",
    "from steps import other\ng.add_node('other', other).add_edge('ask', 'other')\n"
    "--- steps.py\nfrom nodes import jump, other\nother = jump\n"
    "--- nodes.py\ndef jump(s): return Go('ask')\ndef other(s): return {'n': 1}\n",
    "from company_agents import fan_out\ndef pick(s): return fan_out(s)\n"
    "def route(s):\n    to = pick(s)\n    return to\ng.add_conditional_edges('ask', route, [END])\n",
    "from teams import team\ndef sub(s):\n    team.invoke(s)\n    return {'n': 1}\ng.add_node('sub', sub)\n"
    "--- teams.py\nfrom company_agents import build\nteam = build()\n",
], ids=[
    "path-map-is-a-tuple", "path-map-is-empty", "path-map-changed-through-an-alias", "edge-added-by-an-aliased-helper",
    "edge-added-in-another-file", "tool-registry", "command-in-a-class", "command-from-a-star-import",
    "handler-from-a-registry", "inner-graph-leads-out", "node-replaced-by-a-match-pattern",
    "node-replaced-where-it-is-passed-on", "path-from-an-installed-package", "graph-from-an-installed-package",
])
def test_a_graph_with_something_out_of_sight_keeps_its_finding(tmp_path, code):
    [found] = judge_graph(tmp_path, code)
    assert found.possible and "lead back" not in found.message


def test_a_loop_is_named_only_if_the_graph_has_it_when_compiled(tmp_path):
    back = "g.add_edge('other', 'ask')\n"
    [found] = judge_graph(tmp_path, "g.add_node('other', other).add_edge('ask', 'other')\n" + back)
    assert re.search(r"lead back .*\((ask -> other -> ask|other -> ask -> other)\)", found.message)
    [found] = judge_graph(tmp_path, "g.add_node('other', other).add_edge('ask', 'other')\n" + BUILD + back)
    assert "lead back" not in found.message


# Calls that get their options from a dictionary the project builds. The client sets no limit itself.
BUILT = "client = OpenAI()\n"
SEND = "client.chat.completions.create(**d)"


@pytest.mark.parametrize("expected, code", cases("""
#: certain made and filled in the same function
def f(q):
    d = dict(model='m')
    d['messages'] = q
    SEND
#: ok set in a nested dictionary
def f(q):
    base = {'timeout': 5}
    d = {'model': 'm', **base}
    SEND
#: possible set under a condition
def f(q):
    d = {}
    if q: d['timeout'] = 5
    SEND
#: possible removed on one path
def f(q):
    d = {'timeout': 5}
    if q: d.pop('timeout')
    SEND
#: certain set after the call
def f(q):
    d = {}
    SEND
    d['timeout'] = 5
#: certain returned by a method
class A:
    def options(self, q): return {'model': 'm', 'messages': q}
    def f(self, q): return client.chat.completions.create(**self.options(q))
#: certain passed in by every caller
def send(d): SEND
class A:
    def options(self): return {'model': 'm'}
    def f(self): return send(self.options())
#: unchecked a caller passes something unknown
def send(d): SEND
def f(q): send(q)
#: unchecked computed key
def f(q):
    d = {}
    d[q] = 5
    SEND
#: unchecked updated from out of sight
def f(q):
    d = {}
    d.update(q)
    SEND
#: unchecked another name for it
def f(q):
    d = {}
    e = d
    e['timeout'] = 5
    SEND
#: unchecked handed to other code
def f(q):
    d = {}
    fill(d)
    SEND
#: unchecked changed by a function inside
def f(q):
    d = {}
    def limit(): d['timeout'] = 5
    limit()
    SEND
#: unchecked kept on self
class A:
    def f(self, q):
        d = {}
        self.options = d
        self.prepare()
        SEND
#: unchecked method replaced by a subclass
class A:
    def options(self): return {}
    def f(self): return client.chat.completions.create(**self.options())
class B(A):
    def options(self): return {'timeout': 5}
#: unchecked decorated method
class A:
    @adds_limits
    def options(self): return {}
    def f(self): return client.chat.completions.create(**self.options())
#: unchecked may return something stored
class A:
    def options(self):
        if self.ready: return self.saved
        return {}
    def f(self): return client.chat.completions.create(**self.options())
"""))
def test_option_dictionaries(tmp_path, expected, code):
    assert judge(tmp_path, 1, HEAD + BUILT + code.replace("SEND", SEND)) == expected
