"""Which secrets are reported, how surely and where. All values are invented or published samples.

Values shaped like real keys are joined from parts, so that none is stored here.
"""

import time

import pytest

from airworthy.report_text import render
from airworthy.scanner import scan

VALUE = "Zx81qLm42p" + "RtV7sK93nB"
HEX = "3f9a1c7be2d84506" + "9f1e2b7c8d9a0b1c"
MIXED = "q7Rz2Lx9Vb4Nc8Tf" + "1Yh6Jd3Gk5Wp0Ms2" + "Xa7Ue4Io9Ls1Dv6B"  # 48 characters
UUID = "7c1e94ab-3d52-4f08-" + "9b6a-e05d28c3f71b"
SHAPES = {
    "sk-": MIXED, "sk-proj-": MIXED, "sk-svcacct-": MIXED, "sk-ant-api03-": MIXED, "sk-lf-": UUID, "sk-or-v1-": HEX * 2,
    "gsk_": MIXED, "hf_": MIXED[:34], "ghp_": MIXED[:36], "github_pat_": f"{MIXED[:22]}_{MIXED}{MIXED[:11]}",
    "AKIA": "Q3ZT7LMW" + "XK2VBNRC", "AIza": MIXED[:35], "xoxb-": f"418306275914-7203958146027-{MIXED[:24]}",
    "sk_live_": MIXED[:24], "glpat-": MIXED[:20], "lsv2_pt_": f"{HEX}_{HEX[:10]}",
}


def scan_files(tmp_path, **files):
    folder = tmp_path / "app"
    folder.mkdir(exist_ok=True)
    for name, code in files.items():
        path = folder / f"{name.replace('__', '/')}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(code + "\n", encoding="utf-8")
    return scan(folder)


def found(tmp_path, **files):
    """File, line and doubt of each finding. No secret may be shown."""
    result = scan_files(tmp_path, **files)
    assert VALUE not in render(result)
    return sorted((f.file, f.line, f.possible) for f in result.findings if f.rule_id == 5)


@pytest.mark.parametrize("prefix", SHAPES)
def test_real_key_shapes_are_confirmed(tmp_path, prefix):
    assert found(tmp_path, a=f"# {prefix}{SHAPES[prefix]}") == [("a.py", 1, False)]


@pytest.mark.parametrize("text", [
    "https://news.example/sk-hynix-hbm3e-12-layer-2024", "sk-telecom-q3-2024-results", "sk-wikipedia-corpus-20240101",
    "hf_AutoModelForCausalLM", "hf_loadtokenizerandmodel", "AKIA" + "IOSFODNN7EXAMPLE",
    "sk_test_" + "4eC39HqLyjWDarjtT1zdp7dc", "sk-" + "1234567890abcdef" * 2, "sk-" + "0" * 32, "AKIA" + "X" * 16,
    "hf_" + "YourTokenGoesHereAbcdefgh", "gsk_" + "yourgroqapikeygoeshere",
])
def test_ordinary_text_and_sample_keys_are_not_keys(tmp_path, text):
    assert found(tmp_path, a=f"# {text}\nx = '{text}'") == []


@pytest.mark.parametrize("code", [
    "S = {'password': 'string'}", "S = {'password': 'VARCHAR(255)'}", "S = {'password': 'required'}",
    "S = {'password': 'PasswordInput'}", "DE = {'password': 'Passwort'}", "ES = {'password': 'Contraseña'}",
    "C = {'api_key': 'missing_api_key'}", "WRONG_PASSWORD = 'auth/wrong-password'",
    "RESET_PASSWORD = '/auth/reset-password'",
    "api_key = 'vault:kv/openai#key'", "secret = 'arn:aws:secretsmanager:eu-west-1:123456789012:secret:shop-AbC123'",
    "secret = 'projects/12345/secrets/openai-key/versions/3'", "api_key = '/shop/prod/openai/api_key'",
    "api_key = 'X-Goog-Api-Key'", "api_key = 'token-abc123'", "api_key = 'sk-1234'", "api_key = 'lm_studio'",
    "api_key = 'no_key'", "api_key = 'fake-key'", "api_key = 'undefined'", "secret = '[REDACTED]'",
    "L = ('OPENAI_API_KEY=', 'ANTHROPIC_API_KEY=', 'AWS_SECRET_ACCESS_KEY=', 'AWS_SESSION_TOKEN=', 'REGION=')",
    "L = ('OPENAI_API_KEY:', 'GROQ_API_KEY:')", "L = ('password=', 'db_password=', 'openai_api_key=', 'groq_api_key=')",
    "api_key = 'not-needed-for-the-demo'", "U = 'http://localhost:8000?email=demo@shop.example'",
])
def test_values_that_are_not_secrets(tmp_path, code):
    assert found(tmp_path, a=code) == []


@pytest.mark.parametrize("code", [
    f"KEY = '{HEX}'\nOpenAI(api_key=KEY)", f"API_KEY = os.getenv('API_KEY', '{VALUE}')",
    f"DB_PASSWORD = os.environ.get('DB_PASSWORD', '{VALUE}')", f"API_KEY = os.getenv('API_KEY') or '{VALUE}'",
    f"os.environ.setdefault('OPENAI_API_KEY', '{VALUE}')", f"api_key = SecretStr('{VALUE}')",
    f"api_key: str = Field(default='{VALUE}')", f"api_key = '{VALUE}' if DEBUG else load()",
    f"p.add_argument('--api-key', default='{VALUE}')", f"API_KEYS = ['{VALUE}']", f"API_KEY_PROD = '{VALUE}'",
    f"OPENAI_API_KEY_2 = '{VALUE}'", f"H = {{'Authorization': '{VALUE}'}}", f"if password == '{VALUE}': pass",
    f"L = ('OPENAI_API_KEY=', 'GROQ_API_KEY=', '{VALUE}')", f"api_key = '{VALUE}='", "password = 'sunshine='",
    "password = 'hunter2'", "password = 'Summer2024'", "password = 'Your$ecret91x'", "api_key = 'k9Example7Zq81LmTt'",
    f"U = 'https://hooks.slack.com/services/T0{HEX[:8].upper()}/B0{HEX[8:16].upper()}/{MIXED[:24]}'",
    f"U = 'https://user:{VALUE}@shop.example/?email=demo@shop.example'",
    f"K = '''-----BEGIN {'PRIVATE'} KEY-----\n{MIXED}\n-----END {'PRIVATE'} KEY-----'''",
    f"F = {{'apiKey': 'AIza{SHAPES['AIza']}', 'authDomain': 'shop.example'}}",
])
def test_possible_secrets(tmp_path, code):
    assert found(tmp_path, a=code) == [("a.py", 1, True)]


@pytest.mark.parametrize("imported, used", [
    ("from .settings import KEY as K", "K"), ("from shop import settings", "settings.KEY"),
    ("from shop.settings import Config", "Config.KEY"),
])
def test_a_key_from_another_file_is_reported_where_it_is_written(tmp_path, imported, used):
    settings = f"import os\nKEY = '{HEX}'" if "Config" not in used else f"class Config:\n    KEY = '{HEX}'"
    files = {"shop__settings": settings, "shop__ai": f"{imported}\nclient = OpenAI(api_key={used})"}
    assert found(tmp_path, **files) == [("shop/settings.py", 2, True)]


def test_only_random_values_are_reported_in_test_folders(tmp_path):
    fixtures = "f(api_key='test-key', secret='secret', password='password123')\nD = 'postgres://test:test1234@db/x'"
    real = f"f(api_key='{HEX}')\nH = 'Bearer {VALUE}'\nD = 'postgres://shop:{VALUE}@db/x'"
    expected = [("tests/real.py", line, True) for line in (1, 2, 3)]
    assert found(tmp_path, tests__fixtures=fixtures, tests__real=real) == expected


def test_lines_inside_triple_quotes_and_the_surest_key_of_a_line(tmp_path):
    text = f"T = '''\\\none\n\nAuthorization: Bearer {VALUE}\npostgres://shop:{VALUE}@db/x\n'''"
    assert found(tmp_path, a=text) == [("a.py", 4, True), ("a.py", 5, True)]
    assert found(tmp_path, a=f"K = 'sk-{VALUE}', 'sk-{MIXED}'") == [("a.py", 1, False)]


def test_report_rulers_survive_and_large_files_are_quick(tmp_path):
    assert "=" * 60 in render(scan_files(tmp_path, a="password = '======'"))
    users = "".join(f"    {{'password': 'Zq{i:05}pw{i * 7}'}},\n" for i in range(4000))
    began = time.perf_counter()
    result = scan_files(tmp_path, a=f"USERS = [\n{users}]", b=f"T = '{'sk-' * 20000}'")
    render(result)
    assert len([f for f in result.findings if f.rule_id == 5]) == 4000
    assert time.perf_counter() - began < 20  # about 50 seconds when every value was searched for separately
