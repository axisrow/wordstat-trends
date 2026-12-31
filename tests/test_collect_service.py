"""HTTP-эндпоинт запуска сбора (issue #24).

Проверяется контракт из issue: аутентификация по токену, только POST со
списком фраз, лимит списка, отказ при параллельном запуске (409, не второй
Chrome), наружу — только статус. Сбор подменяется заглушкой subprocess.
"""

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from wordstat_trends.collect_service import CollectService, Config

TOKEN = "test-token-123"


@pytest.fixture()
def service(tmp_path, monkeypatch):
    cfg = Config(
        phrases_file=tmp_path / "phrases.txt",
        results_dir=tmp_path / "results",
        git_dir=tmp_path / "repo",  # без .git — коммит просто пропускается
        phrase_delay_s=0,
        trigger_token=TOKEN,
        trigger_port=0,  # ThreadingHTTPServer выберет свободный порт
    )
    svc = CollectService(cfg)

    collected = []
    started = threading.Event()
    release = threading.Event()
    lock = threading.Lock()

    class FakeProc:
        returncode = 0

    def fake_run(cmd, **_):
        assert cmd[0] == "wordstat" and cmd[1] == "collect"
        with lock:
            collected.append(cmd[2])
        started.set()
        release.wait(timeout=10)
        return FakeProc()

    monkeypatch.setattr("wordstat_trends.collect_service.subprocess.run", fake_run)
    # Живость Chrome (падение → os._exit всего процесса) в тестах не проверяем.
    monkeypatch.setattr(CollectService, "_ensure_chrome_alive", lambda self: None)

    httpd = svc.make_server()
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield svc, f"http://127.0.0.1:{httpd.server_port}", collected, started, release
    httpd.shutdown()


def request(url, method="POST", token: str | None = TOKEN, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_status_idle(service):
    _, base, *_ = service
    code, body = request(f"{base}/status", method="GET", token=None)
    assert code == 200
    assert body["state"] == "idle"


def test_collect_requires_token(service):
    _, base, *_ = service
    assert request(f"{base}/collect", token=None)[0] == 401
    assert request(f"{base}/collect", token="wrong")[0] == 401


def test_only_post_on_collect(service):
    _, base, *_ = service
    assert request(f"{base}/collect", method="GET")[0] == 405
    assert request(f"{base}/collect", method="PUT")[0] == 405


def test_unknown_paths_404(service):
    _, base, *_ = service
    assert request(f"{base}/", method="GET", token=None)[0] == 404
    assert request(f"{base}/json/version", method="GET", token=None)[0] == 404  # CDP не проксируется
    assert request(f"{base}/anything", body={"phrases": ["x"]})[0] == 404


def test_collect_bad_payloads(service):
    _, base, *_ = service
    assert request(f"{base}/collect", body={})[0] == 400
    assert request(f"{base}/collect", body={"phrases": "не список"})[0] == 400
    assert request(f"{base}/collect", body={"phrases": [1]})[0] == 400
    assert request(f"{base}/collect", body={"phrases": []})[0] == 400
    assert request(f"{base}/collect", body={"phrases": ["   "]})[0] == 400


def test_collect_phrase_limit(service):
    _, base, *_ = service
    many = [f"фраза {i}" for i in range(51)]  # лимит по умолчанию 50
    code, body = request(f"{base}/collect", body={"phrases": many})
    assert code == 400
    assert "too many" in body["error"]


def test_collect_accepts_and_runs(service):
    svc, base, collected, started, release = service
    code, body = request(f"{base}/collect", body={"phrases": ["фраза", "фраза", " дубликат "]})
    assert code == 202
    assert body["phrases"] == ["фраза", "дубликат"]  # дубликаты и пробелы схлопнуты
    assert started.wait(timeout=5)
    code, status = request(f"{base}/status", method="GET", token=None)
    assert status["state"] == "running"
    release.set()
    for _ in range(200):
        if svc.status()["state"] == "idle":
            break
        threading.Event().wait(0.01)
    assert svc.status()["state"] == "idle"
    assert collected == ["фраза", "дубликат"]


def test_second_request_while_running_gets_409(service):
    _, base, _, started, release = service
    assert request(f"{base}/collect", body={"phrases": ["a"]})[0] == 202
    assert started.wait(timeout=5)
    code, body = request(f"{base}/collect", body={"phrases": ["b"]})
    assert code == 409
    assert body["error"] == "collection already running"
    release.set()


def test_scheduler_and_endpoint_share_lock(service):
    """Расписание и HTTP-запрос делят одну блокировку: пока идёт плановый прогон,
    запрос по HTTP получает 409. Поток планировщика не должен умирать после
    прогона (двойной release лока — регрессия из ревью PR #42)."""
    svc, base, _, started, release = service
    svc.cfg.phrases_file.write_text("# комментарий\nплановая фраза\n\n")
    thread_errors: list[BaseException] = []

    def excepthook(args):
        thread_errors.append(args.exc_value)

    default_hook = threading.excepthook
    threading.excepthook = excepthook
    try:
        scheduler = threading.Thread(target=svc.scheduler_once, daemon=True)
        scheduler.start()
        assert started.wait(timeout=5)
        assert request(f"{base}/collect", body={"phrases": ["c"]})[0] == 409
        release.set()
        scheduler.join(timeout=10)
    finally:
        threading.excepthook = default_hook
    assert not scheduler.is_alive(), "поток планировщика умер или завис"
    assert not thread_errors, f"исключение в потоке планировщика: {thread_errors}"
    # Лок действительно отпущен ровно один раз — следующий запуск возможен.
    assert svc.try_start(["ещё фраза"])
    release.set()
    for _ in range(200):
        if svc.status()["state"] == "idle":
            break
        threading.Event().wait(0.01)
    assert svc.status()["phrases"] == ["ещё фраза"]


def test_collect_garbage_content_length_is_400(service):
    """Мусорный Content-Length — осмысленный 400, а не оборванное соединение.
    http.client сам валидирует заголовок, поэтому сырой сокет."""
    import socket
    from urllib.parse import urlparse

    _, base, *_ = service
    parsed = urlparse(base)
    with socket.create_connection((parsed.hostname, parsed.port), timeout=10) as sock:
        sock.sendall(
            b"POST /collect HTTP/1.0\r\n"
            b"Host: trigger\r\n"
            b"Authorization: Bearer " + TOKEN.encode() + b"\r\n"
            b"Content-Length: \xd0\xbd\xd0\xb5-\xd1\x87\xd0\xb8\xd1\x81\xd0\xbb\xd0\xbe\r\n\r\n"
        )
        # Ответ читаем до EOF (сервер отвечает HTTP/1.0 и закрывает соединение):
        # один recv может вернуть только заголовки — тело прилетит следующим чанком.
        chunks = []
        while True:
            part = sock.recv(4096)
            if not part:
                break
            chunks.append(part)
    data = b"".join(chunks).decode("utf-8", "replace")
    status_line, _, rest = data.partition("\r\n")
    assert " 400 " in status_line, f"ожидали 400, получили: {status_line}"
    assert "invalid body size" in rest


def test_commit_results_delivers_files_to_git(tmp_path):
    """Контракт issue #57: RESULTS_DIR и GIT_DIR — разные каталоги, копирование
    делает сам сервис. После _commit_results() выгрузки лежат в git-репозитории
    (в индексе), без ручной раскладки. Пуш без origin не фатален — не проверяем."""
    results = tmp_path / "results"
    git = tmp_path / "repo"
    (results / "2026-09-08").mkdir(parents=True)
    (results / "2026-09-08" / "phrase.json").write_text("{}", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(git)], check=True)
    svc = CollectService(Config(results_dir=results, git_dir=git))
    svc._commit_results()
    ls = subprocess.run(
        ["git", "-C", str(git), "ls-files"], check=True, capture_output=True, text=True
    )
    assert "results/2026-09-08/phrase.json" in ls.stdout.splitlines()


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("TRIGGER_TOKEN", "t")
    monkeypatch.setenv("TRIGGER_PORT", "9001")
    monkeypatch.setenv("PHRASE_DELAY_S", "5")
    cfg = Config.from_env()
    assert cfg.trigger_token == "t"
    assert cfg.trigger_port == 9001
    assert cfg.phrase_delay_s == 5.0


def test_no_token_means_no_endpoint(monkeypatch):
    """Fail closed: без TRIGGER_TOKEN конфигурация не включает эндпоинт,
    main() в этом случае не поднимает HTTP-сервер (см. collect_service.main)."""
    monkeypatch.delenv("TRIGGER_TOKEN", raising=False)
    cfg = Config.from_env()
    assert cfg.trigger_token is None
    service = (Path(__file__).resolve().parents[1] / "src" / "wordstat_trends" / "collect_service.py").read_text()
    assert "if cfg.trigger_token:" in service


# --- issue #50: deploy key не попадает в коммит результатов -------------------

FAKE_KEY = "-----BEGIN OPENSSH PRIVATE KEY-----\nFAKE, не настоящий ключ\n-----END OPENSSH PRIVATE KEY-----\n"


def _init_results_repo(tmp_path: Path) -> tuple[Path, CollectService]:
    """Мини-копия прод-раскладки: repo/results с файлом результата и сервис."""
    repo = tmp_path / "repo"
    results = repo / "results"
    results.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (results / "2026-09-08.json").write_text("{}", encoding="utf-8")
    svc = CollectService(Config(
        phrases_file=tmp_path / "phrases.txt",
        results_dir=results,
        git_dir=repo,
        phrase_delay_s=0,
    ))
    return repo, svc


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def test_commit_results_ignores_ssh_key_in_worktree(tmp_path):
    """Фиктивный ключ в рабочем дереве не попадает ни в staged, ни в коммит."""
    repo, svc = _init_results_repo(tmp_path)
    (repo / ".ssh_key").write_text(FAKE_KEY, encoding="utf-8")

    svc._commit_results()

    tracked = _git(repo, "ls-files").split()
    assert ".ssh_key" not in tracked, f"ключ в индексе: {tracked}"
    assert "results/2026-09-08.json" in tracked
    head_tree = _git(repo, "ls-tree", "-r", "--name-only", "HEAD").split()
    assert ".ssh_key" not in head_tree, f"ключ в коммите: {head_tree}"
    assert "results/2026-09-08.json" in head_tree


def test_commit_results_untracks_previously_added_ssh_key(tmp_path):
    """Худший случай: ключ уже отслеживался до защиты. Сервис вычищает его
    из индекса своим коммитом, а не полагается на .gitignore/расположение."""
    repo, svc = _init_results_repo(tmp_path)
    (repo / ".ssh_key").write_text(FAKE_KEY, encoding="utf-8")
    _git(repo, "add", ".ssh_key")
    _git(repo, "-c", "user.name=setup", "-c", "user.email=setup@localhost",
         "commit", "-q", "-m", "init: ключ попал в репозиторий")

    svc._commit_results()

    head_tree = _git(repo, "ls-tree", "-r", "--name-only", "HEAD").split()
    assert ".ssh_key" not in head_tree, f"ключ остался в HEAD: {head_tree}"
    assert "results/2026-09-08.json" in head_tree
    # ключ продолжает жить на диске — удаляем только из индекса
    assert (repo / ".ssh_key").read_text(encoding="utf-8") == FAKE_KEY


class _Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_commit_results_skips_commit_when_rm_fails_and_key_stays_tracked(
    tmp_path, monkeypatch, caplog
):
    """Ревью PR #55: отказ `git rm --cached` не должен проходить молча.
    Если ключ остался в индексе — коммит и пуш пропускаются (иначе ключ
    уехал бы в origin), ошибки логируются."""
    import logging

    repo, svc = _init_results_repo(tmp_path)
    (repo / ".ssh_key").write_text(FAKE_KEY, encoding="utf-8")
    _git(repo, "add", ".ssh_key")
    _git(repo, "-c", "user.name=setup", "-c", "user.email=setup@localhost",
         "commit", "-q", "-m", "init: ключ попал в репозиторий")

    real_run = subprocess.run

    def rm_failing_run(cmd, **kwargs):
        if "rm" in cmd[:4]:  # только git rm --cached падает, остальное — честно
            return _Proc(returncode=1, stderr="error: index file corrupt")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr("wordstat_trends.collect_service.subprocess.run", rm_failing_run)

    with caplog.at_level(logging.WARNING, logger="wordstat_trends.collect_service"):
        svc._commit_results()

    # отказ зафиксирован в логах, с stderr
    assert any("git rm --cached" in r.message and "index file corrupt" in r.message
               for r in caplog.records)
    assert any("остался в индексе" in r.message for r in caplog.records)
    # коммит не сделан: HEAD остался setup-коммитом, результат не уехал
    log_lines = _git(repo, "log", "--format=%s").splitlines()
    assert log_lines == ["init: ключ попал в репозиторий"]


@pytest.mark.parametrize("error", [
    "Error: Wordstat requires an authenticated Yandex session in the attached Chrome",
    "вторая: Wordstat requires an authenticated Yandex session in the attached Chrome\nСобрано 0 из 1",
    "wordstat.errors.AuthenticationRequiredError: secret",
])
def test_scheduler_stops_on_auth(service, monkeypatch, caplog, error):
    svc, base, *_ = service
    svc.cfg.phrases_file.write_text("первая\nвторая\nтретья")
    svc.cfg.graph_enabled = True
    svc.cfg.graph_state_file = svc.cfg.results_dir.parent / "graph.json"
    calls = []
    pauses = []
    commits = []

    def collect(cmd, **kwargs):
        calls.append(cmd[2])
        return subprocess.CompletedProcess(cmd, int(len(calls) > 1), stderr=error)

    monkeypatch.setattr(subprocess, "run", collect)
    monkeypatch.setattr("wordstat_trends.collect_service.time.sleep", pauses.append)
    monkeypatch.setattr(svc, "_commit_results", lambda: commits.append(True))
    monkeypatch.setattr(svc, "_graph_advance", lambda _: pytest.fail("auth"))
    svc.scheduler_once()
    _, status = request(f"{base}/status", method="GET", token=None)
    assert calls == ["первая", "вторая"]
    assert pauses == [0] and commits == [True]
    assert status["last_error"] == "auth"
    assert status["collected"] == status["failed"] == 1
    assert "secret" not in caplog.text


def test_regular_failure_continues(service, monkeypatch):
    svc, *_ = service
    svc.cfg.phrases_file.write_text("AuthenticationRequiredError\nдругая")
    outcomes = iter([1, 0])

    def collect(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, next(outcomes), stderr="AuthenticationRequiredError: timeout")

    monkeypatch.setattr(subprocess, "run", collect)
    svc.scheduler_once()
    assert svc.status()["last_error"] is None
    assert svc.status()["collected"] == svc.status()["failed"] == 1


def test_freshness_without_successful_run(service, monkeypatch, caplog):
    import os

    svc, base, *_ = service
    svc.cfg.collect_interval_s = 10
    run = svc.cfg.results_dir / "runs" / "today"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text("{}")
    svc.scheduler_once()
    assert "stale" in caplog.text
    assert request(f"{base}/status", method="GET", token=None)[1]["stale"] is True
    export = run / "dynamics.parquet"
    export.write_bytes(b"fixture")
    os.utime(export, (100, 100))
    monkeypatch.setattr("wordstat_trends.collect_service.time.time", lambda: 120)
    svc.scheduler_once()
    assert svc.status()["stale"] is False
    monkeypatch.setattr("wordstat_trends.collect_service.time.time", lambda: 121)
    assert svc.status()["stale"] is True


def test_operator_check(service):
    import sys

    svc, base, *_ = service
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_freshness.py"

    def probe(path="/status"):
        return subprocess.Popen(
            [sys.executable, str(script), base + path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

    svc._status.phrases = ["secret"]
    svc._status.last_error = "auth"
    proc = probe()
    assert proc.communicate(timeout=10) == ("", "wordstat: auth, stale\n")
    assert proc.returncode == 1
    export = svc.cfg.results_dir / "runs" / "today" / "dynamics.parquet"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"fixture")
    svc.scheduler_once()
    proc = probe()
    assert proc.communicate(timeout=10) == ("", "wordstat: auth\n")
    assert proc.returncode == 1
    svc._status.last_error = None
    proc = probe()
    assert proc.communicate(timeout=10) == ("", "")
    assert proc.returncode == 0
    proc = probe("/missing")
    proc.communicate(timeout=10)
    assert proc.returncode == 2
