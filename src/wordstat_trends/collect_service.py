"""HTTP-эндпоинт запуска сбора по требованию (issue #24).

Наружу торчит одна операция: ``POST /collect`` с явным списком фраз плюс
``GET /status``. CDP не проксируется, произвольные команды браузеру не
принимаются, результаты наружу не отдаются — они, как и в расписании,
попадают в репозиторий коммитом.

Суточный планировщик живёт в этом же процессе отдельным потоком и проходит
через ту же блокировку, что и HTTP-запросы: эндпоинт дополняет расписание,
а второй сбор при активном получает 409, а не второй Chrome.

Без ``TRIGGER_TOKEN`` HTTP-часть не поднимается вовсе (fail closed):
эндпоинт без аутентификации не существует.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from wordstat_trends.collect.config import DynamicsWindow, default_window
from wordstat_trends.cookies_import import CookiesImportError, import_session_from_file
from wordstat_trends.graph.edges import ExportEdgeProvider
from wordstat_trends.graph.schedule import GRAPH_MAX_DEPTH, GRAPH_MAX_PHRASES, pick_pending
from wordstat_trends.graph.state import GraphStateError, GraphStateFile
from wordstat_trends.graph.traverse import TraversalLimits, TraversalState, run_traversal

log = logging.getLogger("wordstat_trends.collect_service")

# Верхняя граница размера запроса и элементов списка: «только POST с явным
# списком фраз», без попыток протащить через эндпоинт что-то ещё.
DEFAULT_MAX_PHRASES = 50
MAX_BODY_BYTES = 32 * 1024
MAX_PHRASE_LEN = 512


def _auth_failed(stderr: str, phrase: str) -> bool:
    # wordstat-cli d56e031: Click печатает «Error: …» либо «<фраза>: …»
    # без имени исключения. Сама фраза может совпасть с именем ошибки.
    message = "Wordstat requires an authenticated Yandex session in the attached Chrome"
    for line in stderr.splitlines():
        detail = line.removeprefix(f"{phrase}: ").removeprefix("Error: ")
        if detail == message or detail.partition(":")[0].split(".")[-1] == "AuthenticationRequiredError":
            return True
    return False


@dataclass
class Config:
    cdp_port: int = 9222
    phrases_file: Path = Path("/app/data/phrases.txt")
    cookies_file: Path = Path("/app/data/cookies.txt")
    results_dir: Path = Path("/app/data/results")
    git_dir: Path = Path("/app/data/repo")
    phrase_delay_s: float = 30.0
    collect_interval_s: float = 86400.0
    trigger_token: str | None = None
    trigger_port: int = 8899
    trigger_max_phrases: int = DEFAULT_MAX_PHRASES
    chrome_pid: int | None = None
    # Окно динамики (issue #5): пятилетний дефолт вместо платформенных 24 мес.
    # None → default_window() считается при запуске сбора.
    dynamics_window: DynamicsWindow | None = None
    # Обход графа запросов (issue #82): расширение словаря от seed-набора по
    # рёбрам top_related. Выключен по умолчанию: у расширения своя цена
    # (суточный бюджет фраз поверх seed-прогона), включают осознанно.
    graph_enabled: bool = False
    graph_state_file: Path = Path("/app/data/graph_state.json")
    graph_daily_budget: int = 10

    @classmethod
    def from_env(cls) -> Config:
        pid = os.environ.get("CHROME_PID")
        return cls(
            cdp_port=int(os.environ.get("CDP_PORT", "9222")),
            phrases_file=Path(os.environ.get("PHRASES_FILE", "/app/data/phrases.txt")),
            cookies_file=Path(os.environ.get("COOKIES_FILE", "/app/data/cookies.txt")),
            results_dir=Path(os.environ.get("RESULTS_DIR", "/app/data/results")),
            git_dir=Path(os.environ.get("GIT_DIR", "/app/data/repo")),
            phrase_delay_s=float(os.environ.get("PHRASE_DELAY_S", "30")),
            collect_interval_s=float(os.environ.get("COLLECT_INTERVAL_S", "86400")),
            trigger_token=os.environ.get("TRIGGER_TOKEN") or None,
            trigger_port=int(os.environ.get("TRIGGER_PORT", "8899")),
            trigger_max_phrases=int(os.environ.get("TRIGGER_MAX_PHRASES", str(DEFAULT_MAX_PHRASES))),
            chrome_pid=int(pid) if pid and pid.isdigit() else None,
            graph_enabled=os.environ.get("GRAPH_ENABLED", "").lower() in ("1", "true", "yes"),
            graph_state_file=Path(os.environ.get("GRAPH_STATE_FILE", "/app/data/graph_state.json")),
            graph_daily_budget=int(os.environ.get("GRAPH_DAILY_BUDGET", "10")),
        )


@dataclass
class _RunStatus:
    state: str = "idle"  # idle | running
    started_at: float | None = None
    phrases: list[str] = field(default_factory=list)
    collected: int = 0
    failed: int = 0
    last_error: str | None = None
    finished_at: float | None = None

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "phrases": self.phrases,
            "collected": self.collected,
            "failed": self.failed,
            "last_error": self.last_error,
        }


def bootstrap_session(cfg: Config) -> None:
    """Импорт cookies с тома и проверка авторизации ДО первого сбора (issue #51).

    ``scripts/upload_cookies.sh`` кладёт файл и перезапускает контейнер —
    здесь файл читается (только Яндекса-домены, формат Netscape cookies.txt),
    куки ставятся в Chrome через CDP, авторизация подтверждается тем же
    probe, что и живой сбор. Любая неудача завершает процесс (fail closed):
    сбор без сессии упирается в страницу входа на первой же фразе и жжёт
    суточные паузы. Файла нет — работаем с уже авторизованным профилем
    на томе; протухание такой сессии по-прежнему ловит сам ``wordstat collect``.

    Cookies никогда не логируются и не проходят через env — только путь
    к файлу в ``COOKIES_FILE``.
    """
    if not cfg.cookies_file.is_file():
        log.info("файл cookies не найден (%s) — сессия берётся из профиля на томе", cfg.cookies_file)
        return
    try:
        import_session_from_file(cfg.cookies_file, f"http://127.0.0.1:{cfg.cdp_port}")
    except CookiesImportError as exc:
        log.error("импорт cookies не удался: %s — сбор не запускаем (fail closed)", exc)
        raise SystemExit(2) from exc


class CollectService:
    """Сбор + блокировка от параллельного запуска + HTTP-интерфейс статуса."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._status = _RunStatus()
        self._last_export = self._latest_export()

    # --- статус ---------------------------------------------------------------

    def status(self) -> dict:
        return {**self._status.as_dict(), "stale": self._stale()}

    def _latest_export(self) -> float | None:
        # CLI пишет manifest.json ещё до первой успешной выгрузки.
        try:
            files = self.cfg.results_dir.glob("runs/*/*.parquet")
            return max((p.stat().st_mtime for p in files if p.is_file()), default=None)
        except OSError:
            log.warning("не удалось проверить свежесть выгрузок")
            return None

    def _stale(self) -> bool:
        latest = self._last_export
        return latest is None or time.time() - latest > 2 * self.cfg.collect_interval_s

    def _check_freshness(self) -> None:
        self._last_export = self._latest_export()
        if self._stale():
            log.critical("stale: нет выгрузок за два интервала сбора")

    def is_running(self) -> bool:
        return self._status.state == "running"

    # --- запуск сбора -----------------------------------------------------------

    def try_start(self, phrases: list[str]) -> bool:
        """Занять слот сбора; False, если сбор уже идёт (второй Chrome не нужен)."""
        if not self._lock.acquire(blocking=False):
            return False
        thread = threading.Thread(target=self._run_locked, args=(list(phrases),), daemon=True)
        thread.start()
        # Даём потоку встать в state=running, чтобы ответ 202 соответствовал
        # действительности (и параллельный запрос сразу получил 409).
        for _ in range(100):
            if self.is_running():
                break
            time.sleep(0.01)
        return True

    def _run_locked(
        self,
        phrases: list[str],
        *,
        graph_seeds: list[str] | None = None,
    ) -> None:
        """Прогон под блокировкой. ``graph_seeds`` задан — после сбора и коммита
        продвигаем обход графа (#82): только плановые прогоны расширяют
        словарь, HTTP-запрос с явным списком фраз граф не трогает.
        """
        assert self._lock.locked()
        self._status = _RunStatus(state="running", started_at=time.time(), phrases=phrases)
        try:
            self._collect(phrases)
            if graph_seeds is not None and self._status.last_error != "auth":
                self._graph_advance(graph_seeds)
        except Exception as exc:  # noqa: BLE001 — статус прогона важнее чистоты исключения
            if self._status.last_error != "auth":
                self._status.last_error = f"{type(exc).__name__}: {exc}"
            log.exception("прогон завершился ошибкой")
        finally:
            try:
                self._check_freshness()
            finally:
                self._status.state = "idle"
                self._status.finished_at = time.time()
                self._lock.release()

    def _collect(self, phrases: list[str]) -> None:
        self.cfg.results_dir.mkdir(parents=True, exist_ok=True)
        # Осознанный дефолт периода (issue #5): окно задаётся флагами CLI,
        # а не молчаливым 24-месячным дефолтом интерфейса. Валидация рамок —
        # до обращения к браузеру, в том числе для явно заданного окна.
        window = self.cfg.dynamics_window
        if window is None:
            window = default_window()
        else:
            window.validate()
        log.info("окно динамики: %s — %s (%s)", window.date_from, window.date_to, window.granularity)
        for i, phrase in enumerate(phrases):
            self._ensure_chrome_alive()
            log.info("сбор фразы <%s>", phrase)
            proc = subprocess.run(  # noqa: S603 — фиксированная команда, не пользовательский ввод
                [
                    "wordstat",
                    "collect",
                    phrase,
                    "--output-dir",
                    str(self.cfg.results_dir),
                    *window.cli_flags(),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                # Известное ограничение wordstat-cli#2: прогон может падать на
                # середине — фиксируем и идём дальше.
                self._status.failed += 1
                if _auth_failed(proc.stderr or "", phrase):
                    self._status.last_error = "auth"
                    log.critical("auth: сессия Яндекса недействительна, сбор остановлен")
                    if self._status.collected:
                        self._commit_results()
                    return
                log.warning("фраза <%s> не собрана (rc=%s), продолжаем", phrase, proc.returncode)
            else:
                self._status.collected += 1
            if i < len(phrases) - 1:
                time.sleep(self.cfg.phrase_delay_s)
        self._commit_results()

    def _ensure_chrome_alive(self) -> None:
        """Chrome жив? Если упал — завершаем процесс, Dokku поднимет контейнер."""
        alive = False
        if self.cfg.chrome_pid is not None:
            try:
                os.kill(self.cfg.chrome_pid, 0)
                alive = True
            except OSError:
                alive = False
        else:
            try:
                urllib.request.urlopen(  # noqa: S310 — фиксированный loopback-адрес
                    f"http://127.0.0.1:{self.cfg.cdp_port}/json/version", timeout=5
                ).read()
                alive = True
            except OSError:
                alive = False
        if not alive:
            log.critical("Chrome умер посреди прогона — выходим, Dokku перезапустит")
            os._exit(1)

    # Deploy key не должен попадать в индекс, даже если он лежит в рабочем
    # дереве и/или уже был добавлен раньше (issue #50). Одного .gitignore
    # мало: `git add .` не видит ignored-файлов, но ключ мог быть добавлен до
    # его появления. Pathspec-исключение — при каждом add, rm --cached —
    # страховка от уже отслеживаемого.
    _KEY_PATHSPECS = [":!.ssh_key", ":!**/.ssh_key"]

    def _stage_results(self, git: Path) -> None:
        """Доставить выгрузки из RESULTS_DIR в GIT_DIR/results перед коммитом (issue #57).

        Сбор пишет в RESULTS_DIR, а коммитит и пушит — репозиторий GIT_DIR;
        это разные каталоги, без копирования коммит уходил бы с пустым деревом.
        """
        src = self.cfg.results_dir
        if not src.is_dir():
            return
        try:
            shutil.copytree(src, git / "results", dirs_exist_ok=True)
        except OSError as exc:
            log.warning("копирование результатов в git-репозиторий не удалось: %s", exc)

    def _commit_results(self) -> None:
        """Результаты — коммитом в репозиторий (машинный ключ на томе), не в HTTP."""
        git = self.cfg.git_dir
        if not (git / ".git").is_dir():
            log.info("git-репозиторий результатов не настроен (%s), коммит пропущен", git)
            return
        self._stage_results(git)
        rm = subprocess.run(
            ["git", "-C", str(git), "rm", "-r", "--cached", "--ignore-unmatch",
             "--", ".ssh_key", "**/.ssh_key"],
            check=False, capture_output=True, text=True,
        )
        if rm.returncode != 0:
            log.warning("git rm --cached для ключа не удался (rc=%s): %s",
                        rm.returncode, rm.stderr.strip())
        add = subprocess.run(
            ["git", "-C", str(git), "add", ".", "--", *self._KEY_PATHSPECS],
            check=False, capture_output=True, text=True,
        )
        if add.returncode != 0:
            log.warning("git add результатов не удался (rc=%s): %s",
                        add.returncode, add.stderr.strip())
        # Страховка поверх кода возврата rm: если ключ каким-то образом остался
        # в индексе (битый индекс и т.п.), коммитить нельзя — коммит уехал бы
        # в origin вместе с ключом.
        still_tracked = subprocess.run(
            ["git", "-C", str(git), "ls-files", "--", ".ssh_key", "**/.ssh_key"],
            check=False, capture_output=True, text=True,
        )
        if still_tracked.stdout.strip():
            log.error("deploy key остался в индексе после исключения — "
                      "коммит и пуш результатов пропущены")
            return
        commit = subprocess.run(
            [
                "git", "-C", str(git),
                "-c", "user.name=collector", "-c", "user.email=collector@localhost",
                "commit", "-m", f"chore(data): автосбор {time.strftime('%Y-%m-%d', time.gmtime())}",
            ],
            check=False, capture_output=True, text=True,
        )
        if commit.returncode != 0:
            log.warning("коммит результатов не удался (не фатально)")
            return
        push = subprocess.run(
            ["git", "-C", str(git), "push", "--quiet", "origin", "HEAD:main"],
            check=False, capture_output=True, text=True,
        )
        if push.returncode != 0:
            log.warning("пуш результатов не удался (не фатально)")
        else:
            log.info("результаты закоммичены и отправлены")

    # --- планировщик ------------------------------------------------------------

    def scheduler_loop(self) -> None:
        """Первый прогон сразу, далее раз в COLLECT_INTERVAL_S — как в issue #8."""
        while True:
            self.scheduler_once()
            time.sleep(self.cfg.collect_interval_s)

    def scheduler_once(self) -> None:
        """Один плановый прогон по PHRASES_FILE; через ту же блокировку, что и HTTP.

        Лок берём явно и БЕЗ `with`: _run_locked сам отпускает его в finally —
        `with` дал бы второй release() и RuntimeError, убивающий поток
        планировщика после первого же прогона. Блокирующе — плановый прогон
        ждёт завершения запущенного по HTTP, а не конкурирует с ним.

        При включённом обходе графа (#82) к seed-набору добавляются фразы дня
        из фронтира (в пределах суточного бюджета) — тем же единственным
        Chrome, в том же прогоне, паузы ``phrase_delay_s`` действуют на все
        фразы подряд.
        """
        phrases = self._phrases_from_file()
        if phrases is None:
            self._check_freshness()
            log.info("список фраз не найден (%s), прогон по расписанию пропущен", self.cfg.phrases_file)
            return
        extra: list[str] = []
        if self.cfg.graph_enabled:
            extra = self._graph_phrases(phrases)
            if extra:
                log.info("обход графа: фразы дня из фронтира (бюджет %s): %s",
                         self.cfg.graph_daily_budget, extra)
        self._lock.acquire()
        self._run_locked(phrases + extra, graph_seeds=phrases if self.cfg.graph_enabled else None)

    # --- обход графа (issue #82) --------------------------------------------------

    def _graph_phrases(self, seeds: list[str], *, today: date | None = None) -> list[str]:
        """Фразы дня из фронтира обхода: приоритет + суточный бюджет.

        Бюджет списывается при планировании и сразу персистится: перезапуск
        контейнера среди дня не восстанавливает уже потраченный лимит (фраза
        могла быть собрана до падения). Ошибка чтения состояния не роняет
        seed-прогон — расширение пропускается, причина в логе и статусе.
        """
        store = GraphStateFile(self.cfg.graph_state_file)
        try:
            state, budget = store.load()
        except GraphStateError as exc:
            self._status.last_error = f"GraphStateError: {exc}"
            log.error("расширение пропущено: %s", exc)
            return []
        state = state if state is not None else TraversalState()
        iso_day = (today or date.today()).isoformat()
        if budget is None or budget["date"] != iso_day:
            budget = {"date": iso_day, "spent": 0}
        left = self.cfg.graph_daily_budget - budget["spent"]
        picked = pick_pending(state, left, exclude=set(seeds))
        if picked:
            try:
                store.save(state, {"date": iso_day, "spent": budget["spent"] + len(picked)})
            except OSError as exc:
                # Бюджет не списан на диск — не списываем и в прогон: иначе
                # собранные фразы достались бы обходу бесплатно, а рестарт
                # внутри дня потратил бы лимит заново. Seed-прогон не роняем.
                self._status.last_error = f"OSError: {exc}"
                log.error("расширение пропущено: состояние не записано (%s)", exc)
                return []
        return picked

    def _graph_advance(self, seeds: list[str]) -> None:
        """Продвинуть обход после прогона: раскрыть собранные фразы, сохранить.

        Ядро само оставляет фразы без экспорта во фронтире
        (``EdgesNotAvailable``) — их подберёт бюджет следующего дня, включая
        несобранный сегодня seed. Ошибка — состояние не трогаем: прогресс
        прошлого дня уже на диске, расширение повторится завтра.
        """
        try:
            provider = ExportEdgeProvider(self.cfg.results_dir / "runs")
            store = GraphStateFile(self.cfg.graph_state_file)
            state, budget = store.load()
            state = state if state is not None else TraversalState()
            budget = budget if budget is not None else {"date": date.today().isoformat(), "spent": 0}
            result = run_traversal(
                seeds,
                provider,
                TraversalLimits(max_phrases=GRAPH_MAX_PHRASES, max_depth=GRAPH_MAX_DEPTH),
                state,
            )
            store.save(result.state, budget)
            log.info(
                "обход графа: словарь %d фраз, фронтир %d, новых раскрытий %d%s%s",
                len(result.state.visited),
                len(result.state.frontier),
                result.provider_calls,
                ", обрезан по фразам" if result.truncated_by_phrases else "",
                ", обрезан по глубине" if result.truncated_by_depth else "",
            )
        except Exception as exc:  # noqa: BLE001 — seed-сбор уже закоммичен, расширение не критично
            self._status.last_error = f"{type(exc).__name__}: {exc}"
            log.exception("продвижение обхода не удалось — состояние не изменено")

    def _phrases_from_file(self) -> list[str] | None:
        try:
            lines = self.cfg.phrases_file.read_text().splitlines()
        except OSError:
            return None
        phrases = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
        return phrases or None

    # --- HTTP ---------------------------------------------------------------------

    def make_server(self) -> ThreadingHTTPServer:
        service = self

        class Handler(_TriggerHandler):
            trigger_service = service

        return ThreadingHTTPServer(("0.0.0.0", self.cfg.trigger_port), Handler)

    def serve_forever(self) -> None:
        with self.make_server() as httpd:
            log.info("HTTP-эндпоинт запуска сбора на 0.0.0.0:%s (CDP наружу не отдаётся)",
                     self.cfg.trigger_port)
            httpd.serve_forever()


class _TriggerHandler(BaseHTTPRequestHandler):
    trigger_service: CollectService
    server_version = "wordstat-trigger/1"

    # Стандартный шум в stderr не нужен — свои строки через logging.
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002, A003
        log.debug(format, *args)

    # --- утилиты ответа ------------------------------------------------------------

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        token = self.trigger_service.cfg.trigger_token
        expected = f"Bearer {token}".encode() if token else None
        return expected is not None and hmac.compare_digest(header.encode(), expected)

    # --- маршруты: ровно две операции, остальное не существует ----------------------

    def do_GET(self) -> None:  # noqa: N802 — имя метода диктует http.server
        if self.path == "/collect":
            self._json(405, {"error": "POST only"})
            return
        if self.path != "/status":
            self._json(404, {"error": "not found"})
            return
        self._json(200, self.trigger_service.status())

    def _method_not_allowed(self) -> None:
        self._json(405, {"error": "POST only"})

    do_PUT = _method_not_allowed  # noqa: N815 — имя метода диктует http.server
    do_PATCH = _method_not_allowed  # noqa: N815
    do_DELETE = _method_not_allowed  # noqa: N815

    def do_POST(self) -> None:  # noqa: N802
        svc = self.trigger_service
        if self.path != "/collect":
            self._json(404, {"error": "not found"})
            return
        if not svc.cfg.trigger_token:
            self._json(503, {"error": "endpoint disabled"})
            return
        if not self._authorized():
            log.warning("отказ: неверный токен, клиент %s", self.client_address[0])
            self._json(401, {"error": "unauthorized"})
            return

        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            length = -1  # мусорный заголовок — как отсутствующий, ответ 400, а не обрыв
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(400, {"error": "invalid body size"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(400, {"error": "invalid json"})
            return
        phrases = self._validate_phrases(payload)
        if isinstance(phrases, str):
            self._json(400, {"error": phrases})
            return

        # Кто, когда, какие фразы — единственный след при компрометации токена.
        log.info("запуск сбора: клиент=%s фразы=%s", self.client_address[0], phrases)
        if svc.try_start(phrases):
            self._json(202, {"status": "started", "phrases": phrases})
        else:
            log.warning("отказ: сбор уже идёт, клиент %s", self.client_address[0])
            self._json(409, {"error": "collection already running", "status": svc.status()})

    def _validate_phrases(self, payload: object) -> list[str] | str:
        limit = self.trigger_service.cfg.trigger_max_phrases
        if not isinstance(payload, dict) or not isinstance(payload.get("phrases"), list):
            return "expected json object with 'phrases' list"
        phrases: list[str] = []
        for item in payload["phrases"]:
            if not isinstance(item, str):
                return "phrases must be strings"
            phrase = item.strip()
            if not phrase:
                continue
            if len(phrase) > MAX_PHRASE_LEN:
                return f"phrase too long (>{MAX_PHRASE_LEN})"
            if phrase not in phrases:
                phrases.append(phrase)
        if not phrases:
            return "empty phrases list"
        if len(phrases) > limit:
            return f"too many phrases ({len(phrases)} > {limit})"
        return phrases


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    cfg = Config.from_env()
    # До планировщика и HTTP: сбор и эндпоинт не поднимаются без сессии,
    # когда она обязана прийти из cookies.txt (issue #51).
    bootstrap_session(cfg)
    svc = CollectService(cfg)
    threading.Thread(target=svc.scheduler_loop, daemon=True, name="scheduler").start()
    if cfg.trigger_token:
        svc.serve_forever()
    else:
        log.error("TRIGGER_TOKEN не задан — HTTP-эндпоинт отключён, работает только расписание")
        threading.Event().wait()  # планировщик — daemon, ждём вечно


if __name__ == "__main__":
    main()
