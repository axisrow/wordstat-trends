"""Проверка GET /status для cron. В stdout/stderr не выводим тело ответа."""

import http.client
import json
import sys
import urllib.request


def main(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            status = json.loads(response.read(65536))
        if not isinstance(status, dict) or type(status.get("stale")) is not bool or "last_error" not in status:
            raise ValueError
    except (OSError, ValueError, http.client.HTTPException):
        print("wordstat: /status недоступен или ответ некорректен", file=sys.stderr)
        return 2
    alerts = []
    if status["last_error"] == "auth":
        alerts.append("auth")
    if status["stale"]:
        alerts.append("stale")
    if alerts:
        print("wordstat:", ", ".join(alerts), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
