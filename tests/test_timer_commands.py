from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import httpx
import pytest

from localflow.commands import AtcTimerClient, TimerCommand, format_timer_command_notice, parse_timer_command
from localflow.commands.atc_client import build_command_payload, resolve_atc_launch_command


class TestTimerParser:
    REF_NOW = datetime(2026, 11, 29, 10, 0, 0)

    @pytest.mark.parametrize(
        "phrase, expected_seconds",
        [
            ("поставь таймер на 2 минуты", 120),
            ("Поставь таймер на две минуты.", 120),
            ("Ну поставь таймер на 5 минут, пожалуйста!", 300),
            ("установи таймер на 45 секунд", 45),
            ("таймер на полчаса", 1800),
            ("таймер на полторы минуты", 90),
            ("таймер на полтора часа", 5400),
            ("таймер на четверть часа", 900),
            ("поставь таймер на час", 3600),
            ("поставь таймер на минуту", 60),
            ("поставь таймер на 2 часа", 7200),
            ("поставь таймер на 1 час 15 минут", 4500),
            ("поставь таймер на двадцать пять минут", 1500),
            ("засеки 3 минуты", 180),
            ("set timer for 2 minutes", 120),
            ("Set a timer for one hour and 30 minutes.", 5400),
            ("timer for 10 seconds", 10),
        ],
    )
    def test_duration_commands(self, phrase: str, expected_seconds: int) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == "set_duration"
        assert cmd.seconds == expected_seconds

    @pytest.mark.parametrize(
        "phrase, exp_h, exp_m, exp_target, exp_seconds",
        [
            ("поставь таймер на 12 часов", 12, 0, "12:00", 7200),
            ("поставь таймер на двенадцать часов", 12, 0, "12:00", 7200),
            ("поставь таймер на 15:30", 15, 30, "15:30", 19800),
            ("поставь таймер на 15 30", 15, 30, "15:30", 19800),
            ("таймер до 12 часов", 12, 0, "12:00", 7200),
            ("таймер до 2 часов", 2, 0, "02:00", 57600),  # 10:00 -> next 02:00 is +16h
            ("поставь таймер на 2 часа дня", 14, 0, "14:00", 14400),
            ("поставь таймер на 7 часов вечера", 19, 0, "19:00", 32400),
            ("поставь таймер на 9 утра", 9, 0, "09:00", 82800),  # 10:00 -> next 09:00 is +23h
            ("поставь таймер на полночь", 0, 0, "00:00", 50400),
            ("set timer until 18:45", 18, 45, "18:45", 31500),
        ],
    )
    def test_until_commands(
        self, phrase: str, exp_h: int, exp_m: int, exp_target: str, exp_seconds: int
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == "set_until"
        assert cmd.hour == exp_h
        assert cmd.minute == exp_m
        assert cmd.target_time == exp_target
        assert cmd.seconds == exp_seconds

    @pytest.mark.parametrize(
        "phrase, expected_action",
        [
            ("таймер на паузу", "pause"),
            ("поставь таймер на паузу", "pause"),
            ("приостанови таймер", "pause"),
            ("pause timer", "pause"),
            ("продолжи таймер", "resume"),
            ("возобнови таймер", "resume"),
            ("сними таймер с паузы", "resume"),
            ("resume the timer", "resume"),
            ("останови таймер", "stop"),
            ("сбрось таймер", "stop"),
            ("отмени таймер", "stop"),
            ("выключи таймер", "stop"),
            ("stop timer", "stop"),
            ("reset timer", "stop"),
        ],
    )
    def test_control_commands(self, phrase: str, expected_action: str) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == expected_action

    @pytest.mark.parametrize(
        "phrase, expected_seconds",
        [
            ("добавь 5 минут к таймеру", 300),
            ("добавь к таймеру 2 минуты", 120),
            ("продли таймер на 10 минут", 600),
            ("таймер плюс 30 секунд", 30),
            ("add 5 minutes to timer", 300),
        ],
    )
    def test_add_commands(self, phrase: str, expected_seconds: int) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == "add"
        assert cmd.seconds == expected_seconds

    @pytest.mark.parametrize(
        "phrase",
        [
            "",
            "встретимся в 12 часов",
            "я вчера сказал поставь таймер на 2 минуты а он не сработал",
            "добавь 5 минут к видео",
            "поставь на паузу музыку",
            "таймер работает отлично",
            "давай сделаем паузу на 5 минут",
            "убавь 5 минут в документе",
            "давай сделаем короткий перерыв после встречи",
            "закрой окно браузера",
        ],
    )
    def test_non_commands_are_not_intercepted(self, phrase: str) -> None:
        assert parse_timer_command(phrase, now=self.REF_NOW) is None

    @pytest.mark.parametrize(
        "phrase, expected_seconds, expected_target",
        [
            ("убавь 5 минут на таймере", -300, None),
            ("минус 2 минуты на таймере", -120, None),
            ("таймер минус 30 секунд", -30, None),
            ("уменьши таймер на 10 минут", -600, None),
            ("убавь 2 минуты у таймера духовка", -120, "Духовка"),
            ("добавь 5 минут к таймеру духовка", 300, "Духовка"),
            ("subtract 3 minutes from timer", -180, None),
        ],
    )
    def test_subtract_and_targeted_add_commands(
        self, phrase: str, expected_seconds: int, expected_target: str | None
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == "add"
        assert cmd.seconds == expected_seconds
        assert cmd.target_note == expected_target

    @pytest.mark.parametrize(
        "phrase, expected_action, expected_new_window",
        [
            ("включи секундомер", "start_stopwatch", False),
            ("запусти секундомер", "start_stopwatch", False),
            ("новый секундомер", "start_stopwatch", True),
            ("start stopwatch", "start_stopwatch", False),
            ("секундомер на паузу", "pause", False),
            ("продолжи секундомер", "resume", False),
            ("сбрось секундомер", "stop", False),
        ],
    )
    def test_stopwatch_commands(
        self, phrase: str, expected_action: str, expected_new_window: bool
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == expected_action
        assert cmd.new_window is expected_new_window

    @pytest.mark.parametrize(
        "phrase, expected_action, expected_seconds, expected_note, expected_new_window",
        [
            ("новый таймер на 15 минут — духовка", "set_duration", 900, "Духовка", True),
            ("ещё один таймер на 5 минут", "set_duration", 300, None, True),
            ("второй таймер на 12:00 обед", "set_until", 7200, "Обед", True),
            ("new timer for 10 minutes", "set_duration", 600, None, True),
        ],
    )
    def test_new_window_timer_commands(
        self,
        phrase: str,
        expected_action: str,
        expected_seconds: int,
        expected_note: str | None,
        expected_new_window: bool,
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == expected_action
        assert cmd.seconds == expected_seconds
        assert cmd.note == expected_note
        assert cmd.new_window is expected_new_window

    @pytest.mark.parametrize(
        "phrase, expected_action, expected_target",
        [
            ("таймер духовка на паузу", "pause", "Духовка"),
            ("поставь таймер духовка на паузу", "pause", "Духовка"),
            ("продолжи таймер духовка", "resume", "Духовка"),
            ("сбрось таймер созвон", "stop", "Созвон"),
            ("закрой таймер созвон", "close", "Созвон"),
            ("закрой таймер", "close", None),
            ("close timer standup", "close", "Standup"),
        ],
    )
    def test_targeted_control_and_close_commands(
        self, phrase: str, expected_action: str, expected_target: str | None
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == expected_action
        assert cmd.target_note == expected_target

    @pytest.mark.parametrize(
        "phrase, expected_seconds, expected_note, expected_color, expected_new_window",
        [
            ("таймер помодоро", 1500, "Focus", "red", False),
            ("поставь помодоро", 1500, "Focus", "red", False),
            ("новый таймер помодоро", 1500, "Focus", "red", True),
            ("короткий перерыв", 300, "Break", "green", False),
            ("длинный перерыв", 900, "Long break", "green", False),
            ("pomodoro timer", 1500, "Focus", "red", False),
            ("short break", 300, "Break", "green", False),
            ("long break", 900, "Long break", "green", False),
        ],
    )
    def test_pomodoro_and_break_presets(
        self,
        phrase: str,
        expected_seconds: int,
        expected_note: str,
        expected_color: str,
        expected_new_window: bool,
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == "set_duration"
        assert cmd.seconds == expected_seconds
        assert cmd.note == expected_note
        assert cmd.color == expected_color
        assert cmd.new_window is expected_new_window

    def test_notice_formatting(self) -> None:
        assert format_timer_command_notice(TimerCommand(action="set_duration", seconds=120), "ru") == "⏱ Таймер: 2 мин"
        assert format_timer_command_notice(TimerCommand(action="set_duration", seconds=600, note="Созвон"), "ru") == "⏱ Таймер: 10 мин · Созвон"
        assert format_timer_command_notice(TimerCommand(action="set_until", target_time="12:00"), "ru") == "⏱ Таймер до 12:00"
        assert format_timer_command_notice(TimerCommand(action="pause"), "en") == "⏱ Timer paused"
        assert format_timer_command_notice(TimerCommand(action="add", seconds=300), "ru") == "⏱ +5 мин"
        assert format_timer_command_notice(TimerCommand(action="set_note", note="Созвон"), "ru") == "⏱ Подпись: Созвон"
        assert format_timer_command_notice(TimerCommand(action="set_note", note=""), "ru") == "⏱ Подпись убрана"

    @pytest.mark.parametrize(
        "phrase, expected_action, expected_note, expected_seconds, expected_target",
        [
            ("поставь таймер на 10 минут — созвон", "set_duration", "Созвон", 600, None),
            ("поставь таймер на 10 минут с подписью проверить духовку", "set_duration", "Проверить духовку", 600, None),
            ("поставь таймер на 12 часов обед", "set_until", "Обед", 7200, "12:00"),
            ("set timer for 5 minutes with label standup", "set_duration", "Standup", 300, None),
            ("подпиши таймер созвон", "set_note", "Созвон", None, None),
            ("назови таймер чай", "set_note", "Чай", None, None),
            ("поставь подпись таймера звонок", "set_note", "Звонок", None, None),
            ("убери подпись таймера", "set_note", "", None, None),
            ("label timer standup", "set_note", "Standup", None, None),
            ("clear timer label", "set_note", "", None, None),
        ],
    )
    def test_note_commands(
        self,
        phrase: str,
        expected_action: str,
        expected_note: str,
        expected_seconds: int | None,
        expected_target: str | None,
    ) -> None:
        cmd = parse_timer_command(phrase, now=self.REF_NOW)
        assert cmd is not None
        assert cmd.action == expected_action
        assert cmd.note == expected_note
        assert cmd.seconds == expected_seconds
        assert cmd.target_time == expected_target


class TestAtcClient:
    def test_build_command_payload(self) -> None:
        cmd = TimerCommand(action="set_until", seconds=7200, hour=12, minute=0, target_time="12:00")
        assert build_command_payload(cmd) == {
            "action": "set_until",
            "seconds": 7200,
            "hour": 12,
            "minute": 0,
            "second": 0,
            "target_time": "12:00",
        }

        preset_cmd = TimerCommand(
            action="set_duration",
            seconds=1500,
            note="Focus",
            new_window=True,
            color="red",
        )
        assert build_command_payload(preset_cmd) == {
            "action": "set_duration",
            "seconds": 1500,
            "note": "Focus",
            "new_window": True,
            "color": "red",
        }

        target_cmd = TimerCommand(action="pause", target_note="Духовка")
        assert build_command_payload(target_cmd) == {
            "action": "pause",
            "target_note": "Духовка",
        }

    def test_resolve_launch_command_candidates_and_explicit(self, tmp_path: Path) -> None:
        exe = tmp_path / "atc_x64.exe"
        exe.write_bytes(b"mz")
        assert resolve_atc_launch_command("", candidates=[exe]) == [str(exe)]
        assert resolve_atc_launch_command(f'"{exe}"') == [str(exe)]
        assert resolve_atc_launch_command("", candidates=[tmp_path / "missing.exe"]) is None

    def test_execute_succeeds_when_atc_already_running(self) -> None:
        seen: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "mode": "Timer"})

        client = AtcTimerClient(
            api_url="http://127.0.0.1:17823",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        res = client.execute(TimerCommand(action="set_duration", seconds=120))
        assert res.ok is True
        assert res.launched is False
        assert seen == [{"action": "set_duration", "seconds": 120}]

    def test_execute_auto_launches_atc_when_unreachable(self, tmp_path: Path, monkeypatch) -> None:
        exe = tmp_path / "atc.exe"
        exe.write_bytes(b"mz")
        state = {"running": False, "spawned": []}

        def fake_popen(cmd, **kwargs):
            state["spawned"].append(cmd)
            state["running"] = True
            return object()

        monkeypatch.setattr("localflow.commands.atc_client.subprocess.Popen", fake_popen)

        def handler(req: httpx.Request) -> httpx.Response:
            if not state["running"]:
                raise httpx.ConnectError("connection refused", request=req)
            if req.url.path == "/health":
                return httpx.Response(200, json={"ok": True, "app": "atc"})
            if req.url.path == "/api/command":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        client = AtcTimerClient(
            api_url="http://127.0.0.1:17823",
            launch_command=str(exe),
            startup_wait_sec=1.0,
            poll_interval_sec=0.01,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        res = client.execute(TimerCommand(action="set_duration", seconds=120))
        assert res.ok is True
        assert res.launched is True
        assert state["spawned"] == [[str(exe)]]

    def test_execute_returns_error_when_launch_missing(self, monkeypatch) -> None:
        monkeypatch.setattr("localflow.commands.atc_client.resolve_atc_launch_command", lambda _cmd: None)

        def handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=req)

        client = AtcTimerClient(
            api_url="http://127.0.0.1:17823",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        res = client.execute(TimerCommand(action="pause"))
        assert res.ok is False
        assert res.error == "launch_not_configured"
