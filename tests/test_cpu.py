"""cpu 的测试：先测纯粹的放行规则，再用真实进程测排队、释放和信号。"""
import contextlib
import fcntl
import importlib.machinery
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "cpu"
loader = importlib.machinery.SourceFileLoader("cpu_tool", str(TOOL))
spec = importlib.util.spec_from_loader("cpu_tool", loader)
sys.dont_write_bytecode = True
cpu = importlib.util.module_from_spec(spec)
loader.exec_module(cpu)


def ticket(seq, kind="normal", cpus=4, state="waiting"):
    return {"seq": seq, "kind": kind, "cpus": cpus, "state": state}


class Admission(unittest.TestCase):
    def admit(self, *tickets, turn=0):
        return set(cpu.admit(list(tickets), 8, turn))

    def test_two_builds_run_and_the_third_waits(self):
        self.assertEqual(self.admit(ticket(1), ticket(2), ticket(3)), {1, 2})

    def test_running_tasks_use_up_the_budget(self):
        self.assertEqual(self.admit(ticket(1, state="running"), ticket(2, cpus=6)), set())

    def test_a_small_task_does_not_overtake_a_large_one(self):
        self.assertEqual(
            self.admit(ticket(1, state="running"), ticket(2, cpus=6), ticket(3, cpus=2)), set())

    def test_a_flexible_task_takes_what_is_left(self):
        flexible = [dict(ticket(seq), min=2) for seq in (2, 3)]
        busy = ticket(1, cpus=6, state="running")
        self.assertEqual(cpu.admit([busy, *flexible], 8, 0), {2: 2})
        self.assertEqual(cpu.admit(flexible, 8, 0), {2: 4, 3: 4})
        self.assertEqual(cpu.admit([dict(busy, cpus=2), *flexible], 8, 0), {2: 4, 3: 2})

    def test_a_flexible_task_waits_below_its_minimum(self):
        self.assertEqual(
            self.admit(ticket(1, cpus=7, state="running"), dict(ticket(2), min=2)), set())

    def test_long_tasks_share_six_cores_and_builds_pass_the_next(self):
        running = ticket(1, "long", 2, "running")
        self.assertEqual(
            self.admit(running, ticket(2, "long", 2), ticket(3, "long", 2),
                       ticket(4, "long", 2), ticket(5, cpus=2)), {2, 3, 5})
        self.assertEqual(self.admit(ticket(1, "long", 4, "running"), ticket(2, "long", 3)), set())

    def test_a_flexible_long_task_starts_beside_a_running_one(self):
        running = ticket(1, "long", 4, "running")
        second, third = (dict(ticket(seq, "long", 4), min=2) for seq in (2, 3))
        self.assertEqual(cpu.admit([running, second, third], 8, 0), {2: 2})
        self.assertEqual(cpu.admit([second, third], 8, 0), {2: 4, 3: 2})
        self.assertEqual(cpu.admit([running, ticket(4, cpus=3, state="running"), second], 8, 0), {})

    def test_a_small_long_task_does_not_overtake_a_large_one(self):
        self.assertEqual(
            self.admit(ticket(1, "long", 4, "running"), ticket(2, "long", 4),
                       ticket(3, "long", 2)), set())

    def test_long_tasks_do_not_pass_a_waiting_exclusive_task(self):
        self.assertEqual(
            self.admit(ticket(1, "long", 2, "running"), ticket(2, "exclusive", 8),
                       ticket(3, "long", 2), ticket(4)), {4})

    def test_exclusive_waits_for_running_tasks_and_holds_back_later_ones(self):
        self.assertEqual(
            self.admit(ticket(1, state="running"), ticket(2, "exclusive", 8), ticket(3)), set())

    def test_exclusive_starts_alone(self):
        self.assertEqual(self.admit(ticket(2, "exclusive", 8), ticket(3)), {2})

    def test_nothing_starts_beside_an_exclusive_task(self):
        self.assertEqual(
            self.admit(ticket(1, "exclusive", 8, "running"), ticket(2, cpus=1)), set())

    def test_builds_continue_while_a_long_task_delays_exclusive(self):
        self.assertEqual(
            self.admit(ticket(1, "long", 2, "running"), ticket(2, "exclusive", 8), ticket(3)), {3})

    def test_builds_that_waited_go_before_the_next_exclusive(self):
        tickets = [ticket(2, "exclusive", 8), ticket(3), ticket(9)]
        self.assertEqual(self.admit(*tickets, turn=5), {3})
        self.assertEqual(self.admit(tickets[0], tickets[2], turn=5), {2})


class Summary(unittest.TestCase):
    def test_reports_duration_kind_cores_and_status(self):
        self.assertEqual(cpu.summary("normal", 4, 754, 1),
                         "命令运行了 12 分钟（普通，4 核，不含排队），退出状态 1。")

    def test_corrects_the_kind_for_the_next_run(self):
        advice = "超过 30 分钟，下次请加 --long。"
        self.assertIn(advice, cpu.summary("normal", 4, 1801, 1))
        self.assertNotIn("下次", cpu.summary("normal", 4, 1800, 0))
        self.assertNotIn("下次", cpu.summary("long", 4, 1801, 0))
        self.assertIn("不到 30 分钟，下次不用加 --long。", cpu.summary("long", 4, 700, 0))
        self.assertNotIn("下次", cpu.summary("long", 4, 700, 1))  # 失败的运行可能提前结束
        self.assertNotIn("下次", cpu.summary("exclusive", 8, 9000, 0))


class Limits(unittest.TestCase):
    def test_parallelism_is_limited(self):
        env = cpu.limited_environment({}, "normal", 4)
        for name in ("CARGO_BUILD_JOBS", "RUST_TEST_THREADS", "CPU_QUEUE_CPUS"):
            self.assertEqual(env[name], "4")

    def test_a_smaller_existing_limit_is_kept(self):
        env = cpu.limited_environment(
            {"CARGO_BUILD_JOBS": "2", "RUST_TEST_THREADS": "10"}, "normal", 4)
        self.assertEqual((env["CARGO_BUILD_JOBS"], env["RUST_TEST_THREADS"]), ("2", "4"))

    def test_exclusive_keeps_the_environment_of_the_measurement(self):
        self.assertNotIn("CARGO_BUILD_JOBS", cpu.limited_environment({}, "exclusive", 8))

    def test_idle_share_survives_counter_wraparound(self):
        self.assertEqual(cpu.idle_share([0, 0, 0, 0], [30, 20, 50, 0]), 50)
        self.assertEqual(cpu.idle_share([0, 0, 2**32 - 10, 0], [60, 0, 30, 0]), 40)

    @unittest.skipUnless(sys.platform == "darwin", "reads Darwin counters")
    def test_real_counters_advance(self):
        before = cpu.cpu_ticks()
        time.sleep(1.5)
        after = cpu.cpu_ticks()
        self.assertGreater(sum(after), sum(before))
        self.assertTrue(0 <= cpu.idle_share(before, after) <= 100)


class Processes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("CPU_QUEUE_")}
        self.env.update(CPU_QUEUE_DIR=str(self.root / "state"), CPU_QUEUE_TOTAL="8",
                        CPU_QUEUE_POLL="0.05", CPU_QUEUE_TEST_IDLE="100")

    def start(self, *arguments, **options):
        env = dict(self.env, **options.pop("env", {}))
        process = subprocess.Popen(
            [sys.executable, str(TOOL), *map(str, arguments)], env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, **options)
        self.addCleanup(self.finish, process)
        return process

    @staticmethod
    def finish(process):
        # 结束整个进程组：只结束 cpu 时，它启动的命令会继续运行并占着输出管道。
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()

    def run_tool(self, *arguments, **options):
        process = self.start(*arguments, **options)
        out, err = process.communicate(timeout=30)
        return process.returncode, out, err

    def hold(self, name, *options):
        """启动一个占用额度的任务，直到删除它的 .go 文件才结束。"""
        go, up = self.root / (name + ".go"), self.root / (name + ".up")
        go.touch()
        script = 'touch "$1"; while [ -e "$2" ]; do sleep 0.05; done'
        process = self.start("run", *options, "--", "sh", "-c", script, "sh", up, go)
        return process, up, go

    def wait_for(self, condition, message):
        deadline = time.monotonic() + 20
        while not condition():
            self.assertLess(time.monotonic(), deadline, message)
            time.sleep(0.02)

    def test_output_and_exit_status_pass_through(self):
        code, out, _ = self.run_tool("run", "--", "sh", "-c", "echo $CARGO_BUILD_JOBS; exit 7")
        self.assertEqual((code, out), (7, "4\n"))

    def test_duration_is_reported_once_on_stderr(self):
        nested = [sys.executable, str(TOOL), "run", "--", "sh", "-c", "sleep 1.1; exit 3"]
        code, out, err = self.run_tool("run", "--", *nested)
        self.assertEqual((code, out), (3, ""))
        self.assertEqual(err, "cpu: 命令运行了 1 秒（普通，4 核，不含排队），退出状态 3。\n")

    def test_reported_duration_excludes_waiting(self):
        _, up, go = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        second = self.start("run", "--", "true")
        self.wait_for(lambda: "排队" in self.run_tool("status")[1], "second is not queued")
        time.sleep(2)
        go.unlink()
        _, err = second.communicate(timeout=30)
        self.assertIn("排到了", err)
        self.assertIn("命令运行了 0 秒", err)

    def test_help_explains_usage_and_exit_status(self):
        for arguments in (["--help"], ["run", "--help"]):
            code, out, _ = self.run_tool(*arguments)
            self.assertEqual(code, 0)
            for text in ("cpu run -- cargo test", "--exclusive", "75", "CPU_QUEUE_CPUS", "超过 30 分钟"):
                self.assertIn(text, out)

    def test_unwritable_state_is_explained(self):
        blocked = self.root / "blocked"
        blocked.mkdir(mode=0o500)
        code, out, err = self.run_tool("run", "--", "echo", "ran",
                                       env={"CPU_QUEUE_DIR": str(blocked / "state")})
        self.assertEqual((code, out), (73, ""))
        self.assertIn("状态目录", err)
        self.assertNotIn("Traceback", err)

    def test_missing_command_reports_127_and_releases(self):
        self.assertEqual(self.run_tool("run", "--", "/no/such/command")[0], 127)
        self.assertIn("没有任务", self.run_tool("status")[1])

    def test_waiting_task_starts_after_release(self):
        first, up, go = self.hold("a", "--cpus", "6")
        self.wait_for(up.exists, "first did not start")
        second, up2, go2 = self.hold("b", "--cpus", "4")
        self.wait_for(lambda: "排队" in self.run_tool("status")[1], "second is not queued")
        self.assertFalse(up2.exists())
        go.unlink()
        self.wait_for(up2.exists, "second did not start")
        go2.unlink()
        self.assertEqual((first.wait(20), second.wait(20)), (0, 0))

    def test_default_task_starts_with_two_cores_and_limits_its_command(self):
        _, up, _ = self.hold("a", "--cpus", "6")
        self.wait_for(up.exists, "holder did not start")
        show = "echo $CARGO_BUILD_JOBS $CPU_QUEUE_CPUS"
        code, out, _ = self.run_tool("run", "--max-wait", "10", "--", "sh", "-c", show)
        self.assertEqual((code, out), (0, "2 2\n"))
        code, _, _ = self.run_tool("run", "--cpus", "4", "--max-wait", "0.3", "--", "true")
        self.assertEqual(code, 75)

    def test_long_task_does_not_wait_for_all_requested_cores(self):
        _, up, _ = self.hold("a", "--long", "--cpus", "4")
        self.wait_for(up.exists, "holder did not start")
        show = "echo $CARGO_BUILD_JOBS $CPU_QUEUE_CPUS"
        code, out, _ = self.run_tool(
            "run", "--long", "--cpus", "4", "--max-wait", "10", "--", "sh", "-c", show)
        self.assertEqual((code, out), (0, "2 2\n"))

    def test_max_wait_gives_up_without_running(self):
        _, up, _ = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        code, out, _ = self.run_tool("run", "--max-wait", "0.3", "--", "echo", "ran")
        self.assertEqual((code, out), (75, ""))

    def test_killed_wrapper_keeps_the_budget_until_its_command_ends(self):
        first, up, go = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        first.kill()
        first.wait()
        self.assertEqual(self.run_tool("run", "--max-wait", "0.3", "--", "true")[0], 75)
        go.unlink()
        self.assertEqual(self.run_tool("run", "--max-wait", "10", "--", "true")[0], 0)

    def test_killed_waiting_task_leaves_the_queue(self):
        _, up, go = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        second, _, _ = self.hold("b", "--exclusive")
        self.wait_for(lambda: "排队" in self.run_tool("status")[1], "second is not queued")
        second.kill()
        second.wait()
        go.unlink()
        self.assertEqual(self.run_tool("run", "--max-wait", "10", "--", "true")[0], 0)

    def queued(self, count):
        return lambda: self.run_tool("status")[1].count("排队  #") == count

    def test_waiting_build_runs_between_two_exclusive_tasks(self):
        _, up, go = self.hold("a", "--exclusive")
        self.wait_for(up.exists, "first exclusive did not start")
        _, up2, _ = self.hold("b", "--exclusive")
        self.wait_for(self.queued(1), "second exclusive is not queued")
        _, up3, go3 = self.hold("c")
        self.wait_for(self.queued(2), "build is not queued")
        go.unlink()
        self.wait_for(up3.exists, "build did not start")
        self.assertFalse(up2.exists())
        go3.unlink()
        self.wait_for(up2.exists, "second exclusive did not start")

    def suspend_outside_mutex(self, process):
        """挂起进程，并保证它此刻没有持有 mutex。"""
        def suspended():
            process.send_signal(signal.SIGSTOP)
            time.sleep(0.05)
            with open(self.root / "state/mutex") as handle:
                for _ in range(20):
                    with contextlib.suppress(BlockingIOError):
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        return True
                    time.sleep(0.02)
            process.send_signal(signal.SIGCONT)
            return False
        self.wait_for(suspended, "could not suspend the process outside the mutex")

    def test_suspended_waiting_task_does_not_block_the_queue(self):
        self.env["CPU_QUEUE_STALE"] = "1"
        _, up, go = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        second, _, _ = self.hold("b", "--cpus", "8")
        self.wait_for(self.queued(1), "second is not queued")
        self.suspend_outside_mutex(second)
        go.unlink()
        self.assertEqual(self.run_tool("run", "--max-wait", "15", "--", "true")[0], 0)

    def test_waiting_task_of_another_version_does_not_block_the_queue(self):
        other = self.root / "cpu-other"
        # 另一个版本从不认为自己可以开始，但仍在排队和轮询。
        other.write_text(TOOL.read_text().replace(
            "def admit(tickets, total, turn):\n",
            "def admit(tickets, total, turn):\n    return {}\n", 1))
        old = subprocess.Popen([sys.executable, str(other), "run", "--cpus", "8", "--", "true"],
                               env=self.env, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
        self.addCleanup(self.finish, old)
        self.wait_for(self.queued(1), "other version is not queued")
        self.assertEqual(self.run_tool("run", "--max-wait", "5", "--", "true")[0], 0)

    def test_terminate_reaches_the_command(self):
        process, up, _ = self.hold("a")
        self.wait_for(up.exists, "command did not start")
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(20), 128 + signal.SIGTERM)
        self.assertIn("没有任务", self.run_tool("status")[1])

    def test_nested_run_does_not_deadlock(self):
        code, out, _ = self.run_tool(
            "run", "--cpus", "8", "--", sys.executable, TOOL, "run", "--cpus", "8", "--",
            "echo", "inner")
        self.assertEqual((code, out), (0, "inner\n"))

    def test_nested_exclusive_is_refused(self):
        code, out, _ = self.run_tool(
            "run", "--", sys.executable, TOOL, "run", "--exclusive", "--", "echo", "inner")
        self.assertEqual((code, out), (2, ""))

    def test_stale_ticket_variable_is_ignored(self):
        _, up, _ = self.hold("a", "--cpus", "8")
        self.wait_for(up.exists, "holder did not start")
        code, _, _ = self.run_tool("run", "--max-wait", "0.3", "--", "true",
                                   env={"CPU_QUEUE_TICKET": "999"})
        self.assertEqual(code, 75)

    def test_exclusive_gives_up_on_a_busy_host(self):
        code, out, err = self.run_tool("run", "--exclusive", "--idle-wait", "0.2", "--",
                                       "echo", "ran", env={"CPU_QUEUE_TEST_IDLE": "5"})
        self.assertEqual((code, out), (75, ""))
        self.assertIn("空闲", err)

    def test_invalid_requests_are_refused(self):
        for arguments in (["--cpus", "9"], ["--cpus", "0"], ["--long", "--cpus", "5"],
                          ["--exclusive", "--cpus", "2"]):
            with self.subTest(arguments):
                self.assertEqual(self.run_tool("run", *arguments, "--", "true")[0], 2)
        self.assertEqual(self.run_tool("run")[0], 2)

    def test_many_tasks_never_exceed_the_budget(self):
        log = self.root / "log"
        script = 'echo "+$1" >> "$2"; sleep 0.1; echo "-$1" >> "$2"'
        requests = [(3, []), (4, []), (2, ["--long"]), (8, ["--exclusive"]), (6, []), (1, [])] * 3
        processes = []
        for cpus, kind in requests:
            size = [] if "--exclusive" in kind else ["--cpus", cpus]
            processes.append(self.start("run", *kind, *size, "--", "sh", "-c", script,
                                        "sh", cpus, log))
        self.assertEqual([p.wait(60) for p in processes], [0] * len(requests))
        used, changes = 0, [int(line) for line in log.read_text().split()]
        for change in changes:
            used += change
            self.assertLessEqual(used, 8)
        self.assertEqual((used, len(changes)), (0, 2 * len(requests)))


if __name__ == "__main__":
    unittest.main()
