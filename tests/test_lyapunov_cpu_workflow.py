"""CPU calibration orchestration with fake launchers; no model is measured."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT/"scripts/run_lyapunov_calibration_cpu.sh"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


class LyapunovCPUWorkflowTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)/"repository with spaces"
        (root/"scripts").mkdir(parents=True)
        shutil.copy2(WORKFLOW, root/"scripts"/WORKFLOW.name)
        fixture = root/"fixture.py"
        fixture.write_text('''import json, os, signal, subprocess, sys
from pathlib import Path
stage = sys.argv[1]
trace = Path(os.environ["WORKFLOW_TRACE"])
with trace.open("a") as handle:
    handle.write(json.dumps(dict(stage=stage, arguments=sys.argv[2:], cwd=os.getcwd(),
        pid=os.getpid(), environment=dict(os.environ)))+"\\n")
if stage == "measurement" and os.environ.get("WORKFLOW_SIGNAL_TEST") == "1":
    child_code = """import os, signal, sys
from pathlib import Path
def stop(signum, frame):
    Path(os.environ['WORKFLOW_CHILD_STOPPED']).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
Path(os.environ['WORKFLOW_CHILD_READY']).touch()
while True: signal.pause()
"""
    child = subprocess.Popen([sys.executable, "-c", child_code])
    def stop(signum, frame):
        # Deliberately do not forward TERM: the wrapper must stop the group.
        child.wait(timeout=5)
        sys.exit(143)
    signal.signal(signal.SIGTERM, stop)
    child.wait()
sys.exit(int(os.environ.get("WORKFLOW_MEASUREMENT_EXIT", "0")) if stage == "measurement" else 0)
''')
        for name, stage in (("rst.sh", "measurement"), ("plot_all.sh", "analysis")):
            path = root/name
            path.write_text(f'#!/bin/bash\nexec "$PYTHON" "$WORKFLOW_FIXTURE" {stage} "$@"\n')
            path.chmod(0o755)
        fake_bin = root/"fake-bin"
        fake_bin.mkdir()
        uname = fake_bin/"uname"
        uname.write_text('#!/bin/bash\ntouch "$WORKFLOW_UNAME_CALLED"\nprintf "Linux\\n"\n')
        uname.chmod(0o755)
        env = dict(os.environ)
        env.update(PYTHON=sys.executable, PATH=str(fake_bin)+os.pathsep+env.get("PATH", ""),
            WORKFLOW_TRACE=str(root/"trace.jsonl"), WORKFLOW_FIXTURE=str(fixture),
            WORKFLOW_UNAME_CALLED=str(root/"uname-called"),
            WORKFLOW_CHILD_READY=str(root/"child-ready"),
            WORKFLOW_CHILD_STOPPED=str(root/"child-stopped"))
        return root, env

    def invoke(self, root, env, *args):
        return subprocess.run(["bash", str(root/"scripts"/WORKFLOW.name), *args],
            cwd=root.parent, env=env, capture_output=True, text=True, timeout=15)

    def rows(self, root):
        path = root/"trace.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_success_runs_measurement_then_analysis_with_fixed_inputs_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            env.update(X_NAV_OUTPUT="wrong", X_NAV_EXECUTE="0", X_NAV_PROTOCOL="wrong",
                X_NAV_RESUME="1", X_DATASET="electricity", X_RANDOM="stale",
                RESULTS_DIR="wrong", OUTDIR="wrong", DEVICE="cuda", PROFILE="smoke",
                FOREGROUND="0", RST_INTERNAL_RUN="1", RST_PID_FILE="wrong", DPI="72")
            env.update({name: "17" for name in THREAD_VARIABLES})
            result = self.invoke(root, env)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            rows = self.rows(root)
            self.assertEqual([row["stage"] for row in rows], ["measurement", "analysis"])
            for row in rows:
                self.assertEqual(row["cwd"], str(root.resolve()))
                self.assertEqual(row["arguments"], ["navigation", "full"])
                self.assertEqual(row["environment"]["PYTHON"], sys.executable)
                self.assertEqual(row["environment"]["DPI"], "600")
                self.assertTrue(all(row["environment"][name] == "4" for name in THREAD_VARIABLES))
                for name in ("RESULTS_DIR", "OUTDIR", "PROFILE", "RST_INTERNAL_RUN", "RST_PID_FILE", "X_RANDOM", "X_DATASET"):
                    self.assertNotIn(name, row["environment"])
            measured, analyzed = [row["environment"] for row in rows]
            self.assertEqual(measured["X_NAV_EXECUTE"], "1")
            self.assertEqual(measured["X_NAV_RESUME"], "0")
            self.assertEqual(measured["DEVICE"], "cpu")
            self.assertEqual(measured["X_NAV_SOURCE"], "results/exp3_navigation_development_full/rnn")
            self.assertEqual(measured["X_NAV_PROTOCOL"], "protocols/exp3/lyapunov_calibration.json")
            self.assertEqual(measured["X_NAV_OUTPUT"], "results/exp3_navigation_lyapunov_calibration_full/rnn")
            self.assertEqual(analyzed["X_NAV_SOURCE"], measured["X_NAV_OUTPUT"])
            for name in ("X_NAV_OUTPUT", "X_NAV_RESUME", "X_NAV_EXECUTE", "X_NAV_PROTOCOL", "X_NAV_CPU_THREADS", "DEVICE", "FOREGROUND"):
                self.assertNotIn(name, analyzed)

    def test_measurement_failure_stops_before_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            env["WORKFLOW_MEASUREMENT_EXIT"] = "7"
            result = self.invoke(root, env)
            self.assertEqual(result.returncode, 7, result.stdout+result.stderr)
            self.assertEqual([row["stage"] for row in self.rows(root)], ["measurement"])

    def test_resume_is_explicit_and_does_not_leak_into_plotting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            result = self.invoke(root, env, "--resume")
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            rows = self.rows(root)
            self.assertEqual(rows[0]["environment"]["X_NAV_RESUME"], "1")
            self.assertNotIn("X_NAV_RESUME", rows[1]["environment"])

    def test_plan_only_never_requests_execution_plotting_or_caffeine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            result = self.invoke(root, env, "--plan-only")
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            rows = self.rows(root)
            self.assertEqual([row["stage"] for row in rows], ["measurement"])
            self.assertEqual(rows[0]["environment"]["X_NAV_PLAN_ONLY"], "1")
            self.assertNotIn("X_NAV_EXECUTE", rows[0]["environment"])
            self.assertFalse((root/"uname-called").exists())

    def test_invalid_arguments_fail_without_launching(self):
        for args in (("--resume", "--plan-only"), ("--unknown",)):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                root, env = self.fixture(tmp)
                result = self.invoke(root, env, *args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(self.rows(root), [])

    def test_help_does_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            result = self.invoke(root, env, "--help")
            self.assertEqual(result.returncode, 0)
            self.assertIn("four CPU threads", result.stdout)
            self.assertEqual(self.rows(root), [])

    def test_term_stops_the_stage_process_group_and_prevents_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env = self.fixture(tmp)
            env["WORKFLOW_SIGNAL_TEST"] = "1"
            process = subprocess.Popen(["bash", str(root/"scripts"/WORKFLOW.name)],
                cwd=root.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True)
            try:
                deadline = time.monotonic()+5
                while not (root/"child-ready").exists() and time.monotonic() < deadline:
                    if process.poll() is not None:
                        self.fail("workflow exited before its test child started")
                    time.sleep(.02)
                self.assertTrue((root/"child-ready").exists())
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 143, stdout+stderr)
                self.assertTrue((root/"child-stopped").exists())
                self.assertEqual([row["stage"] for row in self.rows(root)], ["measurement"])
            finally:
                if process.poll() is None:
                    process.kill()
                for row in self.rows(root):
                    try:
                        os.killpg(row["pid"], signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
