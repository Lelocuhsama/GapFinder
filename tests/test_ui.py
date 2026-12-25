"""Task 07 tests: UI validation helpers and demo-mode loader.

The Streamlit rendering is not unit-tested (needs a browser); these tests cover
the pure logic the UI delegates to: upload validation, config building, demo
result loading, and the zip packager.
"""

from __future__ import annotations

import json
import asyncio
import io
import shutil
import subprocess
import threading
from pathlib import Path
import zipfile

import pytest

from ui import app


class TestValidateUpload:
    def test_accepts_csv(self):
        assert app.validate_upload("data.csv", 1000) is None

    def test_rejects_non_csv(self):
        assert "CSV" in app.validate_upload("data.xlsx", 1000)

    def test_rejects_missing_filename(self):
        assert app.validate_upload(None, 1000) is not None

    def test_rejects_oversized(self):
        assert "too large" in app.validate_upload("data.csv", 51 * 1024 * 1024)


class TestCollectConfig:
    COLS = ["income", "sex", "age", "hours", "score"]

    def test_train_mode(self):
        cfg, err = app.collect_config("train", self.COLS, target_col="income",
                                      sensitive_col="sex", exclude_columns=["hours"])
        assert err is None
        assert cfg == {"mode": "train", "target_col": "income", "sensitive_col": "sex",
                       "exclude_columns": ["hours"]}

    def test_predictions_mode(self):
        cfg, err = app.collect_config("predictions", self.COLS, target_col="income",
                                      sensitive_col="sex", pred_col="score",
                                      held_out_confirmed=True)
        assert err is None
        assert cfg["mode"] == "predictions"
        assert cfg["pred_col"] == "score"

    def test_predictions_requires_held_out_checkbox(self):
        _, err = app.collect_config("predictions", self.COLS, target_col="income",
                                    sensitive_col="sex", pred_col="score",
                                    held_out_confirmed=False)
        assert err is not None
        assert "not trained on" in err

    def test_missing_target(self):
        _, err = app.collect_config("train", self.COLS, target_col=None,
                                    sensitive_col="sex")
        assert err is not None

    def test_unknown_column(self):
        _, err = app.collect_config("train", self.COLS, target_col="income",
                                    sensitive_col="nope")
        assert "not found" in err

    def test_empty_columns(self):
        _, err = app.collect_config("train", [], target_col="x", sensitive_col="y")
        assert err is not None


class TestDemoLoader:
    def test_load_demo_results(self, tmp_path):
        (tmp_path / "report.md").write_text("# Fairness Audit Report", encoding="utf-8")
        (tmp_path / "group_metrics.json").write_text("{}", encoding="utf-8")
        res = app.load_demo_results(tmp_path)
        assert "report.md" in res
        assert "group_metrics.json" in res
        assert "missing.json" not in res

    def test_package_downloads(self, tmp_path):
        (tmp_path / "report.md").write_text("# r", encoding="utf-8")
        (tmp_path / "flags.json").write_text('{"flags": []}', encoding="utf-8")
        data = app.package_downloads(tmp_path)
        with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
            names = zf.namelist()
        assert "report.md" in names
        assert "flags.json" in names
        assert "report.html" in names


class TestReportExports:
    def _write_run(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.md").write_text(
            "# Fairness Audit Report\n\n"
            "## 1. Summary\n\n"
            "Overall **accuracy** is `86.7%` <script>alert(1)</script>.\n\n"
            "| Group | n |\n| --- | --- |\n| Female | 10 |\n\n"
            "- Item one\n- Item two\n",
            encoding="utf-8",
        )
        tiny_png = b"\x89PNG\r\n\x1a\nfake-png-bytes"
        for name in ("group_metrics.png", "mitigation.png", "shap_bar.png"):
            (run_dir / name).write_bytes(tiny_png)

    def test_export_html_inlines_charts_and_escapes_html(self, tmp_path):
        from reporting import report as report_mod

        self._write_run(tmp_path)
        out_path = tmp_path / "standalone.html"
        doc = report_mod.export_html(tmp_path, output_path=out_path)
        assert out_path.read_text(encoding="utf-8") == doc
        assert "<h1>Fairness Audit Report</h1>" in doc
        assert "<table>" in doc and "<th>Group</th>" in doc
        assert "<ul>" in doc and "<li>Item one</li>" in doc
        assert "<strong>accuracy</strong>" in doc
        assert "<code>86.7%</code>" in doc
        assert "<script>alert(1)</script>" not in doc
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
        assert doc.count("data:image/png;base64,") == 3

    def test_export_html_omits_missing_charts(self, tmp_path):
        from reporting import report as report_mod

        (tmp_path / "report.md").write_text("# Report\n\nNo charts.", encoding="utf-8")
        doc = report_mod.export_html(tmp_path)
        assert "data:image/png;base64," not in doc
        assert "<p>No charts.</p>" in doc

    def test_export_pdf_requires_optional_weasyprint(self, tmp_path, monkeypatch):
        import builtins

        from reporting import report as report_mod

        self._write_run(tmp_path)
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "weasyprint":
                raise ImportError("no weasyprint")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(RuntimeError, match="weasyprint"):
            report_mod.export_pdf(tmp_path)

    def test_export_pdf_uses_weasyprint_when_available(self, tmp_path, monkeypatch):
        import sys
        import types

        from reporting import report as report_mod

        self._write_run(tmp_path)
        captured: dict = {}

        class FakeHTML:
            def __init__(self, *, string):
                captured["html"] = string

            def write_pdf(self, target):
                Path(target).write_bytes(b"%PDF-1.4\nfake")

        fake_mod = types.ModuleType("weasyprint")
        fake_mod.HTML = FakeHTML
        monkeypatch.setitem(sys.modules, "weasyprint", fake_mod)
        pdf_path = report_mod.export_pdf(tmp_path)
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert "data:image/png;base64," in captured["html"]

    def test_package_downloads_embeds_standalone_html(self, tmp_path):
        self._write_run(tmp_path)
        data = app.package_downloads(tmp_path)
        with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
            names = zf.namelist()
            assert names.count("report.html") == 1
            html_doc = zf.read("report.html").decode("utf-8")
        assert html_doc.count("data:image/png;base64,") == 3

    def test_server_export_endpoints(self, tmp_path, monkeypatch):
        import sys
        import types

        from fastapi.testclient import TestClient

        from agent import config
        from ui_server import server

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        client = TestClient(server.app)

        # Missing report.md -> 404
        assert client.get("/api/audit/missing_run/export/html").status_code == 404
        assert client.get("/api/audit/missing_run/export/pdf").status_code == 404

        run_dir = config.ensure_output_dir("export_run")
        self._write_run(run_dir)

        html_resp = client.get("/api/audit/export_run/export/html")
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert html_resp.text.count("data:image/png;base64,") == 3

        class FakeHTML:
            def __init__(self, *, string):
                self.string = string

            def write_pdf(self, target):
                Path(target).write_bytes(b"%PDF-1.4\nserver")

        fake_mod = types.ModuleType("weasyprint")
        fake_mod.HTML = FakeHTML
        monkeypatch.setitem(sys.modules, "weasyprint", fake_mod)
        pdf_resp = client.get("/api/audit/export_run/export/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF-")


class TestWebUICharts:
    def test_static_html_contains_interactive_plotly_charts(self):
        html_path = Path(__file__).resolve().parent.parent / "ui_server" / "static" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        assert "plotly-" in html
        assert 'id="chart-subgroups"' in html
        assert 'id="chart-mitigation"' in html
        assert "function renderCharts(" in html


class TestNonDisruptiveDownloads:
    def test_packaging_preserves_artifacts_and_run_log(self, tmp_path):
        (tmp_path / "report.md").write_text("# Partial audit report", encoding="utf-8")
        (tmp_path / "run_log.json").write_text('[{"step":"profile","ok":true}]', encoding="utf-8")
        (tmp_path / "profile.json").write_text('{"n_rows":123}', encoding="utf-8")
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
        for _ in range(2):
            with zipfile.ZipFile(io.BytesIO(app.package_downloads(tmp_path))) as archive:
                assert archive.testzip() is None
                assert archive.read("run_log.json") == before["run_log.json"][0]
                assert "report.html" in archive.namelist()
        after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
        assert after == before

    def test_zip_endpoint_returns_valid_attachment_without_changing_state(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient
        from agent import config
        from ui_server import server

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        run_id = "download_results"
        run_dir = config.ensure_output_dir(run_id)
        (run_dir / "report.md").write_text("# Audit report", encoding="utf-8")
        state = {"status": "done", "duration_s": 12.3}
        monkeypatch.setitem(server.RUN_STATE, run_id, dict(state))
        response = TestClient(server.app).get(f"/api/audit/{run_id}/download")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        assert response.headers["content-disposition"] == f'attachment; filename="{run_id}.zip"'
        assert response.headers["cache-control"] == "no-store"
        assert int(response.headers["content-length"]) == len(response.content)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert archive.testzip() is None
            assert archive.read("report.md") == b"# Audit report"
        assert server._state(run_id) == state

    def test_sse_continues_while_zip_is_packaged(self, tmp_path, monkeypatch):
        from agent import config
        from ui_server import server

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        run_id = "download_concurrency"
        run_dir = config.ensure_output_dir(run_id)
        (run_dir / "run_log.json").write_text("[]", encoding="utf-8")
        state = {"status": "running", "started": 123, "template_mode": False}
        monkeypatch.setitem(server.RUN_STATE, run_id, dict(state))
        started, release = threading.Event(), threading.Event()
        original_packager = server.ui_runs.package_downloads

        def slow_packager(path):
            started.set()
            release.wait(timeout=5)
            return original_packager(path)

        monkeypatch.setattr(server.ui_runs, "package_downloads", slow_packager)

        async def exercise():
            events = await server.events(run_id)
            snapshot = await anext(events.body_iterator)
            assert '"type": "snapshot"' in snapshot
            task = asyncio.create_task(server.download(run_id))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert not task.done(), "ZIP packaging blocked the event loop"
                event = {"type": "step_start", "step": "baseline", "run_id": run_id}
                server.bus.publish(run_id, event)
                pushed = await asyncio.wait_for(anext(events.body_iterator), timeout=2)
                assert json.loads(pushed.removeprefix("data: ")) == event
                assert server._state(run_id) == state
                assert run_id in server.bus._subs
            finally:
                release.set()
                response = await task
                await events.body_iterator.aclose()
            chunks = [chunk async for chunk in response.body_iterator]
            assert all(len(chunk) <= 64 * 1024 for chunk in chunks)
            with zipfile.ZipFile(io.BytesIO(b"".join(chunks))) as archive:
                assert archive.read("run_log.json") == b"[]"
            assert run_id not in server.bus._subs

        asyncio.run(exercise())

    def test_frontend_download_does_not_reset_state(self):
        node = shutil.which("node")
        if not node:
            pytest.skip("Node.js is needed to execute the browser download regression test")
        script = Path(__file__).with_name("check_download_state.cjs")
        result = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stdout + result.stderr


class TestSuggestSchema:
    def test_empty_and_single_row_dataframes(self):
        import pandas as pd

        empty = app.suggest_schema(pd.DataFrame())
        assert empty == {
            "target": None,
            "sensitive": None,
            "target_candidates": [],
            "sensitive_candidates": [],
            "exclude_columns": [],
            "reasons": {},
        }

        one_row = pd.DataFrame({"target": [1], "sex": ["F"], "user_id": [1]})
        res = app.suggest_schema(one_row)
        assert res["target"] is None
        assert res["sensitive"] is None
        assert res["exclude_columns"] == []

    def test_detects_target_sensitive_and_excludes_ids(self):
        import pandas as pd

        n = 12
        df = pd.DataFrame(
            {
                "user_id": list(range(1, n + 1)),
                "email": [f"SYNTHETIC_CELL_{i}@example.invalid" for i in range(n)],
                "amount": [100.5 + i * 12.25 for i in range(n)],
                "race": ["A", "B", "C"] * 4,
                "sex": ["F", "M"] * 6,
                "age_group": ["18-30", "31-50", "51+"] * 4,
                "target_id": [f"t-{i}" for i in range(n)],
                "loan_default": [0, 1] * 6,
                "default": [1, 0] * 6,
                "constant_col": ["same"] * n,
                "all_null": [None] * n,
            }
        )
        res = app.suggest_schema(df)
        assert res["target"] == "default"
        assert res["target_candidates"] == ["default", "loan_default"]
        assert res["sensitive"] == "race"
        assert res["sensitive_candidates"] == ["race", "sex", "age_group"]
        assert set(res["exclude_columns"]) == {"user_id", "email", "target_id"}
        assert "amount" not in res["exclude_columns"]
        assert "constant_col" not in res["exclude_columns"]
        assert "all_null" not in res["exclude_columns"]
        assert "SYNTHETIC_CELL_" not in json.dumps(res)

    def test_high_cardinality_demographic_and_continuous_income_not_misclassified(self):
        import pandas as pd

        n = 12
        df = pd.DataFrame(
            {
                "income": [40000.5 + i * 100.25 for i in range(n)],
                "race_description": [f"desc_{i}" for i in range(n)],
                "ethnicity": ["G1", "G2", "G3"] * 4,
                "outcome": ["yes", "no"] * 6,
            }
        )
        res = app.suggest_schema(df)
        assert res["target"] == "outcome"
        assert "income" not in res["target_candidates"]
        assert "income" not in res["exclude_columns"]
        assert res["sensitive"] == "ethnicity"
        assert "race_description" in res["exclude_columns"]
        assert "race_description" not in res["sensitive_candidates"]

    def test_high_cardinality_sensitive_respects_max_limit(self):
        import pandas as pd

        n = 40
        df = pd.DataFrame(
            {
                "gender": [f"g{i % 12}" for i in range(n)],
                "label": [i % 2 for i in range(n)],
            }
        )
        assert app.suggest_schema(df)["sensitive"] is None
        assert app.suggest_schema(df, max_sensitive_cardinality=12)["sensitive"] == "gender"

    @pytest.mark.parametrize(
        "filename,expected_target,expected_sensitive,expected_exclude",
        [
            ("credit.csv", "default", "sex", ["row_id"]),
            ("toy.csv", "target", "group", ["row_id"]),
            ("mode_b_example.csv", "y_true", "group", []),
        ],
    )
    def test_repo_sample_datasets(
        self, filename, expected_target, expected_sensitive, expected_exclude
    ):
        import pandas as pd

        data_path = Path(__file__).resolve().parent.parent / "data" / filename
        df = pd.read_csv(data_path)
        res = app.suggest_schema(df)
        assert res["target"] == expected_target
        assert res["sensitive"] == expected_sensitive
        assert res["exclude_columns"] == expected_exclude

    def test_web_ui_html_and_js_detector(self):
        html_path = Path(__file__).resolve().parent.parent / "ui_server" / "static" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        for token in (
            'id="schema-hint"',
            'id="target-badge"',
            'id="sensitive-badge"',
            "function parseCsvLine(",
            "function detectSchema(",
            "function readCsvSample(",
            "auto-exclude",
            "(suggested)",
        ):
            assert token in html

        node = shutil.which("node")
        if not node:
            pytest.skip("Node.js is needed to execute the frontend schema detector check")
        check_js = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
const start = html.indexOf('const TARGET_EXACT =');
const end = html.indexOf('function clearSelect(');
const snippet = html.slice(start, end);
const ctx = vm.createContext({});
vm.runInContext(snippet, ctx);

const parsed = Array.from(ctx.parseCsvLine('1,"Doe, Jane",Female,0'));
assert.deepEqual(parsed, ['1', 'Doe, Jane', 'Female', '0']);

const cols = ['row_id', 'name', 'amount', 'age_group', 'sex', 'default'];
const rows = Array.from({ length: 12 }, (_, i) => [
  String(i + 1),
  `Person ${i}`,
  (100.5 + i * 25.75).toFixed(2),
  ['18-30', '31-50', '51+'][i % 3],
  i % 2 === 0 ? 'Female' : 'Male',
  String(i % 2),
]);
const res = ctx.detectSchema(cols, rows);
assert.equal(res.target, 'default');
assert.equal(res.sensitive, 'age_group');
assert.deepEqual(Array.from(res.exclude_columns), ['row_id', 'name']);
assert.equal(res.exclude_columns.includes('amount'), false);
assert.equal(res.reasons.default, 'binary target name match');
assert.equal(res.reasons.row_id, 'identifier column');
"""
        result = subprocess.run(
            [node, "-e", check_js, str(html_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
