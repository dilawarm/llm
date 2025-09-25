from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest


def _import_cli_with_fake_vllm(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module_name = "llm.cli.infer"
    sys.modules.pop(module_name, None)

    class FakeSamplingParams:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class FakeResponse:
        def __init__(self, prompt: str, text: str) -> None:
            self.prompt = prompt
            self.outputs = [types.SimpleNamespace(text=text)]

    class FakeLLM:
        last_model: str | None = None
        last_generation_args: tuple[list[str], FakeSamplingParams] | None = None

        def __init__(self, model: str) -> None:
            FakeLLM.last_model = model

        def generate(self, prompts: list[str], sampling_params: FakeSamplingParams) -> list[FakeResponse]:
            FakeLLM.last_generation_args = (prompts, sampling_params)
            generated = f"LLM reply to: {prompts[0]}"
            return [FakeResponse(prompts[0], generated)]

    fake_module = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams)
    monkeypatch.setitem(sys.modules, "vllm", fake_module)

    return importlib.import_module(module_name)


def test_infer_cli_generates_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"")

    infer = _import_cli_with_fake_vllm(monkeypatch)

    exit_code = infer.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "Hello there",
            "--max-tokens",
            "32",
            "--temperature",
            "0.2",
        ]
    )

    assert exit_code == 0

    out = capsys.readouterr().out
    assert "Prompt: Hello there" in out
    assert "Generated text:" in out

    fake_llm = infer.LLM  # type: ignore[attr-defined]
    assert fake_llm.last_model == str(checkpoint)
    prompts, sampling_params = fake_llm.last_generation_args
    assert prompts == ["Hello there"]
    assert sampling_params.kwargs["max_tokens"] == 32
    assert sampling_params.kwargs["temperature"] == 0.2


def test_infer_cli_rejects_missing_checkpoint(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    infer = _import_cli_with_fake_vllm(monkeypatch)

    exit_code = infer.main(
        [
            "--checkpoint",
            "/path/that/does/not/exist",
            "--prompt",
            "Test",
        ]
    )

    assert exit_code == 2
    err = capsys.readouterr().err
    assert "does not exist" in err


def test_infer_cli_subprocess(tmp_path: Path) -> None:
    checkpoint = tmp_path / "ckpt.bin"
    checkpoint.write_bytes(b"")

    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()

    stub_code = """
class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _Candidate:
    def __init__(self, text):
        self.text = text


class _Response:
    def __init__(self, prompt, text):
        self.prompt = prompt
        self.outputs = [_Candidate(text)]


class LLM:
    def __init__(self, model):
        self.model = model

    def generate(self, prompts, sampling_params):
        return [_Response(prompts[0], f"response({self.model}) -> {prompts[0]}")]
"""

    (stub_dir / "vllm.py").write_text(stub_code, encoding="utf-8")

    env = os.environ.copy()
    pythonpath = str(stub_dir)
    existing = env.get("PYTHONPATH")
    if existing:
        pythonpath = pythonpath + os.pathsep + existing
    env["PYTHONPATH"] = pythonpath

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm.cli.infer",
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "Hello subprocess",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == 0
    assert "Generated text:" in result.stdout
    assert "response(" in result.stdout
