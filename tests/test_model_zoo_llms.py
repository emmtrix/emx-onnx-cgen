from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "model-zoo" / "llms" / "llms.py"
# llms.py imports its neighbour chatgen.py
sys.path.insert(0, str(SCRIPT.parent))

import chatgen  # noqa: E402


def _load_script():
    spec = importlib.util.spec_from_file_location("model_zoo_llms", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


llms = _load_script()


def _model(name: str):
    return next(model for model in llms.load_models() if model.name == name)


def test_readme_is_up_to_date() -> None:
    text = llms.render_markdown(llms.load_models())
    if os.getenv("UPDATE_REFS"):
        llms.README_PATH.write_text(text, encoding="utf-8")
    assert llms.README_PATH.read_text(encoding="utf-8") == text, (
        "Run `python model-zoo/llms/llms.py markdown` after changing "
        "models.json or README.md.in"
    )


def test_table_lists_the_arguments_at_full_context() -> None:
    cell = llms._arguments_cell(_model("qwen3-0.6b"))
    assert cell.split("<br>")[:3] == [
        "`--input-dim batch_size=1`",
        '`--input-dim "sequence_length<=64"`',
        '`--input-dim "past_sequence_length<=40896"`',
    ]


def test_template_dollar_signs(tmp_path: Path) -> None:
    template = tmp_path / "README.md.in"
    template.write_text("cost $$5, context ${default_context}\n", encoding="utf-8")
    text = llms.render_markdown(llms.load_models(), template)
    assert text.endswith(f"cost $5, context {llms.DEFAULT_CONTEXT}\n")
    template.write_text("export PATH=$HOME/bin\n", encoding="utf-8")
    with pytest.raises(llms.ModelZooError, match=r"README.md.in: .*\$\$"):
        llms.render_markdown(llms.load_models(), template)


def test_models_are_consistent() -> None:
    models = llms.load_models()
    assert len({model.name for model in models}) == len(models)
    for model in models:
        assert model.onnx_file in {file.path for file in model.files}
        assert all(len(file.sha256) == 64 for file in model.files)
        assert len(model.revision) == 40
        assert model.checked
        args = model.compile_arguments(llms.DEFAULT_CONTEXT)
        assert not any("{" in arg for arg in args)
        assert "--state-pair" in args


def test_decode_model_bounds_the_past_by_context_minus_one() -> None:
    args = _model("smollm2-360m").compile_arguments(4096)
    assert "past_sequence_length<=4095" in args
    assert "sequence_length=1" in args


def test_prefill_model_leaves_room_for_a_full_chunk() -> None:
    args = _model("qwen3-0.6b").compile_arguments(2048)
    assert "past_sequence_length<=1984" in args
    assert "sequence_length<=64" in args


def test_context_above_the_model_maximum_is_rejected() -> None:
    with pytest.raises(llms.ModelZooError, match="context 4096"):
        _model("tinyllama-1.1b").compile_arguments(4096)


def test_max_context_is_the_model_context() -> None:
    args = _model("smollm2-360m").compile_arguments("max")
    assert "past_sequence_length<=8191" in args


def test_state_storage_is_left_to_the_compiler() -> None:
    # --state-storage auto (the default) moves large KV caches to the heap
    for model in llms.load_models():
        args = model.compile_arguments("max")
        assert not any(arg.startswith("--state-storage") for arg in args)


def test_kv_cache_size_matches_the_layer_shapes() -> None:
    # 28 layers x (K, V) x 8 KV heads x head_dim 128 x 4 bytes
    assert _model("qwen3-0.6b").kv_cache_bytes(2048) == 448 * 2**20


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(llms.ModelZooError, match="Unknown model"):
        llms.select_models(llms.load_models(), ["gpt-5"])


def test_all_cannot_be_combined_with_names() -> None:
    with pytest.raises(llms.ModelZooError, match="'all' cannot be combined"):
        llms.select_models(llms.load_models(), ["all", "smollm2-360m"])


def test_compile_command_passes_extra_arguments(tmp_path: Path) -> None:
    command = llms.compile_command(
        _model("smollm2-360m"),
        tmp_path / "model.onnx",
        tmp_path / "out",
        2048,
        ["--state-storage", "malloc"],
    )
    assert command[1:4] == ["-m", "emx_onnx_cgen", "compile"]
    expected = tmp_path / "out" / "smollm2-360m" / "model.c"
    assert command[5] == str(expected.resolve())
    assert command[-2:] == ["--state-storage", "malloc"]


def _fake_model(source: Path, content: bytes):
    file = llms.ModelFile(
        path="onnx/model.onnx",
        size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )
    source.joinpath("onnx").mkdir(parents=True)
    source.joinpath(file.path).write_bytes(content)
    model = dataclasses.replace(
        _model("smollm2-360m"), name="fake", files=(file,), onnx_file=file.path
    )
    return model, source.as_uri() + "/{path}"


def test_missing_files_are_downloaded_and_present_ones_reused(tmp_path: Path) -> None:
    model, url = _fake_model(tmp_path / "hub", b"onnx bytes")
    downloads = tmp_path / "downloads"
    logged: list[str] = []
    path = llms.ensure_files(model, downloads, url_template=url, log=logged.append)
    assert path == downloads / "fake" / "onnx" / "model.onnx"
    assert path.read_bytes() == b"onnx bytes"
    assert len(logged) == 1
    llms.ensure_files(model, downloads, url_template=url, log=logged.append)
    assert len(logged) == 1


def test_verify_downloads_a_present_file_with_another_hash(tmp_path: Path) -> None:
    model, url = _fake_model(tmp_path / "hub", b"onnx bytes")
    downloads = tmp_path / "downloads"
    present = downloads / "fake" / "onnx" / "model.onnx"
    present.parent.mkdir(parents=True)
    present.write_bytes(b"ONNX BYTES")
    llms.ensure_files(model, downloads, url_template=url, log=print)
    assert present.read_bytes() == b"ONNX BYTES"
    llms.ensure_files(model, downloads, url_template=url, log=print, verify=True)
    assert present.read_bytes() == b"onnx bytes"


def test_failed_connection_is_reported_as_error(tmp_path: Path) -> None:
    model, _ = _fake_model(tmp_path / "hub", b"onnx bytes")
    missing = (tmp_path / "nowhere").as_uri() + "/{path}"
    with pytest.raises(llms.ModelZooError, match="download failed"):
        llms.ensure_files(
            model, tmp_path / "downloads", url_template=missing, log=print
        )


def test_download_with_a_wrong_hash_leaves_no_file(tmp_path: Path) -> None:
    model, url = _fake_model(tmp_path / "hub", b"onnx bytes")
    file = dataclasses.replace(model.files[0], sha256="0" * 64)
    model = dataclasses.replace(model, files=(file,))
    downloads = tmp_path / "downloads"
    with pytest.raises(llms.ModelZooError, match="SHA-256"):
        llms.ensure_files(model, downloads, url_template=url, log=lambda _: None)
    assert not any(path.is_file() for path in downloads.rglob("*"))


def test_every_model_pins_its_chat_files() -> None:
    for model in llms.load_models():
        paths = {file.path for file in model.chat_files}
        assert paths == {
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        }
        assert all(len(file.sha256) == 64 for file in model.chat_files)


def test_chat_downloads_the_tokenizer_files(tmp_path: Path) -> None:
    model, url = _fake_model(tmp_path / "hub", b"onnx bytes")
    config = b'{"eos_token_id": 2}'
    (tmp_path / "hub" / "generation_config.json").write_bytes(config)
    chat_file = llms.ModelFile(
        "generation_config.json", len(config), hashlib.sha256(config).hexdigest()
    )
    model = dataclasses.replace(model, chat_files=(chat_file,))
    downloads = tmp_path / "downloads"
    llms.ensure_files(model, downloads, url_template=url, log=print)
    assert not (downloads / "fake" / "generation_config.json").exists()
    llms.ensure_files(model, downloads, url_template=url, log=print, chat=True)
    assert (downloads / "fake" / "generation_config.json").read_bytes() == config


def test_only_kv_cache_states_can_be_truncated() -> None:
    assert _model("qwen2.5-0.5b").state_truncates
    assert not _model("lfm2-350m").state_truncates
    assert not _model("granite4-h-350m").state_truncates


DECODE_STEP = (
    "void model(int past_sequence_length, const int64_t input_ids[restrict 1][1], "
    "const int64_t attention_mask[restrict 1][(past_sequence_length + 1)], "
    "const int64_t position_ids[restrict 1][1], "
    "float logits[restrict 1][1][32000]) {\n"
    "_Bool model_load(const char *path) {\n"
    "void model_unload(void) {\n"
    "void model_state_reset(void) {\n"
)


def _model_api(source: str = DECODE_STEP) -> str:
    return chatgen.render_model_api(
        title="Tiny",
        source=source,
        context=256,
        state_truncates=True,
        sampling=chatgen.Sampling(0.7, 20, 0.8, 1.1),
        stop_ids=[2, 7],
        system='Say "hi".',
    )


def test_prototype_parameters_are_read() -> None:
    parameters = chatgen.parse_prototype(DECODE_STEP)
    assert [p.name for p in parameters] == [
        "past_sequence_length",
        "input_ids",
        "attention_mask",
        "position_ids",
        "logits",
    ]
    assert parameters[0].element_type is None
    assert parameters[1].element_type == "int64_t"
    assert [p.is_output for p in parameters] == [False] * 4 + [True]


def test_model_api_calls_the_decode_step() -> None:
    header = _model_api()
    assert "#define MODEL_VOCAB 32000" in header
    assert "#define MODEL_CONTEXT 256" in header
    assert "static const uint32_t model_stop_ids[] = {2u, 7u};" in header
    assert '#define MODEL_SYSTEM_PROMPT "Say \\"hi\\"."' in header
    assert "static int64_t model_attention_mask[MODEL_CONTEXT];" in header
    assert (
        "    model((int)pos, input_ids, (const void *)model_attention_mask, "
        "position_ids, (void *)out_logits);"
    ) in header


def test_model_api_fills_the_total_sequence_length() -> None:
    source = DECODE_STEP.replace(
        "int past_sequence_length,",
        "int past_sequence_length, int total_sequence_length,",
    )
    assert "model((int)pos, (int)pos + 1, input_ids" in _model_api(source)


def test_unknown_input_of_the_decode_step_is_rejected() -> None:
    source = DECODE_STEP.replace(
        "float logits", "const float pixel_values[restrict 1][3], float logits"
    )
    with pytest.raises(chatgen.ChatGenError, match="pixel_values"):
        _model_api(source)


def test_kv_cache_outputs_need_state_pairs() -> None:
    source = DECODE_STEP.replace(
        "float logits[restrict 1][1][32000])",
        "float logits[restrict 1][1][32000], float present_0_key[restrict 1][2])",
    )
    with pytest.raises(chatgen.ChatGenError, match="--state-pair"):
        _model_api(source)


def test_sampling_follows_hugging_face_defaults() -> None:
    sampling = chatgen.Sampling.from_generation_config
    assert sampling({"eos_token_id": 2}).temperature == 0.0
    assert sampling({"do_sample": True, "top_p": 0.9}) == chatgen.Sampling(
        1.0, 50, 0.9, 1.0
    )
    assert chatgen.stop_token_ids({"eos_token_id": [1, 106]}) == [1, 106]
    assert chatgen.stop_token_ids({"eos_token_id": 2}) == [2]


def test_system_prompt_describes_the_model() -> None:
    prompt = chatgen.system_prompt(
        title="Qwen3-0.6B",
        architecture="Qwen3 (QK norm, GroupQueryAttention)",
        params="0.6B",
        onnx_file="onnx/model_int8.onnx",
        context=2048,
    )
    assert prompt.startswith(
        "You are Qwen3-0.6B (Qwen3, 0.6B parameters, 8-bit weights), running"
    )
    assert "emx-onnx-cgen" in prompt and "emx-tokenizer-cgen" in prompt
    assert "Context: 2048 tokens." in prompt
    unknown = chatgen.system_prompt(
        title="X", architecture="Llama", params="1B", onnx_file="x.onnx", context=8
    )
    assert unknown.startswith("You are X (Llama, 1B parameters), running")


def test_chat_build_command_compiles_the_chat_sources(tmp_path: Path) -> None:
    command = llms.chat_build_command("gcc", tmp_path)
    assert command[0] == "gcc"
    assert f"-I{tmp_path.resolve().as_posix()}" in command
    assert (chatgen.CHAT_DIR / "chat.c").as_posix() in command
    assert command[-4:] == ["model.c", "-o", "chat", "-lm"]


def test_requested_compiler_that_is_missing_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CC", raising=False)
    with pytest.raises(llms.ModelZooError, match="no-such-cc not found"):
        llms.find_c_compiler("no-such-cc")
    monkeypatch.setenv("CC", "no-such-cc")
    with pytest.raises(llms.ModelZooError, match="no-such-cc not found"):
        llms.find_c_compiler(None)


def test_gcc_builds_without_ipa_modref() -> None:
    gcc = "gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\nCopyright (C) 2023 Free Software Foundation"
    assert llms.compiler_workaround_flags(gcc, "13.3.0\n") == ["-fno-ipa-modref"]
    assert llms.compiler_workaround_flags(gcc, "9.4.0\n") == []
    clang = "Ubuntu clang version 18.1.3 (1ubuntu1)"
    assert llms.compiler_workaround_flags(clang, "18.1.3\n") == []
    assert llms.chat_build_command("gcc", Path("out"), ["-fno-ipa-modref"])[4] == (
        "-fno-ipa-modref"
    )
