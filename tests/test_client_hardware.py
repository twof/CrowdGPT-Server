"""What the server reads from the headers a client sends with /fl/task."""
import pytest

from crowdgpt_server.tasks.hardware import describe_client, parse_batch_sizes, parse_flag, parse_rate


def client(**headers):
    return describe_client({f"X-Client-{k.replace('_', '-')}": v for k, v in headers.items()}, client_ip="1.1.1.1", client_key="a", model_version="v1.6", max_rate=1e6)


def test_a_full_set_of_headers():
    hw = client(Backend="cuda", Batch_Size="2", Batch_Size_Declared="4", Oom_Downscales="1", Vram_Gb="23.9", Tokens_Per_Sec="5000", Tokens_Per_Sec_Bf16="6000",
                Tokens_Per_Sec_Fp32="3000", Gpu_Name="RTX 4090", Autocast="BF16", Optim="AdamW8bit", Optim_Can_Fp32="1", Optim_Can_8bit="no", Compute_Cap=" SM_89 ",
                Engram="0", Engram_Codec="Q4", Compiled="true", Target_Lr="1", Target_Warmup="yes", Model_Versions="1.7,v1.6", DeltaNet_Kernel="FLA")
    last_seen = hw.pop("last_seen")
    assert last_seen > 0 and hw == {
        "backend": "CUDA", "bs": 2, "bs_declared": 4, "oom_downscales": 1, "vram_gb": 23.9, "tok_s": 5000.0, "tok_s_bf16": 6000.0, "tok_s_fp32": 3000.0,
        "gpu": "RTX 4090", "autocast": "bf16", "optim": "adamw8bit", "optim_can_fp32": True, "optim_can_8bit": False, "compute_cap": "sm_89",
        "client_ip": "1.1.1.1", "engram": False, "engram_codec": "q4", "compiled": True, "supports_target_lr": True, "supports_target_warmup": True,
        "model_versions": ["v1.6", "v1.7"], "deltanet_kernel": "fla"}


def test_an_old_client_that_sends_nothing():
    hw = client()
    assert (hw["backend"], hw["bs"], hw["tok_s"], hw["autocast"], hw["optim"], hw["optim_can_fp32"]) == ("", 0, None, "fp32", "any", None)      # an unknown card trains in fp32
    assert (hw["engram"], hw["engram_codec"], hw["supports_target_lr"], hw["model_versions"], hw["deltanet_kernel"]) == (True, "bf16", False, [], "")


def test_the_compute_capability_is_guessed_from_the_card_name_when_absent():
    assert client(Backend="CUDA", Gpu_Name="NVIDIA GeForce RTX 4090")["compute_cap"] == "sm_89"


def test_webgpu_and_directml_always_train_in_fp32():
    web = client(Backend="WEBGPU", Autocast="bf16", Optim="adamw8bit", Optim_Can_8bit="1")
    assert (web["autocast"], web["optim"], web["optim_can_fp32"], web["optim_can_8bit"]) == ("fp32", "adamw_fp32", True, False)
    assert client(Backend="DIRECTML", Autocast="bf16", Optim="adamw8bit")["autocast"] == "fp32"


def test_forcing_fp32_is_logged_only_when_it_changes_something(caplog):
    caplog.set_level("INFO")
    client(Backend="DIRECTML", Autocast="fp32"); assert caplog.text == ""
    client(Backend="DIRECTML", Autocast="bf16"); assert "forcing fp32" in caplog.text


@pytest.mark.parametrize("raw,flag", [(None, None), (" Yes ", True), ("1", True), ("false", False), ("0", False), ("maybe", None)])
def test_flags(raw, flag): assert parse_flag(raw) is flag


@pytest.mark.parametrize("raw", [None, "", "   ", "nan", "NaN", "inf", "-inf", "Infinity", "-5", "0", "-0", "1e400", "garbage", "450 tok/s", "0x1c2", "[450]", "\x00"])
def test_a_junk_rate_is_dropped(raw): assert parse_rate(raw, 1e6) is None


def test_a_rate_is_clamped():
    assert parse_rate("1e12", 1e6) == 1e6
    assert (parse_rate(" 450.5 ", 1e6), parse_rate("4267", 1e6)) == (450.5, 4267.0)


def test_the_v17_batch_size_headers_count_only_on_v17():
    both = {"X-Client-Batch-Size": "4", "X-Client-Batch-Size-Declared": "4", "X-Client-Batch-Size-V17": "2", "X-Client-Batch-Size-Declared-V17": "2"}
    assert (parse_batch_sizes(both, "v1.6"), parse_batch_sizes(both, "v1.7")) == ((4, 4), (2, 2))
    assert parse_batch_sizes({"X-Client-Batch-Size": "2", "X-Client-Batch-Size-Declared": "2"}, "v1.7") == (2, 2)
    assert parse_batch_sizes({"X-Client-Batch-Size": "x", "X-Client-Batch-Size-Declared": "-3"}, "v1.6") == (0, 0)
