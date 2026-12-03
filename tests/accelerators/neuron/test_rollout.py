# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU rollout contract tests using the same scoped server stand-ins as TPU."""

import asyncio
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import pytest
from hydra.utils import get_class

from verl_hardware_plugin.accelerators.neuron.registration import load_rollout
from verl_hardware_plugin.accelerators.neuron.rollout.worker_extension import NeuronWorkerExtension


class _FakeHttpServer:
    def _preprocess_engine_kwargs(self, engine_kwargs):
        pass

    def _init_model_config(self, model_config):
        return model_config


@pytest.fixture
def neuron_vllm(request):
    """Exercise our server hooks without importing or starting a vLLM engine."""
    package = "verl.workers.rollout." + getattr(request, "param", "vllm")
    server_module = f"{package}.vllm_async_server"
    target = "verl_hardware_plugin.accelerators.neuron.rollout.vllm_neuron"
    upstream = ModuleType(server_module)
    upstream.vLLMHttpServer = _FakeHttpServer
    upstream.vLLMReplica = type("_FakeReplica", (), {})
    parent = ModuleType(package)
    parent.vllm_async_server = upstream
    modules = {"verl.workers.rollout.vllm": None, "verl.workers.rollout.vllm_rollout": None}
    modules.update({package: parent, server_module: upstream})
    with mock.patch.dict(sys.modules, modules):
        sys.modules.pop(target, None)
        yield importlib.import_module(target)
        sys.modules.pop(target, None)


@pytest.mark.parametrize("neuron_vllm", ["vllm", "vllm_rollout"], indirect=True)
def test_rollout_entry_points_resolve(neuron_vllm):
    assert issubclass(neuron_vllm.NeuronVLLMHttpServer, _FakeHttpServer)
    assert load_rollout() is neuron_vllm.NeuronVLLMReplica
    extension = neuron_vllm.NeuronVLLMHttpServer._get_worker_extension_cls(None)
    assert get_class(extension) is NeuronWorkerExtension


def test_rollout_preserves_missing_vllm_dependency(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "verl.workers.rollout.vllm":
            raise ModuleNotFoundError("missing vllm dependency", name="vllm")
        assert name != "verl.workers.rollout.vllm_rollout"
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "verl_hardware_plugin.accelerators.neuron.rollout.vllm_neuron", raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ModuleNotFoundError) as error:
        load_rollout()
    assert error.value.name == "vllm"


def server(returns):
    return SimpleNamespace(
        _submission_paused=True,
        _sync_connected=True,
        _sync_spec=SimpleNamespace(timeout_s=10),
        _sync_schedule=[],
        _sync_bucket_bytes=1024,
        _sync_checksums={"model.norm.weight": [2.0, 2.0]},
        config=SimpleNamespace(tensor_model_parallel_size=2),
        collective_rpc=AsyncMock(side_effect=returns),
        engine=SimpleNamespace(reset_prefix_cache=AsyncMock()),
        global_steps=0,
    )


def test_rollout_environment_does_not_autoload_training_backend(neuron_vllm):
    environment = neuron_vllm.serving_environment()
    assert environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    assert environment["VERL_NEURON_PROCESS_ROLE"] == "rollout"
    assert environment["VLLM_NEURON_BACKEND"] == "neuron_native"
    assert environment["VLLM_USE_V2_MODEL_RUNNER"] == "0"


@pytest.mark.parametrize(
    "neuron_config", [{}, {"on_device_sampling_config": None}, {"on_device_sampling_config": {"max_top_k": 256}}]
)
def test_server_translates_ray_core_allocation_for_vllm_children(monkeypatch, neuron_vllm, neuron_config):
    import os

    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "6,7")
    monkeypatch.setenv("NEURON_VISIBLE_DEVICES", "0,1")
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    kwargs = {"additional_config": {"neuron_config": neuron_config}}
    instance._preprocess_engine_kwargs(kwargs)
    assert "NEURON_RT_VISIBLE_CORES" not in os.environ
    assert os.environ["NEURON_VISIBLE_DEVICES"] == "6,7"
    assert kwargs["distributed_executor_backend"] == "mp"
    assert kwargs["async_scheduling"] is False
    assert kwargs["worker_cls"] == "verl_hardware_plugin.accelerators.neuron.rollout.worker.NeuronRLWorker"
    assert kwargs["additional_config"]["neuron_config"]["enable_structured_outputs"] is True
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] is None


def test_server_rejects_sampling_options_native_generation_cannot_honor(neuron_vllm):
    preprocess = neuron_vllm.NeuronVLLMHttpServer._preprocess_sampling_params
    preprocess(None, {"temperature": 1.0, "top_k": -1, "top_p": 1.0})
    with pytest.raises(ValueError, match="repetition_penalty"):
        preprocess(None, {"repetition_penalty": 1.1})


def test_update_requires_pause(neuron_vllm):
    instance = server([])
    instance._submission_paused = False
    with pytest.raises(RuntimeError, match="paused"):
        asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    instance.collective_rpc.assert_not_called()


def test_rollout_rejects_missing_sampled_token_logprobs(neuron_vllm):
    output = SimpleNamespace(token_ids=[7, 8], log_probs=[])
    with pytest.raises(RuntimeError, match="each sampled token"):
        neuron_vllm.NeuronVLLMHttpServer._validate_output(output, True)
    output.log_probs = [-0.5, -1.0]
    neuron_vllm.NeuronVLLMHttpServer._validate_output(output, True)


def test_prepare_reports_the_rollout_host_for_nixl(neuron_vllm, monkeypatch):
    monkeypatch.setattr(neuron_vllm.ray.util, "get_node_ip_address", lambda: "10.0.0.2")
    instance = SimpleNamespace(config=SimpleNamespace(tensor_model_parallel_size=4))
    metadata = asyncio.run(neuron_vllm.NeuronVLLMHttpServer.execute_checkpoint_engine(instance, "prepare"))
    assert metadata == {"role": "rollout", "rollout_tp": 4, "host": "10.0.0.2"}


def test_collective_rpc_returns_worker_acknowledgements(neuron_vllm):
    instance = SimpleNamespace(engine=SimpleNamespace(collective_rpc=AsyncMock(return_value=[3, 4])))
    result = asyncio.run(neuron_vllm.NeuronVLLMHttpServer.collective_rpc(instance, "weight_sync_recv", timeout=12))
    assert result == [3, 4]
    instance.engine.collective_rpc.assert_awaited_once_with(method="weight_sync_recv", timeout=12, args=(), kwargs=None)


@pytest.mark.parametrize("config_value", [{"repetition_penalty": 1.2}, {"full_determinism": True}])
def test_generate_validates_configuration_defaults(neuron_vllm, config_value):
    from omegaconf import OmegaConf

    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = OmegaConf.create({"full_determinism": False, "seed": 42, **config_value})
    instance.replica_rank = 0
    with pytest.raises(ValueError, match="Native Neuron sampling"):
        asyncio.run(instance.generate([1], {}, "request"))


@pytest.mark.parametrize("neuron_vllm", ["vllm", "vllm_rollout"], indirect=True)
def test_checkpoint_manager_can_fetch_layout_before_nixl_update(neuron_vllm):
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.collective_rpc = AsyncMock()
    assert asyncio.run(instance.fetch_rollout_layout()) is None
    instance.collective_rpc.assert_not_awaited()


@pytest.mark.parametrize("neuron_vllm", ["vllm", "vllm_rollout"], indirect=True)
@pytest.mark.parametrize("tokens,logprobs", [([2], [-0.4]), ([], None)])
def test_generate_delegates_and_preserves_abort(neuron_vllm, monkeypatch, tokens, logprobs):
    from omegaconf import OmegaConf

    result = SimpleNamespace(token_ids=tokens, log_probs=logprobs)
    generate = AsyncMock(return_value=result)
    monkeypatch.setattr(_FakeHttpServer, "generate", generate, raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = OmegaConf.create({"full_determinism": False})
    params = {"logprobs": True}
    assert asyncio.run(instance.generate([1], params, "request", session_id="conversation")) is result
    assert generate.call_args.kwargs["session_id"] == "conversation"
    assert params == {"logprobs": True}
    assert generate.call_args.args[1]["detokenize"] is False
    if tokens:
        result.log_probs = []
        with pytest.raises(RuntimeError, match="each sampled token"):
            asyncio.run(instance.generate([1], params, "request"))


@pytest.mark.parametrize("returns", [[[5, 0]], [[5, 5], [{}, {}]]])
def test_failed_update_does_not_advance_policy(returns, neuron_vllm):
    instance = server(returns)
    with pytest.raises(RuntimeError):
        asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    assert instance.global_steps == 0
    assert instance._submission_paused
    instance.engine.reset_prefix_cache.assert_not_called()


def test_update_advances_only_after_all_workers_apply_and_verify(neuron_vllm):
    checksum = {"model.norm.weight": [2.0, 2.0]}
    instance = server([[5, 5], [checksum, checksum]])
    result = asyncio.run(neuron_vllm.NeuronVLLMHttpServer.update_weights(instance, global_steps=1))
    assert instance.global_steps == 1
    assert result["neuron_nixl/verified_replicated_parameters"] == 1
    instance.engine.reset_prefix_cache.assert_awaited_once()


@pytest.mark.parametrize("load_format", ["dummy", "auto"])
def test_lora_connect_requires_the_loaded_base_checkpoint(neuron_vllm, load_format):
    schedule = [("model.o_proj.lora_A.weight", (2, 4), "bfloat16"), ("model.o_proj.lora_B.weight", (4, 2), "bfloat16")]
    spec = SimpleNamespace(timeout_s=30, receiver=lambda replica: {"replica": replica})
    instance = SimpleNamespace(
        config=SimpleNamespace(load_format=load_format, tensor_model_parallel_size=1),
        collective_rpc=AsyncMock(return_value=[{"tp_rank": 0, "device": "neuron"}]),
    )
    kwargs = dict(spec=spec, schedule=schedule, checksums={}, bucket_bytes=64, replica_index=0)
    call = neuron_vllm.NeuronVLLMHttpServer.execute_checkpoint_engine(instance, "init_process_group", **kwargs)
    if load_format == "dummy":
        with pytest.raises(ValueError, match="load_format=auto"):
            asyncio.run(call)
        instance.collective_rpc.assert_not_called()
        return
    asyncio.run(call)
    instance.collective_rpc.assert_awaited_once_with("weight_sync_connect", timeout=30, args=({"replica": 0}, schedule))


@pytest.mark.parametrize("lora_rank,merged", [(0, False), (16, True)])
def test_lora_rollout_serves_the_merged_model(neuron_vllm, lora_rank, merged):
    model_config = SimpleNamespace(lora_rank=lora_rank, lora={"type": "lora", "rank": 0})
    server = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    config = server._init_model_config(model_config)
    assert config.lora.get("merge", False) is merged


@pytest.fixture
def host_sampling_platform():
    """vLLM-Neuron 0.32.0.1.3.0's request check when on_device_sampling_config=None selects the V1 CPU sampler."""

    class Platform:
        _reject_v1_cpu_sampled = True
        checked = []

        @classmethod
        def validate_request(cls, processed_inputs, params):
            from vllm.exceptions import VLLMValidationError
            from vllm.sampling_params import SamplingType

            if cls._reject_v1_cpu_sampled and getattr(params, "sampling_type", None) != SamplingType.GREEDY:
                raise VLLMValidationError("The CPU sampler of the V1 model runner supports only greedy requests")
            cls.checked.append(params)

    return Platform


def test_host_sampling_admits_sampled_requests_after_the_worker_patch(neuron_vllm, host_sampling_platform, monkeypatch):
    platforms = pytest.importorskip("vllm.platforms")
    SamplingParams = pytest.importorskip("vllm.sampling_params").SamplingParams
    monkeypatch.setattr(platforms, "current_platform", host_sampling_platform(), raising=False)
    calls = []

    async def run_server(self, args):
        # The upstream server compiles the engine and patches the workers' sampler here.
        calls.append(args)
        assert host_sampling_platform._reject_v1_cpu_sampled

    monkeypatch.setattr(_FakeHttpServer, "run_server", run_server, raising=False)
    server = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    asyncio.run(server.run_server("args"))
    assert calls == ["args"]
    accepted = [
        SamplingParams(temperature=1.0, top_k=-1, top_p=1.0),
        SamplingParams(temperature=0.7, top_k=20, top_p=0.9),
        SamplingParams(temperature=0.0, seed=1234),
    ]
    for params in accepted:
        host_sampling_platform.validate_request(None, params)
    assert host_sampling_platform.checked == accepted
    VLLMValidationError = pytest.importorskip("vllm.exceptions").VLLMValidationError
    with pytest.raises(VLLMValidationError, match="bad_words"):
        host_sampling_platform.validate_request(None, SamplingParams(temperature=1.0, bad_words=["x"]))


@pytest.mark.parametrize(
    "options",
    [
        {"seed": 1},
        {"repetition_penalty": 1.1},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"allowed_token_ids": [1, 2]},
        {"min_p": 0.1},
        {"min_tokens": 4},
        {"logit_bias": {1: 5.0}},
        {"bad_words": ["x"]},
        {"temperature": 0.0, "logit_bias": {1: 5.0}},
        {"temperature": 0.0, "bad_words": ["x"]},
    ],
)
def test_host_sampling_rejects_options_its_sampler_cannot_apply(neuron_vllm, host_sampling_platform, options):
    SamplingParams = pytest.importorskip("vllm.sampling_params").SamplingParams
    VLLMValidationError = pytest.importorskip("vllm.exceptions").VLLMValidationError
    # As with on-device sampling, where vLLM-Neuron does not reject sampled requests: the option check is separate.
    host_sampling_platform._reject_v1_cpu_sampled = False
    neuron_vllm.reject_unsupported_sampling_options(host_sampling_platform)
    name = next(name for name in options if name != "temperature")
    with pytest.raises(VLLMValidationError, match=f"Native Neuron sampling does not support {name}"):
        host_sampling_platform.validate_request(None, SamplingParams(**{"temperature": 1.0, **options}))
    pooling = object()
    host_sampling_platform.validate_request(None, pooling)
    assert host_sampling_platform.checked == [pooling]


def test_host_sampling_option_check_refuses_a_changed_validate_request(neuron_vllm):
    class Platform:
        @classmethod
        def validate_request(cls, prompt, params, lora_request):
            pass

    original = Platform.validate_request
    with pytest.raises(RuntimeError, match="Incompatible native vLLM hook validate_request"):
        neuron_vllm.reject_unsupported_sampling_options(Platform)
    assert Platform.validate_request == original


def speculative_config(**overrides):
    from omegaconf import OmegaConf

    config = {
        "calculate_log_probs": False,
        "temperature": 1.0,
        "top_k": 256,
        "val_kwargs": {"do_sample": True, "temperature": 0.6, "top_k": 20},
        "mtp": {"enable": False, "enable_rollout": False},
    }
    return OmegaConf.merge(OmegaConf.create(config), OmegaConf.create(overrides))


@pytest.mark.parametrize("method", ["dflash", "eagle3"])
def test_speculative_decoding_selects_the_device_sampler(monkeypatch, neuron_vllm, method):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config()
    kwargs = {"speculative_config": {"method": method, "model": "/draft", "num_speculative_tokens": 15}}
    instance._preprocess_engine_kwargs(kwargs)
    assert instance._speculative_decoding
    assert kwargs["additional_config"]["neuron_config"]["on_device_sampling_config"] == {"max_top_k": 256}
    assert kwargs["speculative_config"]["method"] == method


@pytest.mark.parametrize(
    "overrides,method,match",
    [
        ({}, "ngram", "supports methods dflash, eagle3"),
        ({}, None, "supports methods dflash, eagle3"),
        ({"calculate_log_probs": True}, "dflash", "calculate_log_probs=false"),
        ({"top_k": -1}, "dflash", "top_k=-1"),
        ({"top_k": 512}, "dflash", "top_k=512"),
        ({"val_kwargs": {"top_k": -1}}, "dflash", "top_k=-1"),
        ({"mtp": {"enable": True, "enable_rollout": True}}, "dflash", "MTP"),
    ],
)
def test_speculative_decoding_rejects_unsupported_rollout_settings(monkeypatch, neuron_vllm, overrides, method, match):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(**overrides)
    with pytest.raises(ValueError, match=match):
        instance._preprocess_engine_kwargs({"speculative_config": {"method": method}})


def test_speculative_decoding_allows_greedy_validation_without_top_k(monkeypatch, neuron_vllm):
    monkeypatch.delenv("NEURON_RT_VISIBLE_CORES", raising=False)
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance.config = speculative_config(val_kwargs={"do_sample": False, "top_k": -1})
    instance._preprocess_engine_kwargs({"speculative_config": {"method": "dflash"}})


@pytest.mark.parametrize(
    "params,match",
    [
        ({"temperature": 1.0, "top_k": 256, "logprobs": True}, "token ids only"),
        ({"temperature": 1.0, "top_k": 256, "logprobs": 0}, "token ids only"),
        ({"temperature": 1.0, "top_k": -1}, "at most 256 candidates"),
        ({"temperature": 1.0, "top_k": 0}, "at most 256 candidates"),
        ({"temperature": 0.0, "top_k": -1, "logprobs": False}, None),
        ({"temperature": 1.0, "top_k": 256, "top_p": 0.9, "logprobs": False}, None),
    ],
)
def test_speculative_requests_need_token_ids_only_and_a_bounded_top_k(neuron_vllm, params, match):
    instance = object.__new__(neuron_vllm.NeuronVLLMHttpServer)
    instance._speculative_decoding = True
    if match is None:
        instance._preprocess_sampling_params(params)
    else:
        with pytest.raises(ValueError, match=match):
            instance._preprocess_sampling_params(params)
    # Without speculative decoding the CPU sampler serves the full vocabulary and log-probabilities.
    instance._speculative_decoding = False
    instance._preprocess_sampling_params({"temperature": 1.0, "top_k": -1, "logprobs": True})
