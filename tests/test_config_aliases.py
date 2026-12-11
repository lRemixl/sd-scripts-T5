import argparse
import importlib
import sys
import pytest
import toml
import torch
from library import train_util
from library.argparse_config import normalize_config_aliases

@pytest.fixture(scope='module')
def network_parser():
    return importlib.import_module('sdxl_train_network').setup_parser()

def load_config(parser, tmp_path, monkeypatch, values, cli=()):
    path = tmp_path / 'training.toml'
    path.write_text(toml.dumps({'training_arguments': values}), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['trainer', '--config_file', str(path), *cli])
    return train_util.read_config_from_file(parser.parse_args(), parser)

@pytest.mark.parametrize('alias,destination,value', [('input_perturbation_probability', 'ip_noise_gamma_probability', 0.3), ('input_perturbation_gamma', 'ip_noise_gamma', 0.2), ('input_perturbation_random_strength', 'ip_noise_gamma_random_strength', True), ('input_perturbation_random_strength', 'ip_noise_gamma_random_strength', False), ('input_perturbation_distribution', 'ip_noise_distribution', 'uniform'), ('input_perturbation_sigma_min', 'ip_noise_sigma_min', 0.6), ('input_perturbation_sigma_max', 'ip_noise_sigma_max', 0.8), ('flow_input_perturbation_sigma_min', 'ip_noise_sigma_min', 0.6), ('flow_input_perturbation_sigma_max', 'ip_noise_sigma_max', 0.8), ('torch_compile_adapter', 'torch_compile_jina_adapter', True), ('fp32_parameters_with_bf16_autocast', 'fp32_parameters_bf16_autocast', True)])
def test_training_toml_aliases_reach_actual_destinations(network_parser, tmp_path, monkeypatch, alias, destination, value):
    args = load_config(network_parser, tmp_path, monkeypatch, {alias: value})
    expected = not value if alias.startswith(('no_', 'no-')) else value
    assert getattr(args, destination) == expected
    assert not hasattr(args, alias)

@pytest.mark.parametrize('flag', ['--ip_noise_gamma_probability', '--input_perturbation_probability'])
def test_cli_overrides_toml_probability_alias(network_parser, tmp_path, monkeypatch, flag):
    args = load_config(network_parser, tmp_path, monkeypatch, {'input_perturbation_probability': 0.3}, [flag, '.7'])
    assert args.ip_noise_gamma_probability == 0.7
    assert not hasattr(args, 'input_perturbation_probability')

def test_toml_probability_controls_real_per_example_perturbation(network_parser, tmp_path, monkeypatch):
    args = load_config(network_parser, tmp_path, monkeypatch, {'input_perturbation_gamma': 0.2, 'input_perturbation_probability': 0.3})
    monkeypatch.setattr(torch, 'randn_like', lambda x: torch.ones_like(x))
    draws = torch.tensor([0.1, 0.2, 0.29, 0.3, 0.5, 0.9])
    monkeypatch.setattr(torch, 'rand', lambda shape, **kwargs: draws.to(kwargs['device']))
    result = train_util.apply_input_perturbation(args, torch.zeros(6, 1, 1, 1))
    torch.testing.assert_close(result.flatten(), torch.tensor([0.2, 0.2, 0.2, 0.0, 0.0, 0.0]))

def test_toml_sigma_aliases_gate_real_perturbation(network_parser, tmp_path, monkeypatch):
    args = load_config(network_parser, tmp_path, monkeypatch, {'flow_model': True, 'input_perturbation_gamma': 0.2, 'flow_input_perturbation_sigma_min': 0.2, 'input_perturbation_sigma_max': 0.8})
    monkeypatch.setattr(torch, 'randn_like', lambda x: torch.ones_like(x))
    sigmas = torch.tensor([0.0, 0.1, 0.2, 0.5, 0.8, 1.0])
    result = train_util.apply_input_perturbation(args, torch.zeros(6, 1, 1, 1), distribution_sigmas=sigmas)
    torch.testing.assert_close(result.flatten(), torch.tensor([0.0, 0.0, 0.2, 0.2, 0.2, 0.0]))

@pytest.mark.parametrize('negative,value,expected', [('no-compile', True, False), ('no-compile', False, True), ('no-fast', True, False), ('no-fast', False, True)])
def test_negative_boolean_options_preserve_polarity(negative, value, expected):
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--no-fast', dest='fast', action='store_false', default=True)
    destination = 'compile' if negative == 'no-compile' else 'fast'
    assert normalize_config_aliases({negative: value}, parser) == {destination: expected}

def test_canonical_booleans_unknown_keys_and_input_are_preserved():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    config = {'compile': False, 'legacy_extension': [1, 2]}
    assert normalize_config_aliases(config, parser) == config
    assert config == {'compile': False, 'legacy_extension': [1, 2]}

def test_hyphenated_long_option_maps_to_underscore_destination():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-count', type=int)
    assert normalize_config_aliases({'worker-count': 4}, parser) == {'worker_count': 4}

@pytest.mark.parametrize('reverse', [False, True])
def test_conflicting_spellings_are_rejected_independent_of_order(reverse):
    parser = argparse.ArgumentParser()
    parser.add_argument('--probability', '--chance', type=float)
    items = [('probability', 0.2), ('chance', 0.3)]
    with pytest.raises(ValueError, match="Conflicting TOML settings for 'probability'"):
        normalize_config_aliases(dict(reversed(items) if reverse else items), parser)

def test_identical_spellings_collapse_and_equivalent_negative_flags_agree():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probability', '--chance', type=float)
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    assert normalize_config_aliases({'probability': 0.3, 'chance': 0.3, 'compile': False, 'no-compile': True}, parser) == {'probability': 0.3, 'compile': False}

def test_negative_alias_requires_an_actual_toml_boolean():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction)
    with pytest.raises(ValueError, match='must be a boolean'):
        normalize_config_aliases({'no-compile': 'false'}, parser)

def test_sections_canonical_values_and_cli_precedence(network_parser, tmp_path, monkeypatch):
    path = tmp_path / 'sectioned.toml'
    path.write_text('[training_arguments]\ninput_perturbation_probability = 0.3\n[dataset_arguments]\nflow_input_perturbation_sigma_min = 0.2\nflow_model = true\nip_noise_gamma = 0.1\n', encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['trainer', '--config_file', str(path), '--input_perturbation_gamma', '.4'])
    args = train_util.read_config_from_file(network_parser.parse_args(), network_parser)
    assert (args.ip_noise_gamma_probability, args.ip_noise_sigma_min, args.ip_noise_gamma) == (0.3, 0.2, 0.4)

def test_exported_config_uses_canonical_destinations(network_parser, tmp_path, monkeypatch):
    args = load_config(network_parser, tmp_path, monkeypatch, {'input_perturbation_probability': 0.3, 'input_perturbation_gamma': 0.2})
    args.config_file = str(tmp_path / 'exported.toml')
    args.output_config = True
    with pytest.raises(SystemExit) as stopped:
        train_util.read_config_from_file(args, network_parser)
    assert stopped.value.code == 0
    saved = toml.load(tmp_path / 'exported.toml')
    assert saved['ip_noise_gamma_probability'] == 0.3
    assert saved['ip_noise_gamma'] == 0.2
    assert 'input_perturbation_probability' not in saved
