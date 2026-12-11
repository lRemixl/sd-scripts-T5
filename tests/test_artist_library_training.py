"""Dataset templates, exclusive artist dropout, and automatic library preparation."""
from types import SimpleNamespace
from unittest.mock import patch
import random

import pytest
import torch
from safetensors.torch import load_file

from library import caption_processing as captions
from library.artist_library_builder import collect_dataset_artist_names, prepare_artist_conditioning_library
from tests.test_caption_jina_input_pipeline import _dataset, _subset
from tests.test_sdxl_artist_conditioning import _valid_library_parts
from llm_adapter_lib.jina.artist_conditioning import save_artist_conditioning_library, load_artist_conditioning_library
from llm_adapter_lib.jina import export_sdxl_artist_conditioning as exporter


@pytest.mark.parametrize('template,tag', [('@ {artist}', '@ Alice'), ('@{artist}', '@Alice'), ('by the artist: {artist}', 'by the artist: Alice'), ('artist[{artist}]', 'artist[Alice]'), ('@{{{artist}}}', '@{Alice}')])
def test_templates_are_shared_by_extraction_balancing_and_processing(template, tag):
    text = f'A scene. {tag}, blue'
    assert captions.extract_artist_conditioning_from_rendered_text(text, template) == ('A scene. blue', ['Alice'])
    assert captions.extract_balance_artist_tags(text, artist_tag_format=template) == ['@ alice']
    subset = _subset(artist_tag_format=template, enable_artist_conditioning_library=True)
    caption, names = captions.process_caption(_dataset(), subset, f'blue, {tag}', 'image.png', True)
    assert caption == 'blue' and names == ['Alice']


@pytest.mark.parametrize('template', ['', '{artist}', '@ {name}', '@ {artist} {artist}', '@ {artist},'])
def test_bad_templates_fail_clearly(template):
    with pytest.raises(ValueError, match='artist_tag_format'):
        captions.artist_tag_regex(template)


@pytest.mark.parametrize('nlp', [False, True])
@pytest.mark.parametrize('library', [False, True])
def test_explicit_artist_dropout_is_independent_of_caption_dropout(nlp, library):
    subset = _subset(caption_tag_dropout_rate=1., artist_tag_dropout_rate=0.,
                     caption_format='nlp' if nlp else 'tags', enable_artist_conditioning_library=library,
                     artist_tag_format='by the artist: {artist}')
    caption, names = captions.process_caption(_dataset(), subset, 'A scene. by the artist: Alice, blue', 'image.png', True)
    assert names == (['Alice'] if library else [])
    assert ('Alice' in caption) == (not library)
    assert 'blue' not in caption


def test_unset_rate_follows_each_subset_and_only_draws_artist_dropout_once():
    for caption_rate in (0., 1.):
        subset = _subset(caption_tag_dropout_rate=caption_rate, artist_tag_dropout_rate=None,
                         enable_artist_conditioning_library=True)
        _, names = captions.process_caption(_dataset(), subset, '@ Alice', 'image.png', True)
        assert names == ([] if caption_rate else ['Alice'])
    subset = _subset(caption_tag_dropout_rate=.6, artist_tag_dropout_rate=.3, enable_artist_conditioning_library=True)
    with patch.object(captions.random, 'random', return_value=.5) as draw:
        assert captions.process_caption(_dataset(), subset, '@ Alice', 'image.png', True)[1] == ['Alice']
        assert draw.call_count == 1


def test_merged_artists_survive_body_and_aux_dropout_but_obey_artist_rate():
    from tests.test_merged_caption_interleaving import nlp_caption
    caption = nlp_caption(('tags', 'blue, @ Alice'), ('trigger', '@ Bob'))
    subset = _subset(caption_tag_dropout_rate=1., artist_tag_dropout_rate=0.,
                     merged_caption_mode_weights='tags=1', enable_artist_conditioning_library=True)
    text, names = captions.process_caption(_dataset(), subset, caption, 'image.png', True)
    assert text == '' and set(names) == {'Alice', 'Bob'}
    subset.artist_tag_dropout_rate = 1.
    assert captions.process_caption(_dataset(), subset, caption, 'image.png', True) == ('', [])


def _group(subset, texts):
    child = SimpleNamespace(subsets=[subset], image_data={str(i): SimpleNamespace(caption=text) for i, text in enumerate(texts)},
                            image_to_subset={str(i): subset for i in range(len(texts))})
    return SimpleNamespace(datasets=[child])


def test_discovery_is_deterministic_and_scans_all_merged_sections():
    from tests.test_merged_caption_interleaving import nlp_caption
    subset = _subset(artist_tag_format='by the artist: {artist}', enable_artist_conditioning_library=True,
                     caption_prefix='by the artist: Prefix')
    group = _group(subset, ['blue, by the artist: Alice', nlp_caption(('tags', 'by the artist: BOB'), ('trigger', 'by the artist: alice'))])
    state = random.getstate()
    assert collect_dataset_artist_names(group) == ['Alice', 'Prefix', 'BOB']
    assert random.getstate() == state
    subset.enable_artist_conditioning_library = False
    assert collect_dataset_artist_names(group) == []


@pytest.mark.parametrize('network', [False, True])
def test_both_entrypoints_expose_sources_and_inherit_dataset_templates(network):
    from tests.test_release_integration import args
    from library.config_util import BlueprintGenerator, ConfigSanitizer
    options = args(network, ['--artist_conditioning_clip_l_path', 'l', '--artist_conditioning_clip_g_path', 'g'])
    assert options.artist_tag_dropout_rate is None
    config = {'general': {'artist_tag_format': '@{artist}', 'caption_tag_dropout_rate': .2},
              'datasets': [{'subsets': [{'image_dir': 'a'}, {'image_dir': 'b', 'artist_tag_dropout_rate': 0.}]}]}
    blueprint = BlueprintGenerator(ConfigSanitizer(True, True, False, True)).generate(config, options)
    a, b = [entry.params for entry in blueprint.dataset_group.datasets[0].subsets]
    assert a.artist_tag_format == b.artist_tag_format == '@{artist}'
    assert a.artist_tag_dropout_rate is None and b.artist_tag_dropout_rate == 0.


def test_training_library_extension_preserves_original_rows_and_extra_tensors(tmp_path, monkeypatch):
    original = _valid_library_parts()
    original[4]['clip_comfy_baseline'] = {'tensor': 'clip_comfy_baseline'}
    input_path = tmp_path / 'existing.safetensors'
    save_artist_conditioning_library(str(input_path), *original, extra_tensors={'clip_comfy_baseline': torch.ones(77, 2048)})
    before = input_path.read_bytes()
    calls = []
    monkeypatch.setattr(exporter, 'load_sdxl_tokenizers', lambda _: ('t1', 't2'))
    monkeypatch.setattr(exporter, 'build_separate_clip_text_encoders', lambda *a: ('l', 'g'))
    def encode(prompts, *args):
        calls.extend(prompts)
        return [torch.full((2, 2048), 3., dtype=torch.float16) for _ in prompts], [2]*len(prompts), [2]*len(prompts)
    monkeypatch.setattr(exporter, 'encode_artist_batch', encode)
    l = tmp_path / 'l.safetensors'; l.write_bytes(b'clip l')
    g = tmp_path / 'g.safetensors'; g.write_bytes(b'clip g')
    args = SimpleNamespace(adapter_jina=True, artist_conditioning_sdxl_model_path=None,
        artist_conditioning_clip_l_path=str(l), artist_conditioning_clip_g_path=str(g),
        artist_conditioning_library_path=str(input_path), output_dir=str(tmp_path),
        artist_conditioning_batch_size=2, artist_conditioning_device='cpu')
    subset = _subset(enable_artist_conditioning_library=True)
    accelerator = SimpleNamespace(is_main_process=True, num_processes=1)
    prepare_artist_conditioning_library(args, _group(subset, ['@ Artist One, @ New Artist']), accelerator)
    assert calls == ['New Artist']
    assert input_path.read_bytes() == before
    tensors, manifest = load_artist_conditioning_library(args.artist_conditioning_library_path)
    assert torch.equal(tensors['embeddings'][:5], original[0])
    assert torch.equal(tensors['clip_comfy_baseline'], torch.ones(77, 2048))
    assert manifest['clip_comfy_baseline']['tensor'] == 'clip_comfy_baseline'
    assert manifest['artists'][-1]['name'] == 'New Artist'
    assert manifest['source'] == {}
    assert original[4]['source'] == {}
    assert 'path' not in manifest['extension_sources'][-1]['clip_l']
    assert manifest['extension_sources'][-1]['clip_l']['files'][0]['filename'] == l.name


def test_complete_library_skips_loading_clip_and_invalid_pair_fails(tmp_path, monkeypatch):
    path = tmp_path / 'existing.safetensors'
    save_artist_conditioning_library(str(path), *_valid_library_parts())
    monkeypatch.setattr(exporter, 'export_artist_conditioning', lambda _: pytest.fail('CLIP export should be skipped'))
    args = SimpleNamespace(adapter_jina=True, artist_conditioning_sdxl_model_path='unused', artist_conditioning_library_path=str(path))
    accelerator = SimpleNamespace(is_main_process=True, num_processes=1)
    subset = _subset(enable_artist_conditioning_library=True)
    prepare_artist_conditioning_library(args, _group(subset, ['@ Artist One']), accelerator)
    assert args.artist_conditioning_library_path == str(path)
    args.artist_conditioning_clip_l_path = 'l'
    with pytest.raises(ValueError, match='both'):
        prepare_artist_conditioning_library(args, _group(subset, ['@ Artist One']), accelerator)


def test_jsonl_dataset_and_tar_discovery_use_raw_captions(tmp_path):
    import json
    import numpy as np
    from library.jina_training import build_dataset
    from library import latent_tar
    from tests.test_release_integration import args
    source = tmp_path / 'source'
    source.mkdir()
    np.savez(source / 'one.npz', latents=np.zeros((32, 8, 8), np.float32),
             original_size=[64, 64], crop_ltrb=[0, 0, 64, 64])
    (source / 'one.txt').write_text('blue, @Alice', encoding='utf-8')
    metadata = tmp_path / 'metadata.jsonl'
    metadata.write_text(json.dumps({'filename': 'one.npz', 'caption': 'blue', 'tags': '@Alice', 'bucket_reso': [64,64]})+'\n', encoding='utf-8')
    archive, _ = latent_tar.package_latents(source, tmp_path / 'latents.tar')
    for tar in (False, True):
        subset = f"image_dir = '{archive.as_posix()}'" if tar else f"image_dir = '{source.as_posix()}'\nmetadata_file = '{metadata.as_posix()}'"
        config = tmp_path / f'config-{tar}.toml'
        config.write_text(f"""[general]
enable_artist_conditioning_library = true
artist_tag_format = '@{{artist}}'
caption_tag_dropout_rate = 1.0
artist_tag_dropout_rate = 0.0
[[datasets]]
resolution = 64
batch_size = 1
[[datasets.subsets]]
{subset}
""",encoding='utf-8')
        group = build_dataset(args(extra=['--dataset_config', str(config)]))
        assert collect_dataset_artist_names(group) == ['Alice']
        batch = group[0]
        assert batch['artist_conditioning_names'] == [['Alice']]
        assert batch['captions'] == ['']
        assert batch['latents'].shape == (1,32,8,8)


@pytest.mark.parametrize('records,expected', [
    ([{'caption': '@Alice'}], 'Missing filename'),
    ([{'filename': 'a', 'caption': 3}], 'caption must be text'),
    ([{'filename': 'a'}, {'filename': 'a'}], 'Duplicate filename'),
])
def test_jsonl_validation_reports_filename_and_line(tmp_path, records, expected):
    import json
    from library.dataset_metadata import load_dataset_metadata
    path = tmp_path / 'metadata.jsonl'
    path.write_text(''.join(json.dumps(record)+'\n' for record in records),encoding='utf-8')
    with pytest.raises(ValueError, match=expected) as error:
        load_dataset_metadata(path)
    assert 'metadata.jsonl:' in str(error.value)


@pytest.mark.parametrize('nlp', [False, True])
def test_artist_prefix_suffix_names_match_discovery(nlp):
    subset = _subset(artist_tag_format='by the artist: {artist}', enable_artist_conditioning_library=True,
                     caption_prefix='by the artist: Alice', caption_suffix='by the artist: Bob',
                     caption_format='nlp' if nlp else 'tags', artist_tag_dropout_rate=0., caption_tag_dropout_rate=1.)
    group = _group(subset, ['A scene.'])
    assert collect_dataset_artist_names(group) == ['Alice','Bob']
    text, names = captions.process_caption(_dataset(), subset, 'A scene.', 'one.png', True)
    assert text == '' and names == ['Alice','Bob']


@pytest.mark.parametrize('fail', [False, True])
def test_distributed_preparation_broadcasts_single_build_or_failure(monkeypatch, fail):
    from library import artist_library_builder as builder
    messages = []
    calls = []
    def build(*args):
        calls.append(True)
        if fail:
            raise ValueError('bad CLIP input')
        return 'shared.safetensors'
    def broadcast(values):
        if not messages:
            messages.append(list(values))
        else:
            values[:] = messages[0]
    monkeypatch.setattr(builder, '_prepare', build)
    monkeypatch.setattr('accelerate.utils.broadcast_object_list', broadcast)
    for main in (True, False):
        args = SimpleNamespace(adapter_jina=True, artist_conditioning_sdxl_model_path='source')
        accelerator = SimpleNamespace(is_main_process=main,num_processes=2)
        if fail:
            with pytest.raises(RuntimeError,match='bad CLIP input'):
                builder.prepare_artist_conditioning_library(args,None,accelerator)
        else:
            builder.prepare_artist_conditioning_library(args,None,accelerator)
            assert args.artist_conditioning_library_path == 'shared.safetensors'
    assert len(calls) == 1
