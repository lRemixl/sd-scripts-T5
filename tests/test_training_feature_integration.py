"""Integration checks for dataset, caption, and artist-library features."""
import copy
import json
from types import SimpleNamespace

import torch
import pytest
from PIL import Image


def test_bucket_manager_and_finetuning_artist_balance(tmp_path):
    from library.train_util import BucketManager
    from library.jina_training import build_dataset
    from tests.test_release_integration import args
    manager = BucketManager(False, (128, 128), 64, 256, 32)
    manager.make_buckets()
    assert (128, 128) in manager.predefined_resos
    images = tmp_path/'images'
    images.mkdir()
    records = {}
    for index, artist in enumerate(['Alice','Alice','Bob']):
        path = images/f'{index}.png'
        Image.new('RGB',(128,128)).save(path)
        records[str(path)] = {'caption': f'solo, @{artist}'}
    metadata = tmp_path/'captions.json'
    metadata.write_text(json.dumps(records),encoding='utf-8')
    config = tmp_path/'dataset.toml'
    config.write_text(f"""[general]
artist_balance_repeats = true
artist_tag_format = '@{{artist}}'
[[datasets]]
resolution = 128
batch_size = 1
enable_bucket = true
min_bucket_reso = 64
max_bucket_reso = 256
bucket_reso_steps = 32
[[datasets.subsets]]
image_dir = '{images.as_posix()}'
metadata_file = '{metadata.as_posix()}'
""",encoding='utf-8')
    dataset = build_dataset(args(extra=['--dataset_config',str(config)])).datasets[0]
    assert sorted(info.num_repeats for info in dataset.image_data.values()) == [1,1,2]
    assert dataset.num_train_images == 4
    dataset.make_buckets()
    assert sum(info.num_repeats for info in dataset.image_data.values()) == 4


def test_artist_library_write_redacts_nested_private_provenance_without_mutation(tmp_path):
    from tests.test_sdxl_artist_conditioning import _valid_library_parts
    from llm_adapter_lib.jina.artist_conditioning import save_artist_conditioning_library, load_artist_conditioning_library
    values = _valid_library_parts()
    manifest = values[-1]
    manifest['source'] = {'path':'private/model.safetensors', 'filename':'model.safetensors',
                          'clip_l':{'path':'private/tower','files':[{'filename':'clip_l.safetensors','size_bytes':8}]}}
    manifest['extension_sources'] = [{'comfy_root':'private/comfy','path':'private/checkpoint','size_bytes':123}]
    original = copy.deepcopy(manifest)
    path = tmp_path/'artists.safetensors'
    save_artist_conditioning_library(str(path),*values)
    _, saved = load_artist_conditioning_library(str(path))
    assert manifest == original
    assert saved['source'] == {'filename':'model.safetensors','clip_l':{'files':[{'filename':'clip_l.safetensors','size_bytes':8}]}}
    assert saved['extension_sources'] == [{'size_bytes':123}]


def test_header_dropout_preserves_custom_artist_library_fields():
    from tests.test_caption_jina_input_pipeline import _dataset, _subset
    from tests.test_merged_nlp_captions import nlp_caption
    from library.caption_processing import process_caption
    caption = nlp_caption(('tags','solo'),('json_names','background: A quiet room.'),('trigger','by the artist: Alice'))
    subset = _subset(merged_caption_mode_weights='tags+json_names=1', shuffle_caption=True,
                    artist_tag_format='by the artist: {artist}', artist_tag_dropout_rate=0.,
                    merged_caption_nlp_header_dropout=1.,enable_artist_conditioning_library=True)
    text, names = process_caption(_dataset(),subset,caption,'one.png',True)
    assert names == ['Alice']
    assert 'A quiet room.' in text and 'background:' not in text and 'Alice' not in text


def test_metadata_preview_matches_training_wildcards(tmp_path):
    from library.jina_training import build_dataset
    from tests.test_release_integration import args
    from tools.preview_dataset_captions import metadata_sources
    Image.new('RGB',(64,64)).save(tmp_path/'one.png')
    metadata = tmp_path/'metadata.jsonl'
    metadata.write_text(json.dumps({'filename':'one.png','caption':'one\ntwo','tags':'@ Alice\nblue','train_resolution':[64,64]})+'\n',encoding='utf-8')
    config = tmp_path/'config.toml'
    config.write_text(f"""[[datasets]]
resolution = 64
batch_size = 1
[[datasets.subsets]]
image_dir = '{tmp_path.as_posix()}'
metadata_file = '{metadata.as_posix()}'
caption_separator = ';'
enable_wildcard = true
""",encoding='utf-8')
    group = build_dataset(args(extra=['--dataset_config',str(config)]))
    actual = next(iter(group.datasets[0].image_data.values())).caption
    preview, = metadata_sources(metadata,image_dir=tmp_path,caption_separator=';',enable_wildcard=True)
    assert actual == preview.caption == 'one;@ Alice;blue\ntwo;@ Alice;blue'


def test_artist_extraction_uses_release_tag_template(tmp_path):
    from llm_adapter_lib.jina.extract_caption_artists import extract_directory
    (tmp_path/'caption.txt').write_text('solo, by the artist: Alice, by the artist: Bob',encoding='utf-8')
    output = tmp_path/'artists.txt'
    assert extract_directory(tmp_path,output,artist_tag_format='by the artist: {artist}') == (1,2)
    assert output.read_text(encoding='utf-8').splitlines() == ['Alice','Bob']


@pytest.mark.parametrize('backend',['full','lora','lycoris'])
def test_new_controls_train_save_and_resume_together(tmp_path, monkeypatch, backend):
    from tests import test_release_integration as release
    from tests.test_merged_nlp_captions import nlp_caption
    if backend == 'lycoris':
        pytest.importorskip('lycoris.kohya')
    original = release.args
    def configured(network=False, extra=()):
        config = original(network, extra)
        config.ip_noise_gamma = .1
        config.ip_noise_sigma_min = .2
        config.ip_noise_sigma_max = .8
        if backend == 'lycoris':
            config.network_module = 'lycoris.kohya'
            config.network_args = ['preset=full-no-shared-timestep','algo=locon','conv_dim=2','conv_alpha=2']
        dataset = config.dataset_config
        dataset.write_text("""[general]
use_merged_captions = true
merged_caption_mode_weights = 'tags=1,json_names=1,tags+json_names=1'
merged_caption_target_proportions = 'tags_only=0.2,nlp_only=0.3,mixed=0.5'
merged_caption_nlp_header_dropout = 0.5
"""+dataset.read_text(encoding='utf-8'),encoding='utf-8')
        caption = nlp_caption(('tags','solo'),('json_names','background: A training scene.'))
        for index in range(3):
            (tmp_path/'latents'/f'{index}.txt').write_text(caption,encoding='utf-8')
            (tmp_path/'latents'/f'{index}_merged_captions.txt').write_text(caption,encoding='utf-8')
        return config
    monkeypatch.setattr(release,'args',configured)
    release.test_two_step_training_matrix(tmp_path,monkeypatch,network=backend!='full',selection='both')
    assert list((tmp_path/'.cache'/'caption_targets').glob('*.report.json'))



def test_consolidated_artist_snapshot_redacts_sources_and_preserves_inputs(tmp_path):
    from tests.test_sdxl_artist_conditioning import _valid_library_parts
    from llm_adapter_lib.jina.artist_conditioning import save_artist_conditioning_library, load_artist_conditioning_library
    from llm_adapter_lib.jina.consolidate_artist_conditioning import consolidate_artist_conditioning_library
    first = _valid_library_parts()
    second = _valid_library_parts()
    second[-1]['artists'] = [dict(entry,name='Extra '+entry['name'],normalized_name='extra '+entry['normalized_name']) for entry in second[-1]['artists']]
    base = tmp_path/'base.safetensors'
    shard = tmp_path/'extra.safetensors'
    save_artist_conditioning_library(str(base),*first)
    save_artist_conditioning_library(str(shard),*second)
    manifest = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
    manifest['source'] = {'path':'private/local/model','filename':'model.safetensors'}
    manifest['comfyui_additions'] = [{'file':shard.name,'artists':second[-1]['artists']}]
    manifest['comfyui_additions_version'] = 1
    base.with_suffix('.json').write_text(json.dumps(manifest),encoding='utf-8')
    before = base.read_bytes(), base.with_suffix('.json').read_bytes()
    snapshot = consolidate_artist_conditioning_library(base)
    tensors, public = load_artist_conditioning_library(snapshot)
    assert len(public['artists']) == 4
    assert public['source'] == {'filename':'model.safetensors'}
    assert set(public['consolidated_from']) == {'fingerprint'}
    assert (base.read_bytes(),base.with_suffix('.json').read_bytes()) == before
    assert torch.equal(tensors['embeddings'][:5],first[0])
    assert consolidate_artist_conditioning_library(base) == snapshot
