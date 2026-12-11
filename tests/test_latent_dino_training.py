"""Exercise the real curated full/LoRA/LyCORIS loop with both new options."""
import pytest
import torch
from safetensors import safe_open

from library import latent_dino_loss
from library.latent_dinov3 import LatentDINOConfig, LatentDINOEncoder
from tests import test_release_integration as integration


@pytest.mark.parametrize('backend', ['full','networks.lora','lycoris.kohya'])
@pytest.mark.parametrize('selection', ['unet','adapter','both'])
def test_real_training_save_resume_with_latent_dino_and_pyramid(tmp_path,monkeypatch,backend,selection):
    if backend == 'lycoris.kohya':
        pytest.importorskip(backend)
    config = LatentDINOConfig(teacher_dim=8,width=16,heads=2,context_depth=1,readout_depth=1,
                              context_grid=2,encoder_version='v2',v2_context_grids=(1,2),v2_summary_tokens=3)
    checkpoint = tmp_path/'frozen-dino.safetensors'
    LatentDINOEncoder(config).save_pretrained(checkpoint)
    original_args=integration.args
    def options(network=False,extra=()):
        value=original_args(network,extra)
        value.latent_dino_encoder=str(checkpoint)
        value.latent_dino_weight=.1
        value.latent_dino_cls_weight=.25
        value.latent_dino_checkpointing=True
        value.flow_custom_timestep_bands=['0.25:0.25:1']
        value.multires_noise_iterations=3
        value.multires_noise_probability=.5
        value.multires_noise_sigma_min=.2
        value.multires_noise_sigma_max=.4
        if backend=='lycoris.kohya':
            value.network_module=backend
            value.network_args=['preset=full-no-shared-timestep','algo=locon','conv_dim=2','conv_alpha=2']
        return value
    monkeypatch.setattr(integration,'args',options)
    runtimes=[]
    original_runtime=latent_dino_loss.LatentDINOLoss
    def runtime(*args,**kwargs):
        result=original_runtime(*args,**kwargs)
        runtimes.append(result)
        return result
    monkeypatch.setattr(latent_dino_loss,'LatentDINOLoss',runtime)
    integration.test_two_step_training_matrix(tmp_path,monkeypatch,backend!='full',selection)
    assert runtimes
    for runtime in runtimes:
        assert not runtime.encoder.training
        assert all(not p.requires_grad and p.grad is None for p in runtime.encoder.parameters())
    for file in (tmp_path/'output').glob('*.safetensors'):
        # The full-training test substitutes only the heavy SDXL save routine;
        # actual adapter/network serializers still write the production metadata.
        if backend=='full' and not file.name.startswith('llm_adapter-'):
            continue
        with safe_open(str(file),framework='pt') as saved:
            metadata=saved.metadata()
            assert metadata['ss_latent_dino_weight']=='0.1'
            assert metadata['ss_multires_noise_probability']=='0.5'
            assert metadata['ss_multires_noise_sigma_min']=='0.2'
            assert not any(key.startswith('latent_dino') for key in saved.keys())


def test_loading_frozen_loss_preserves_training_rng(tmp_path):
    from tests.test_latent_dino_loss import args
    checkpoint=tmp_path/'encoder.safetensors'
    config=LatentDINOConfig(teacher_dim=8,width=16,heads=2,context_depth=1,readout_depth=1,context_grid=2)
    LatentDINOEncoder(config).save_pretrained(checkpoint)
    before=torch.get_rng_state()
    runtime=latent_dino_loss.LatentDINOLoss(args(latent_dino_encoder=str(checkpoint)),torch.device('cpu'),torch.float32,1.,0.)
    assert torch.equal(before,torch.get_rng_state())
    assert not runtime.encoder.training
