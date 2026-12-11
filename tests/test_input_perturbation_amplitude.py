from types import SimpleNamespace

import pytest
import torch

from library import input_perturbation_amplitude as amplitude


def args(**values):
    options=dict(ip_noise_amplitude_mode='uniform_energy',ip_noise_amplitude_spread=.75,
        ip_noise_gamma=.1,ip_noise_gamma_random_strength=False,
        flow_input_perturbation_mode='capped_accumulated_error',
        flow_input_perturbation_accumulation_power=1.3,flow_input_perturbation_sigma_max_ratio=.5)
    options.update(values)
    return SimpleNamespace(**options)


def test_per_example_draws_are_bounded_energy_matched_and_reproducible():
    a=args();m=amplitude.sample_multipliers(a,200000,generator=torch.Generator().manual_seed(4))
    assert .5<=float(m.min())<=float(m.max())<=1.75**.5
    assert float(m.square().mean())==pytest.approx(1.,abs=.003)
    assert float(m.std())>.1
    torch.testing.assert_close(m,amplitude.sample_multipliers(a,len(m),generator=torch.Generator().manual_seed(4)))


def test_zero_spread_control_preserves_rng_consumption():
    a=args(ip_noise_amplitude_spread=0.);g=torch.Generator().manual_seed(4)
    assert torch.equal(amplitude.sample_multipliers(a,16,generator=g),torch.ones(16))
    control=torch.randn(8,generator=g)
    g=torch.Generator().manual_seed(4);amplitude.sample_multipliers(args(),16,generator=g)
    assert torch.equal(control,torch.randn(8,generator=g))


def test_post_cap_rms_control_matches_expected_curve_and_rng():
    a=args(ip_noise_amplitude_mode='uniform_energy_rms_control')
    sigmas=torch.tensor([0.,.03,.1,.15,.3,.65,1.])
    reference=torch.zeros(7,2,4,4)
    g=torch.Generator().manual_seed(6)
    m=amplitude.sample_multipliers(a,7,generator=g)
    assert torch.equal(m,torch.ones(7))
    rng_after=torch.randn(4,generator=g)
    other=torch.Generator().manual_seed(6);amplitude.sample_multipliers(args(),7,generator=other)
    assert torch.equal(rng_after,torch.randn(4,generator=other))
    strength=amplitude.strength_tensor(a,reference,.1,m,sigmas=sigmas).flatten()
    expected=torch.tensor([amplitude.expected_state_rms(args(),float(s)) for s in sigmas])
    torch.testing.assert_close(strength,expected,atol=1e-7,rtol=1e-5)
    for s in sigmas:
        assert amplitude.realized_state_rms(a,float(s),.1)==pytest.approx(amplitude.expected_state_rms(args(),float(s)))


@pytest.mark.parametrize('spread',[0.,.25,.75,1.])
@pytest.mark.parametrize('sigma',[0.,.03,.1,.15,.3,.65,1.])
def test_expected_capped_energy_matches_sampling(spread,sigma):
    a=args(ip_noise_amplitude_spread=spread)
    m=amplitude.sample_multipliers(a,100000,generator=torch.Generator().manual_seed(7))
    simulated=torch.minimum(.1*m*(1-sigma)**1.3,torch.tensor(.5*sigma))
    expected=amplitude.expected_state_rms(a,sigma)
    assert float(simulated.square().mean().sqrt())==pytest.approx(expected,abs=.0003)


def test_cap_applied_after_multiplier_and_spatial_map_supported():
    a=args();reference=torch.zeros(2,4,2,3);sigma=torch.tensor([[[[1.,.65,.3],[.1,.03,0.]]]]).expand(2,-1,-1,-1)
    m=torch.tensor([.5,1.75**.5])
    actual=amplitude.strength_tensor(a,reference,.1,m,sigmas=sigma)
    expected=torch.minimum(.1*m[:,None,None,None]*(1-sigma)**1.3,.5*sigma)
    torch.testing.assert_close(actual,expected)
    assert (actual<=.5*sigma).all()
    assert actual[1,0,1,0]==pytest.approx(.05)
    assert actual[:,:,-1,-1].abs().max()==0


@pytest.mark.parametrize('spread',[-1.,1.1,float('nan'),float('inf')])
def test_invalid_spread_rejected(spread):
    with pytest.raises(ValueError,match='spread'):amplitude.validate_options(args(ip_noise_amplitude_spread=spread))


def test_legacy_random_strength_conflict_rejected():
    with pytest.raises(ValueError,match='cannot be combined'):
        amplitude.validate_options(args(ip_noise_gamma_random_strength=True))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_broadcast_and_finite_values():
    ref=torch.zeros(4,32,8,8,device='cuda',dtype=torch.bfloat16)
    m=amplitude.sample_multipliers(args(),4,'cuda')
    result=amplitude.strength_tensor(args(),ref,.1,m,sigmas=torch.tensor([0.,.03,.3,1.]))
    assert result.shape==(4,1,1,1) and torch.isfinite(result).all()


def _noise_with_sigmas(args, *positional, **kwargs):
    return train_util.get_noise_noisy_latents_and_timesteps(args, *positional, return_sigmas=True, **kwargs)
