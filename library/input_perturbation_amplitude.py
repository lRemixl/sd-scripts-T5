"""Per-example IP amplitude draws, shared by training and diagnostics."""
import math

import torch


def add_arguments(parser):
    parser.add_argument('--ip_noise_amplitude_mode', choices=('fixed', 'uniform_energy', 'uniform_energy_rms_control'), default='fixed',
        help='uniform_energy draws one multiplier per example with E[multiplier^2]=1 before sigma capping')
    parser.add_argument('--ip_noise_amplitude_spread', type=float, default=.75,
        help='uniform_energy squared multiplier is uniform on [1-spread,1+spread], spread in [0,1]')


def validate_options(args):
    mode=getattr(args,'ip_noise_amplitude_mode','fixed')
    spread=float(getattr(args,'ip_noise_amplitude_spread',.75))
    if mode not in ('fixed','uniform_energy','uniform_energy_rms_control'):
        raise ValueError('Unknown --ip_noise_amplitude_mode')
    if not math.isfinite(spread) or not 0 <= spread <= 1:
        raise ValueError('--ip_noise_amplitude_spread must be finite and in [0,1]')
    if mode!='fixed' and getattr(args,'ip_noise_gamma_random_strength',False):
        raise ValueError('Per-example IP amplitude modes cannot be combined with --ip_noise_gamma_random_strength')
    return mode,spread


def sample_multipliers(args,batch,device='cpu',generator=None):
    mode,spread=validate_options(args)
    if batch<1:raise ValueError('IP amplitude sampling requires a nonempty batch')
    if mode=='fixed':return torch.ones(batch,device=device,dtype=torch.float32)
    # Consume the same draws at spread=0 so paired controls can preserve field RNG.
    u=torch.rand((batch,),device=device,dtype=torch.float32,generator=generator)
    if mode=='uniform_energy_rms_control':return torch.ones_like(u)
    return (1+spread*(2*u-1)).clamp_min(0).sqrt()


def capped_population_rms(base,cap,spread):
    if spread==0:return torch.minimum(base,cap)
    low,high=1-spread,1+spread
    threshold=((cap/base.clamp_min(1e-20))**2).clamp(low,high)
    energy=(base.square()*(threshold.square()-low*low)/2+cap.square()*(high-threshold))/(high-low)
    return energy.clamp_min(0).sqrt()


def sigma_map(sigmas,reference):
    if sigmas is None:
        raise ValueError('Per-example capped IP amplitude requires current RF sigmas')
    sigma=torch.as_tensor(sigmas,device=reference.device,dtype=torch.float32)
    if sigma.numel()==reference.shape[0]:
        sigma=sigma.reshape(reference.shape[0],*((1,)*(reference.ndim-1)))
    elif sigma.numel()==1:
        sigma=sigma.reshape(*((1,)*reference.ndim))
    if torch.broadcast_shapes(sigma.shape,reference.shape)!=reference.shape:
        raise ValueError('IP amplitude sigma map does not broadcast to the input')
    if not torch.isfinite(sigma).all() or ((sigma<0)|(sigma>1)).any():
        raise ValueError('IP amplitude sigmas must be finite and in [0,1]')
    return sigma


def strength_tensor(args,reference,gamma,multipliers,strength_scale=None,sigmas=None):
    """Scale per-example draws, applying the capped schedule AFTER variation."""
    multiplier=multipliers.reshape(reference.shape[0],*((1,)*(reference.ndim-1)))
    if getattr(args,'flow_input_perturbation_mode','standard')=='capped_accumulated_error':
        sigma=sigma_map(sigmas,reference)
        power=float(getattr(args,'flow_input_perturbation_accumulation_power',.5))
        ratio=float(getattr(args,'flow_input_perturbation_sigma_max_ratio',.5))
        if not math.isfinite(power) or power<=0 or not math.isfinite(ratio) or ratio<=0:
            raise ValueError('Capped IP amplitude power and sigma ratio must be finite and positive')
        if getattr(args,'ip_noise_amplitude_mode','fixed')=='uniform_energy_rms_control':
            return capped_population_rms(gamma*(1-sigma).pow(power),ratio*sigma,
                                          float(getattr(args,'ip_noise_amplitude_spread',.75)))
        return torch.minimum(gamma*multiplier*(1-sigma).pow(power),ratio*sigma)
    strength=gamma*multiplier
    if strength_scale is not None:
        strength=strength*torch.as_tensor(strength_scale,device=reference.device,dtype=torch.float32)
    return strength


def nominal_scale(args,sigma):
    mode=getattr(args,'flow_input_perturbation_mode','standard')
    if mode=='standard':return sigma
    if mode=='sigma_decay':return sigma*sigma
    if mode in ('accumulated_error','capped_accumulated_error'):
        return max(0.,1-sigma)**float(getattr(args,'flow_input_perturbation_accumulation_power',.5))
    raise ValueError('Unknown RF input perturbation schedule')


def realized_state_rms(args,sigma,sampled_gamma):
    """Nominal field RMS for one draw; legacy random-strength semantics retained."""
    from library.input_perturbation_sigma import contains
    if not contains(args, sigma):
        return 0.
    if getattr(args,'ip_noise_amplitude_mode','fixed')=='uniform_energy_rms_control':
        return expected_state_rms(args,sigma)
    result=sampled_gamma*nominal_scale(args,sigma)
    if getattr(args,'flow_input_perturbation_mode','standard')=='capped_accumulated_error':
        cap=float(getattr(args,'flow_input_perturbation_sigma_max_ratio',.5))*sigma
        if getattr(args,'ip_noise_amplitude_mode','fixed')=='uniform_energy':
            return min(result,cap)
        gamma=float(args.ip_noise_gamma)
        return sampled_gamma*min(nominal_scale(args,sigma),cap/gamma) if gamma>0 else 0.
    return result


def expected_state_rms(args,sigma):
    """sqrt(E[amplitude^2]) conditional on IP application, including cap clipping.

    Applies to normalized fields; iid field RMS fluctuates around this scale.
    """
    from library.input_perturbation_sigma import contains
    if not contains(args, sigma):
        return 0.
    mode,spread=validate_options(args)
    gamma=float(args.ip_noise_gamma)
    base=gamma*nominal_scale(args,sigma)
    capped=getattr(args,'flow_input_perturbation_mode','standard')=='capped_accumulated_error'
    cap=float(getattr(args,'flow_input_perturbation_sigma_max_ratio',.5))*sigma
    if mode=='fixed':
        rms=realized_state_rms(args,sigma,gamma)
        return rms/math.sqrt(3) if getattr(args,'ip_noise_gamma_random_strength',False) else rms
    if not capped:return base
    if base<=0 or cap<=0:return 0.
    if spread==0:return min(base,cap)
    low,high=1-spread,1+spread
    threshold=(cap/base)**2
    if threshold>=high:return base
    if threshold<=low:return cap
    energy=(base*base*(threshold*threshold-low*low)/2+cap*cap*(high-threshold))/(high-low)
    return math.sqrt(max(0.,energy))
