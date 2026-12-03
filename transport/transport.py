import torch as th
import torch
import numpy as np
import logging
from functools import partial

import enum

from . import path
from .utils import EasyDict, log_state, mean_flat
from .integrators import ode, sde, ode_selfcond, instant_x1_estimate
from scipy.stats import norm

class ModelType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    NOISE = enum.auto()  # the model predicts epsilon
    SCORE = enum.auto()  # the model predicts \nabla \log p(x)
    VELOCITY = enum.auto()  # the model predicts v(x)

class PathType(enum.Enum):
    """
    Which type of path to use.
    """

    LINEAR = enum.auto()
    GVP = enum.auto()
    VP = enum.auto()

class WeightType(enum.Enum):
    """
    Which type of weighting to use.
    """

    NONE = enum.auto()
    VELOCITY = enum.auto()
    LIKELIHOOD = enum.auto()


class Transport:

    def __init__(
        self,
        *,
        model_type,
        path_type,
        loss_type,
        train_eps,
        sample_eps,
        use_cosine_loss=False,
        use_lognorm=False,
        partitial_train=None,
        partial_ratio=1.0,
        shift_lg=False,
        lognorm_mean=0.0,
    ):
        path_options = {
            PathType.LINEAR: path.ICPlan,
            PathType.GVP: path.GVPCPlan,
            PathType.VP: path.VPCPlan,
        }

        self.loss_type = loss_type
        self.model_type = model_type
        self.path_sampler = path_options[path_type]()
        self.train_eps = train_eps
        self.sample_eps = sample_eps
        self.use_cosine_loss = use_cosine_loss
        self.use_lognorm = use_lognorm
        self.partitial_train = partitial_train
        self.partial_ratio = partial_ratio
        self.shift_lg = shift_lg
        self.lognorm_mean = lognorm_mean

    def prior_logp(self, z):
        '''
            Standard multivariate normal prior
            Assume z is batched
        '''
        shape = th.tensor(z.size())
        N = th.prod(shape[1:])
        _fn = lambda x: -N / 2. * np.log(2 * np.pi) - th.sum(x ** 2) / 2.
        return th.vmap(_fn)(z)
    

    def check_interval(
        self, 
        train_eps, 
        sample_eps, 
        *, 
        diffusion_form="SBDM",
        sde=False, 
        reverse=False, 
        eval=False,
        last_step_size=0.0,
    ):
        t0 = 0
        t1 = 1
        eps = train_eps if not eval else sample_eps
        if (type(self.path_sampler) in [path.VPCPlan]):

            t1 = 1 - eps if (not sde or last_step_size == 0) else 1 - last_step_size

        elif (type(self.path_sampler) in [path.ICPlan, path.GVPCPlan]) \
            and (self.model_type != ModelType.VELOCITY or sde): # avoid numerical issue by taking a first semi-implicit step

            t0 = eps if (diffusion_form == "SBDM" and sde) or self.model_type != ModelType.VELOCITY else 0
            t1 = 1 - eps if (not sde or last_step_size == 0) else 1 - last_step_size
        
        if reverse:
            t0, t1 = 1 - t0, 1 - t1

        return t0, t1

    def sample_logit_normal(self, mu, sigma, size=1):
        # Generate samples from the normal distribution
        samples = norm.rvs(loc=mu, scale=sigma, size=size)
        
        # Transform samples to be in the range (0, 1) using the logistic function
        samples = 1 / (1 + np.exp(-samples))

        # Numpy to Tensor
        samples = th.tensor(samples, dtype=th.float32)

        return samples

    def sample_in_range(self, mu, sigma, target_size, range_min=0, range_max=0.5):
        samples = []
        while len(samples) < target_size:
            generated_samples = self.sample_logit_normal(mu, sigma, size=target_size)
            filtered_samples = generated_samples[(generated_samples >= range_min) & (generated_samples <= range_max)]
            samples.extend(filtered_samples)
        
        # If we have more than the target size, truncate the list
        samples = samples[:target_size]
        return th.tensor(samples)

    def sample(self, x1, sp_timesteps=None, shifted_mu=0):
        """Sampling x0 & t based on shape of x1 (if needed)
          Args:
            x1 - data point; [batch, *dim]
        """
        
        x0 = th.randn_like(x1)
        t0, t1 = self.check_interval(self.train_eps, self.sample_eps)
        if not self.use_lognorm:
            if self.partitial_train is not None and th.rand(1) < self.partial_ratio:
                t = th.rand((x1.shape[0],)) * (self.partitial_train[1] - self.partitial_train[0]) + self.partitial_train[0]
            else:
                t = th.rand((x1.shape[0],)) * (t1 - t0) + t0
        else:
            # random < partial_ratio, then sample from the partial range
            if not self.shift_lg:
                if self.partitial_train is not None and th.rand(1) < self.partial_ratio:
                    t = self.sample_in_range(0, 1, x1.shape[0], range_min=self.partitial_train[0], range_max=self.partitial_train[1])
                else:
                    t = self.sample_logit_normal(0, 1, size=x1.shape[0]) * (t1 - t0) + t0
            else:
                assert self.partitial_train is None, "Shifted lognormal distribution is not compatible with partial training"
                t = self.sample_logit_normal(self.lognorm_mean, 1, size=x1.shape[0]) * (t1 - t0) + t0
        
        # overwrite t if sp_timesteps is provided (for validation)
        if sp_timesteps is not None:
            # uniform sampling between self.sp_timesteps[0] and self.sp_timesteps[1]
            t = th.rand((x1.shape[0],)) * (sp_timesteps[1] - sp_timesteps[0]) + sp_timesteps[0]

        t = t.to(x1)
        return t, x0, x1
    

    def training_losses(
        self, 
        model,  
        x1, 
        model_kwargs=None,
        sp_timesteps=None,
        shifted_mu=0,
    ):
        """Loss for training the score model
        Args:
        - model: backbone model; could be score, noise, or velocity
        - x1: datapoint
        - model_kwargs: additional arguments for the model
        """
        if model_kwargs == None:
            model_kwargs = {}
        
        t, x0, x1 = self.sample(x1, sp_timesteps, shifted_mu)
        t, xt, ut = self.path_sampler.plan(t, x0, x1)
        model_output = model(xt, t, **model_kwargs)
        B, *_, C = xt.shape
        assert model_output.size() == (B, *xt.size()[1:-1], C)

        terms = {}
        terms['pred'] = model_output
        if self.model_type == ModelType.VELOCITY:
            terms['loss'] = mean_flat(((model_output - ut) ** 2))
            if self.use_cosine_loss:
                terms['cos_loss'] = mean_flat(1 - th.nn.functional.cosine_similarity(model_output, ut, dim=1))
        else: 
            _, drift_var = self.path_sampler.compute_drift(xt, t)
            sigma_t, _ = self.path_sampler.compute_sigma_t(path.expand_t_like_x(t, xt))
            if self.loss_type in [WeightType.VELOCITY]:
                weight = (drift_var / sigma_t) ** 2
            elif self.loss_type in [WeightType.LIKELIHOOD]:
                weight = drift_var / (sigma_t ** 2)
            elif self.loss_type in [WeightType.NONE]:
                weight = 1
            else:
                raise NotImplementedError()
            
            if self.model_type == ModelType.NOISE:
                terms['loss'] = mean_flat(weight * ((model_output - x0) ** 2))
            else:
                terms['loss'] = mean_flat(weight * ((model_output * sigma_t + x0) ** 2))
                
        return terms

    def _soar_multi_renoise(self, x_rollout, t_next, x0_sc, x1_sc, N, sigma_floor):
        """Algorithm 1 (ReNoiseCorrect): draw N independent re-noise fractions u ~ U(0,1)
        for each rollout endpoint x_rollout, returning (z, t', v*) with leading dim num_sc * N.
        """
        num_sc = x_rollout.shape[0]
        if N == 1:
            x_rollout_r, t_next_r, x0_r, x1_r = x_rollout, t_next, x0_sc, x1_sc
        else:
            x_rollout_r = x_rollout.repeat_interleave(N, dim=0)
            t_next_r = t_next.repeat_interleave(N, dim=0)
            x0_r = x0_sc.repeat_interleave(N, dim=0)
            x1_r = x1_sc.repeat_interleave(N, dim=0)

        u = th.rand(num_sc * N, device=x_rollout.device, dtype=x_rollout.dtype)
        t = t_next_r * u
        alpha = 1.0 - u
        alpha_exp = path.expand_t_like_x(alpha, x_rollout_r)
        z = ((1.0 - alpha_exp) * x_rollout_r + alpha_exp * x0_r).detach()

        t_exp = path.expand_t_like_x(t, z)
        sigma = (1.0 - t_exp).clamp(min=sigma_floor)
        v = (x1_r - z) / sigma
        return z, t, v

    def training_losses_self_guidance(
        self,
        model,
        x1,
        model_kwargs=None,
        sp_timesteps=None,
        shifted_mu=0,
        sg_kwargs=None,
    ):
        """Stage 1 loss: vanilla self-conditioning flow matching."""
        if model_kwargs is None:
            model_kwargs = {}
        if sg_kwargs is None:
            sg_kwargs = {}

        shifted_t = sg_kwargs.get("shifted_t", False)
        t, x0, x1 = self.sample(x1, sp_timesteps, shifted_mu)
        t, xt, ut = self.path_sampler.plan(t, x0, x1)

        sc_rate = sg_kwargs.get("sc_rate", 0.5)
        num_samples = xt.shape[0]
        num_sc_samples = int(num_samples * sc_rate)
        y_orig = model_kwargs.get("y", None)

        boot_kwargs = dict(model_kwargs)
        boot_kwargs["s"] = torch.zeros_like(xt[:num_sc_samples])
        if y_orig is not None:
            boot_kwargs["y"] = y_orig[:num_sc_samples]
        xt_sc = xt[:num_sc_samples]
        t_sc = t[:num_sc_samples]

        with torch.no_grad():
            v_pred = model(xt_sc, t_sc, **boot_kwargs).detach()
        st_sc = instant_x1_estimate(xt_sc, t_sc, v_pred, shifted_t=shifted_t).detach()

        st = torch.cat([st_sc, torch.zeros_like(xt[num_sc_samples:])], dim=0)
        fwd_kwargs = dict(model_kwargs)
        fwd_kwargs["s"] = st
        if y_orig is not None:
            fwd_kwargs["y"] = y_orig

        model_output = model(xt, t, **fwd_kwargs)
        terms = {"pred": model_output}
        if self.model_type == ModelType.VELOCITY:
            terms["loss"] = mean_flat((model_output - ut) ** 2)
            if self.use_cosine_loss:
                terms["cos_loss"] = mean_flat(
                    1 - th.nn.functional.cosine_similarity(model_output, ut, dim=1)
                )
        else:
            raise NotImplementedError("training_losses_self_guidance requires ModelType.VELOCITY")
        return terms

    def training_losses_selfcond_evolution(
        self,
        model,
        x1,
        model_kwargs=None,
        sp_timesteps=None,
        shifted_mu=0,
        sg_kwargs=None,
    ):
        """Stage 2 loss: A0 self-conditioning with scout + main ReNoiseCorrect and FM_sc retained."""
        if model_kwargs is None:
            model_kwargs = {}
        if sg_kwargs is None:
            sg_kwargs = {}

        train_enable_scout_corr = bool(sg_kwargs.get("train_enable_scout_corr", True))
        train_enable_main_corr = bool(sg_kwargs.get("train_enable_main_corr", True))
        train_enable_fm_sc = bool(sg_kwargs.get("train_enable_fm_sc", True))

        B = x1.shape[0]
        sc_rate = sg_kwargs.get("sc_rate", 0.5)
        num_sc = int(B * sc_rate)
        if num_sc > 0 and not (train_enable_scout_corr or train_enable_main_corr or train_enable_fm_sc):
            raise ValueError("At least one of scout_corr, main_corr, fm_sc must be enabled when sc_rate > 0")

        scout_dt = float(sg_kwargs.get("scout_dt", 0.02))
        soar_lambda = float(sg_kwargs.get("soar_lambda", 1.0))
        soar_lambda_scout = float(sg_kwargs.get("soar_lambda_scout", soar_lambda))
        soar_lambda_main = float(sg_kwargs.get("soar_lambda_main", soar_lambda))
        soar_lambda_fm = float(sg_kwargs.get("soar_lambda_fm", soar_lambda))
        sigma_floor = float(sg_kwargs.get("soar_sigma_floor", 1e-3))
        shifted_t = bool(sg_kwargs.get("shifted_t", False))
        y_orig = model_kwargs.get("y", None)
        soar_N_scout = int(sg_kwargs.get("soar_N_scout", 2))
        soar_N_main = int(sg_kwargs.get("soar_N_main", 2))
        multi_n = (soar_N_scout != 1) or (soar_N_main != 1)

        if self.model_type != ModelType.VELOCITY:
            raise NotImplementedError("training_losses_selfcond_evolution requires ModelType.VELOCITY")

        t_base, x0, x1 = self.sample(x1, sp_timesteps, shifted_mu)
        _, xt_base, ut_base = self.path_sampler.plan(t_base, x0, x1)

        x_s1 = t_s1 = v_s_corr = None
        x_m2 = t_m2 = v_m_corr = None
        x1_pred = x1_pred_main = None
        x_main = xt_base[:num_sc]
        ut_sc = ut_base[:num_sc]

        if num_sc > 0:
            x0_sc = x0[:num_sc]
            x1_sc = x1[:num_sc]
            t_main = t_base[:num_sc]
            y_sc = y_orig[:num_sc] if y_orig is not None else None

            boot_kwargs = dict(model_kwargs)
            boot_kwargs["s"] = torch.zeros_like(x_main)
            if y_orig is not None:
                boot_kwargs["y"] = y_sc
            with torch.no_grad():
                v_pred = model(x_main, t_main, **boot_kwargs).detach()
            x1_pred = instant_x1_estimate(x_main, t_main, v_pred, shifted_t=shifted_t).detach()

            t_next = (t_main + scout_dt).clamp(max=1.0)
            step = path.expand_t_like_x(t_next - t_main, x_main)

            if train_enable_scout_corr:
                x_s0 = (x_main + step * v_pred).detach()
                x_s1, t_s1, v_s_corr = self._soar_multi_renoise(
                    x_s0, t_next, x0_sc, x1_sc, soar_N_scout, sigma_floor
                )

            if train_enable_main_corr:
                main_kwargs = dict(model_kwargs)
                main_kwargs["s"] = x1_pred
                if y_orig is not None:
                    main_kwargs["y"] = y_sc
                with torch.no_grad():
                    v_ms = model(x_main, t_main, **main_kwargs).detach()
                x_m1 = (x_main + step * v_ms).detach()
                x_m2, t_m2, v_m_corr = self._soar_multi_renoise(
                    x_m1, t_next, x0_sc, x1_sc, soar_N_main, sigma_floor
                )
                x1_pred_main = (
                    x1_pred.repeat_interleave(soar_N_main, dim=0) if soar_N_main != 1 else x1_pred
                )

        x_main_ns = xt_base[num_sc:]
        t_main_ns = t_base[num_sc:]
        ut_main_ns = ut_base[num_sc:]

        if num_sc > 0:
            y_sc = y_orig[:num_sc] if y_orig is not None else None
            z_parts, t_parts, s_parts, v_parts, y_parts = [], [], [], [], []
            group_sizes = {}

            if train_enable_scout_corr:
                group_sizes["scout"] = x_s1.shape[0]
                z_parts.append(x_s1); t_parts.append(t_s1)
                s_parts.append(torch.zeros_like(x_s1)); v_parts.append(v_s_corr)
                if y_sc is not None:
                    y_parts.append(y_sc.repeat_interleave(soar_N_scout, dim=0) if soar_N_scout != 1 else y_sc)
            if train_enable_main_corr:
                group_sizes["main"] = x_m2.shape[0]
                z_parts.append(x_m2); t_parts.append(t_m2)
                s_parts.append(x1_pred_main); v_parts.append(v_m_corr)
                if y_sc is not None:
                    y_parts.append(y_sc.repeat_interleave(soar_N_main, dim=0) if soar_N_main != 1 else y_sc)
            if train_enable_fm_sc:
                group_sizes["fm"] = x_main.shape[0]
                z_parts.append(x_main); t_parts.append(t_main)
                s_parts.append(x1_pred); v_parts.append(ut_sc)
                if y_sc is not None:
                    y_parts.append(y_sc)

            group_sizes["ns"] = x_main_ns.shape[0]
            z_parts.append(x_main_ns); t_parts.append(t_main_ns)
            s_parts.append(torch.zeros_like(x_main_ns)); v_parts.append(ut_main_ns)
            if y_orig is not None:
                y_parts.append(y_orig[num_sc:])

            z_all = th.cat(z_parts, dim=0)
            t_all = th.cat(t_parts, dim=0)
            s_all = th.cat(s_parts, dim=0)
            v_target = th.cat(v_parts, dim=0)
            y_all = th.cat(y_parts, dim=0) if y_orig is not None else None
        else:
            z_all = x_main_ns
            t_all = t_main_ns
            s_all = torch.zeros_like(x_main_ns)
            v_target = ut_main_ns
            y_all = y_orig[num_sc:] if y_orig is not None else None

        fwd_kwargs = dict(model_kwargs)
        fwd_kwargs["s"] = s_all
        if y_orig is not None:
            fwd_kwargs["y"] = y_all
        model_output = model(z_all, t_all, **fwd_kwargs)

        loss_scout = loss_main = loss_fm = loss_ns = None
        if num_sc > 0:
            offset = 0
            outs = {}
            for name in ("scout", "main", "fm", "ns"):
                if name in group_sizes:
                    size = group_sizes[name]
                    outs[name] = model_output[offset:offset + size]
                    offset += size

            loss_sc_terms = []
            if "scout" in outs:
                loss_scout = mean_flat((outs["scout"] - v_s_corr) ** 2)
                loss_sc_terms.append(soar_lambda_scout * loss_scout)
            if "main" in outs:
                loss_main = mean_flat((outs["main"] - v_m_corr) ** 2)
                loss_sc_terms.append(soar_lambda_main * loss_main)
            if "fm" in outs:
                loss_fm = mean_flat((outs["fm"] - ut_sc) ** 2)
                loss_sc_terms.append(soar_lambda_fm * loss_fm)

            out_ns = outs["ns"]
            loss_ns = mean_flat((out_ns - ut_main_ns) ** 2) if out_ns.shape[0] > 0 else torch.zeros(0, device=x1.device)

            if not multi_n:
                loss_sc = sum(loss_sc_terms)
                loss = th.cat([loss_sc, loss_ns], dim=0) if out_ns.shape[0] > 0 else loss_sc
            else:
                loss_sc_scalar = sum(t.mean() for t in loss_sc_terms)
                loss_ns_scalar = loss_ns.mean() if out_ns.shape[0] > 0 else torch.zeros((), device=x1.device)
                loss = (num_sc / B) * loss_sc_scalar + ((B - num_sc) / B) * loss_ns_scalar
            pred_out = outs.get("main", outs.get("scout", outs.get("fm", outs["ns"])))
        else:
            loss = mean_flat((model_output - v_target) ** 2)
            pred_out = model_output

        terms = {"pred": pred_out, "loss": loss}
        if num_sc > 0:
            if loss_scout is not None:
                terms["loss_scout"] = loss_scout.mean().detach()
            if loss_main is not None:
                terms["loss_main"] = loss_main.mean().detach()
            if loss_fm is not None:
                terms["loss_fm"] = loss_fm.mean().detach()
            if loss_ns is not None and loss_ns.numel() > 0:
                terms["loss_ns"] = loss_ns.mean().detach()
        if self.use_cosine_loss:
            terms["cos_loss"] = mean_flat(
                1 - th.nn.functional.cosine_similarity(model_output, v_target, dim=1)
            )
        return terms

    def training_losses_soar_sg_v8_fixed(
        self,
        model,
        x1,
        model_kwargs=None,
        sp_timesteps=None,
        shifted_mu=0,
        sg_kwargs=None,
    ):
        """Stage 3 loss (SRC, Algorithm 2 in the paper):
        K-step frozen scout rollout (K ~ U[K_min, K_max], step size scout_dt),
        main Euler hop conditioned on s_hat, and N-draw ReNoiseCorrect on both
        scout and main endpoints alongside plain FM on the unconditioned subset.
        """
        if model_kwargs is None:
            model_kwargs = {}
        if sg_kwargs is None:
            sg_kwargs = {}

        B = x1.shape[0]
        sc_rate = sg_kwargs.get("sc_rate", 0.5)
        num_sc = int(B * sc_rate)
        soar_lambda = float(sg_kwargs.get("soar_lambda", 1.0))
        soar_lambda_scout = float(sg_kwargs.get("soar_lambda_scout", soar_lambda))
        soar_lambda_main = float(sg_kwargs.get("soar_lambda_main", soar_lambda))
        sigma_floor = float(sg_kwargs.get("soar_sigma_floor", 1e-3))
        shifted_t = bool(sg_kwargs.get("shifted_t", False))
        y_orig = model_kwargs.get("y", None)
        soar_N_scout = int(sg_kwargs.get("soar_N_scout", 2))
        soar_N_main = int(sg_kwargs.get("soar_N_main", 2))
        multi_n = (soar_N_scout != 1) or (soar_N_main != 1)

        scout_dt = float(sg_kwargs.get("scout_dt", 0.02))
        min_scout_steps = int(sg_kwargs.get("min_scout_steps", 1))
        max_scout_steps = int(sg_kwargs.get("max_scout_steps", 3))
        train_enable_scout_corr = bool(sg_kwargs.get("train_enable_scout_corr", True))
        train_enable_main_corr = bool(sg_kwargs.get("train_enable_main_corr", True))
        train_enable_fm_ns = bool(sg_kwargs.get("train_enable_fm_ns", True))
        train_enable_scout_rollout = bool(sg_kwargs.get("train_enable_scout_rollout", True))

        if self.model_type != ModelType.VELOCITY:
            raise NotImplementedError("training_losses_soar_sg_v8_fixed requires ModelType.VELOCITY")

        t_base, x0, x1 = self.sample(x1, sp_timesteps, shifted_mu)
        _, xt_base, ut_base = self.path_sampler.plan(t_base, x0, x1)

        num_scout_steps = int(
            torch.randint(min_scout_steps, max_scout_steps + 1, size=(), device=x1.device).item()
        )

        need_sc_signal = num_sc > 0 and (train_enable_scout_corr or train_enable_main_corr)
        x_s_1 = t_s1 = v_s_corr = None
        x_m2 = t_m2 = v_m_corr = None
        x1_pred = x1_pred_main = None
        x_main = xt_base[:num_sc]
        t_main = t_base[:num_sc]
        y_sc = y_orig[:num_sc] if (y_orig is not None and num_sc > 0) else None

        if need_sc_signal:
            x0_sc = x0[:num_sc]
            x1_sc = x1[:num_sc]

            if train_enable_scout_rollout:
                offsets = torch.arange(
                    num_scout_steps + 1, device=x1.device, dtype=x1.dtype
                ) * scout_dt
                t_grid = torch.clamp(t_main.unsqueeze(1) + offsets.unsqueeze(0), max=1.0)
                t_s = t_grid[:, -1]

                x_cur = x_main.clone()
                for j in range(num_scout_steps):
                    t_j = t_grid[:, j]
                    dt_j = t_grid[:, j + 1] - t_grid[:, j]
                    sk_j = dict(model_kwargs)
                    sk_j["s"] = torch.zeros_like(x_cur)
                    if y_orig is not None:
                        sk_j["y"] = y_sc
                    with torch.no_grad():
                        v_j = model(x_cur, t_j, **sk_j).detach()
                    x_cur = (x_cur + path.expand_t_like_x(dt_j, x_cur) * v_j).detach()
                x_s = x_cur
            else:
                t_s = t_main
                x_s = x_main

            if train_enable_main_corr:
                signal_kwargs = dict(model_kwargs)
                signal_kwargs["s"] = torch.zeros_like(x_s)
                if y_orig is not None:
                    signal_kwargs["y"] = y_sc
                with torch.no_grad():
                    v_s0 = model(x_s, t_s, **signal_kwargs).detach()
                x1_pred = instant_x1_estimate(x_s, t_s, v_s0, shifted_t=shifted_t).detach()

            if train_enable_scout_corr:
                x_s_1, t_s1, v_s_corr = self._soar_multi_renoise(
                    x_s, t_s, x0_sc, x1_sc, soar_N_scout, sigma_floor
                )

            if train_enable_main_corr:
                main_sg_kwargs = dict(model_kwargs)
                main_sg_kwargs["s"] = x1_pred
                if y_orig is not None:
                    main_sg_kwargs["y"] = y_sc
                with torch.no_grad():
                    v_ms = model(x_main, t_main, **main_sg_kwargs).detach()
                hop = t_s - t_main
                x_m1 = (x_main + path.expand_t_like_x(hop, x_main) * v_ms).detach()
                x_m2, t_m2, v_m_corr = self._soar_multi_renoise(
                    x_m1, t_s, x0_sc, x1_sc, soar_N_main, sigma_floor
                )
                x1_pred_main = (
                    x1_pred.repeat_interleave(soar_N_main, dim=0) if soar_N_main != 1 else x1_pred
                )

        x_main_ns = xt_base[num_sc:]
        t_main_ns = t_base[num_sc:]
        ut_main_ns = ut_base[num_sc:]
        use_ns = train_enable_fm_ns and x_main_ns.shape[0] > 0

        out_scout = out_main = out_ns = None
        loss_scout = loss_main = loss_ns = None
        terms_cos_loss = None

        if num_sc > 0:
            z_parts, t_parts, s_parts, y_parts = [], [], [], []
            scout_n = 0
            if train_enable_scout_corr:
                scout_n = x_s_1.shape[0]
                z_parts.append(x_s_1)
                t_parts.append(t_s1)
                s_parts.append(torch.zeros_like(x_s_1))
                if y_orig is not None:
                    y_scout = y_sc.repeat_interleave(soar_N_scout, dim=0) if soar_N_scout != 1 else y_sc
                    y_parts.append(y_scout)
            if use_ns:
                z_parts.append(x_main_ns)
                t_parts.append(t_main_ns)
                s_parts.append(torch.zeros_like(x_main_ns))
                if y_orig is not None:
                    y_parts.append(y_orig[num_sc:])

            if z_parts:
                null_kwargs = dict(model_kwargs)
                null_kwargs["s"] = th.cat(s_parts, dim=0)
                if y_orig is not None:
                    null_kwargs["y"] = th.cat(y_parts, dim=0)
                out_null = model(th.cat(z_parts, dim=0), th.cat(t_parts, dim=0), **null_kwargs)
                if train_enable_scout_corr:
                    out_scout = out_null[:scout_n]
                    out_ns = out_null[scout_n:] if use_ns else None
                else:
                    out_ns = out_null

            if train_enable_main_corr:
                main_kwargs = dict(model_kwargs)
                main_kwargs["s"] = x1_pred_main
                if y_orig is not None:
                    y_main = y_sc.repeat_interleave(soar_N_main, dim=0) if soar_N_main != 1 else y_sc
                    main_kwargs["y"] = y_main
                out_main = model(x_m2, t_m2, **main_kwargs)

            loss_sc_terms = []
            if train_enable_scout_corr:
                loss_scout = mean_flat((out_scout - v_s_corr) ** 2)
                loss_sc_terms.append(soar_lambda_scout * loss_scout)
            if train_enable_main_corr:
                loss_main = mean_flat((out_main - v_m_corr) ** 2)
                loss_sc_terms.append(soar_lambda_main * loss_main)
            if use_ns:
                loss_ns = mean_flat((out_ns - ut_main_ns) ** 2)

            if not multi_n:
                if loss_sc_terms:
                    loss_sc = sum(loss_sc_terms)
                    loss = th.cat([loss_sc, loss_ns], dim=0) if loss_ns is not None else loss_sc
                else:
                    loss = loss_ns
            else:
                loss_sc_scalar = (
                    sum(t.mean() for t in loss_sc_terms)
                    if loss_sc_terms else torch.zeros((), device=x1.device)
                )
                loss_ns_scalar = (
                    loss_ns.mean() if loss_ns is not None else torch.zeros((), device=x1.device)
                )
                loss = (num_sc / B) * loss_sc_scalar + ((B - num_sc) / B) * loss_ns_scalar

            model_output_for_pred = out_main if out_main is not None else (out_scout if out_scout is not None else out_ns)

            if self.use_cosine_loss:
                cos_outs, cos_tgts = [], []
                if train_enable_scout_corr:
                    cos_outs.append(out_scout); cos_tgts.append(v_s_corr)
                if train_enable_main_corr:
                    cos_outs.append(out_main); cos_tgts.append(v_m_corr)
                if use_ns:
                    cos_outs.append(out_ns); cos_tgts.append(ut_main_ns)
                terms_cos_loss = mean_flat(
                    1 - th.nn.functional.cosine_similarity(
                        th.cat(cos_outs, dim=0), th.cat(cos_tgts, dim=0), dim=1
                    )
                )
        else:
            null_kwargs = dict(model_kwargs)
            null_kwargs["s"] = torch.zeros_like(x_main_ns)
            if y_orig is not None:
                null_kwargs["y"] = y_orig[num_sc:]
            out_ns = model(x_main_ns, t_main_ns, **null_kwargs)
            loss_ns = mean_flat((out_ns - ut_main_ns) ** 2)
            loss = loss_ns
            model_output_for_pred = out_ns
            if self.use_cosine_loss:
                terms_cos_loss = mean_flat(
                    1 - th.nn.functional.cosine_similarity(out_ns, ut_main_ns, dim=1)
                )

        terms = {
            "pred": model_output_for_pred,
            "loss": loss,
            "scout_dt": torch.tensor(float(scout_dt), device=x1.device),
            "num_scout_steps": torch.tensor(float(num_scout_steps), device=x1.device),
        }
        if loss_scout is not None:
            terms["loss_scout"] = loss_scout.mean().detach()
        if loss_main is not None:
            terms["loss_main"] = loss_main.mean().detach()
        if loss_ns is not None:
            terms["loss_ns"] = loss_ns.mean().detach()
        if self.use_cosine_loss and terms_cos_loss is not None:
            terms["cos_loss"] = terms_cos_loss
        return terms

    def get_loss_func(self, loss_type, sg_kwargs=None):
        """Return a bound loss function callable for the given SRC training stage."""
        if loss_type == "self_guidance":
            return partial(self.training_losses_self_guidance, sg_kwargs=sg_kwargs)
        elif loss_type == "selfcond_evolution":
            return partial(self.training_losses_selfcond_evolution, sg_kwargs=sg_kwargs)
        elif loss_type in ("soar_sg_v8_fixed", "src"):
            return partial(self.training_losses_soar_sg_v8_fixed, sg_kwargs=sg_kwargs)
        else:
            raise ValueError(
                f"Unknown training_loss: {loss_type!r}. "
                "Expected one of: 'self_guidance', 'selfcond_evolution', 'soar_sg_v8_fixed' ('src')."
            )
    

    def get_drift(
        self
    ):
        """member function for obtaining the drift of the probability flow ODE"""
        def score_ode(x, t, model, **model_kwargs):
            drift_mean, drift_var = self.path_sampler.compute_drift(x, t)
            model_output = model(x, t, **model_kwargs)
            return (-drift_mean + drift_var * model_output) # by change of variable
        
        def noise_ode(x, t, model, **model_kwargs):
            drift_mean, drift_var = self.path_sampler.compute_drift(x, t)
            sigma_t, _ = self.path_sampler.compute_sigma_t(path.expand_t_like_x(t, x))
            model_output = model(x, t, **model_kwargs)
            score = model_output / -sigma_t
            return (-drift_mean + drift_var * score)
        
        def velocity_ode(x, t, model, **model_kwargs):
            model_output = model(x, t, **model_kwargs)
            return model_output

        if self.model_type == ModelType.NOISE:
            drift_fn = noise_ode
        elif self.model_type == ModelType.SCORE:
            drift_fn = score_ode
        else:
            drift_fn = velocity_ode
        
        def body_fn(x, t, model, **model_kwargs):
            model_output = drift_fn(x, t, model, **model_kwargs)
            assert model_output.shape == x.shape, "Output shape from ODE solver must match input shape"
            return model_output

        return body_fn
    

    def get_score(
        self,
    ):
        """member function for obtaining score of 
            x_t = alpha_t * x + sigma_t * eps"""
        if self.model_type == ModelType.NOISE:
            score_fn = lambda x, t, model, **kwargs: model(x, t, **kwargs) / -self.path_sampler.compute_sigma_t(path.expand_t_like_x(t, x))[0]
        elif self.model_type == ModelType.SCORE:
            score_fn = lambda x, t, model, **kwagrs: model(x, t, **kwagrs)
        elif self.model_type == ModelType.VELOCITY:
            score_fn = lambda x, t, model, **kwargs: self.path_sampler.get_score_from_velocity(model(x, t, **kwargs), x, t)
        else:
            raise NotImplementedError()
        
        return score_fn


class Sampler:
    """Sampler class for the transport model"""
    def __init__(
        self,
        transport,
    ):
        """Constructor for a general sampler; supporting different sampling methods
        Args:
        - transport: an tranport object specify model prediction & interpolant type
        """
        
        self.transport = transport
        self.drift = self.transport.get_drift()
        self.score = self.transport.get_score()
    
    def __get_sde_diffusion_and_drift(
        self,
        *,
        diffusion_form="SBDM",
        diffusion_norm=1.0,
    ):

        def diffusion_fn(x, t):
            diffusion = self.transport.path_sampler.compute_diffusion(x, t, form=diffusion_form, norm=diffusion_norm)
            return diffusion
        
        sde_drift = \
            lambda x, t, model, **kwargs: \
                self.drift(x, t, model, **kwargs) + diffusion_fn(x, t) * self.score(x, t, model, **kwargs)
    
        sde_diffusion = diffusion_fn

        return sde_drift, sde_diffusion
    
    def __get_last_step(
        self,
        sde_drift,
        *,
        last_step,
        last_step_size,
    ):
        """Get the last step function of the SDE solver"""
    
        if last_step is None:
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                    x
        elif last_step == "Mean":
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                    x + sde_drift(x, t, model, **model_kwargs) * last_step_size
        elif last_step == "Tweedie":
            alpha = self.transport.path_sampler.compute_alpha_t # simple aliasing; the original name was too long
            sigma = self.transport.path_sampler.compute_sigma_t
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                    x / alpha(t)[0][0] + (sigma(t)[0][0] ** 2) / alpha(t)[0][0] * self.score(x, t, model, **model_kwargs)
        elif last_step == "Euler":
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                    x + self.drift(x, t, model, **model_kwargs) * last_step_size
        else:
            raise NotImplementedError()

        return last_step_fn

    def sample_sde(
        self,
        *,
        sampling_method="Euler",
        diffusion_form="SBDM",
        diffusion_norm=1.0,
        last_step="Mean",
        last_step_size=0.04,
        num_steps=250,
    ):
        """returns a sampling function with given SDE settings
        Args:
        - sampling_method: type of sampler used in solving the SDE; default to be Euler-Maruyama
        - diffusion_form: function form of diffusion coefficient; default to be matching SBDM
        - diffusion_norm: function magnitude of diffusion coefficient; default to 1
        - last_step: type of the last step; default to identity
        - last_step_size: size of the last step; default to match the stride of 250 steps over [0,1]
        - num_steps: total integration step of SDE
        """

        if last_step is None:
            last_step_size = 0.0

        sde_drift, sde_diffusion = self.__get_sde_diffusion_and_drift(
            diffusion_form=diffusion_form,
            diffusion_norm=diffusion_norm,
        )

        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            diffusion_form=diffusion_form,
            sde=True,
            eval=True,
            reverse=False,
            last_step_size=last_step_size,
        )

        _sde = sde(
            sde_drift,
            sde_diffusion,
            t0=t0,
            t1=t1,
            num_steps=num_steps,
            sampler_type=sampling_method
        )

        last_step_fn = self.__get_last_step(sde_drift, last_step=last_step, last_step_size=last_step_size)
            

        def _sample(init, model, **model_kwargs):
            xs = _sde.sample(init, model, **model_kwargs)
            ts = th.ones(init.size(0), device=init.device) * t1
            x = last_step_fn(xs[-1], ts, model, **model_kwargs)
            xs.append(x)

            assert len(xs) == num_steps, "Samples does not match the number of steps"

            return xs

        return _sample
    
    def sample_ode(
        self,
        *,
        sampling_method="dopri5",
        num_steps=50,
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        timestep_shift=0.0,
        self_conditioning=False,
        sg_kwargs=None,
    ):
        """returns a sampling function with given ODE settings
        Args:
        - sampling_method: type of sampler used in solving the ODE; default to be Dopri5
        - num_steps: 
            - fixed solver (Euler, Heun): the actual number of integration steps performed
            - adaptive solver (Dopri5): the number of datapoints saved during integration; produced by interpolation
        - atol: absolute error tolerance for the solver
        - rtol: relative error tolerance for the solver
        - reverse: whether solving the ODE in reverse (data to noise); default to False
        - self_conditioning: whether to use self-conditioning / SRC KxR scouting
        """
        if reverse:
            drift = lambda x, t, model, **kwargs: self.drift(x, th.ones_like(t) * (1 - t), model, **kwargs)
        else:
            drift = self.drift

        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            sde=False,
            eval=True,
            reverse=reverse,
            last_step_size=0.0,
        )

        if not self_conditioning:
            _ode = ode(
                drift=drift,
                t0=t0,
                t1=t1,
                sampler_type=sampling_method,
                num_steps=num_steps,
                atol=atol,
                rtol=rtol,
                timestep_shift=timestep_shift,
            )
        else:
            _ode = ode_selfcond(
                drift=drift,
                t0=t0,
                t1=t1,
                sampler_type=sampling_method,
                num_steps=num_steps,
                atol=atol,
                rtol=rtol,
                timestep_shift=timestep_shift,
                sg_kwargs=sg_kwargs or {},
            )
        
        return _ode.sample

    def sample_ode_likelihood(
        self,
        *,
        sampling_method="dopri5",
        num_steps=50,
        atol=1e-6,
        rtol=1e-3,
    ):
        
        """returns a sampling function for calculating likelihood with given ODE settings
        Args:
        - sampling_method: type of sampler used in solving the ODE; default to be Dopri5
        - num_steps: 
            - fixed solver (Euler, Heun): the actual number of integration steps performed
            - adaptive solver (Dopri5): the number of datapoints saved during integration; produced by interpolation
        - atol: absolute error tolerance for the solver
        - rtol: relative error tolerance for the solver
        """
        def _likelihood_drift(x, t, model, **model_kwargs):
            x, _ = x
            eps = th.randint(2, x.size(), dtype=th.float, device=x.device) * 2 - 1
            t = th.ones_like(t) * (1 - t)
            with th.enable_grad():
                x.requires_grad = True
                grad = th.autograd.grad(th.sum(self.drift(x, t, model, **model_kwargs) * eps), x)[0]
                logp_grad = th.sum(grad * eps, dim=tuple(range(1, len(x.size()))))
                drift = self.drift(x, t, model, **model_kwargs)
            return (-drift, logp_grad)
        
        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            sde=False,
            eval=True,
            reverse=False,
            last_step_size=0.0,
        )

        _ode = ode(
            drift=_likelihood_drift,
            t0=t0,
            t1=t1,
            sampler_type=sampling_method,
            num_steps=num_steps,
            atol=atol,
            rtol=rtol,
        )

        def _sample_fn(x, model, **model_kwargs):
            init_logp = th.zeros(x.size(0)).to(x)
            input = (x, init_logp)
            drift, delta_logp = _ode.sample(input, model, **model_kwargs)
            drift, delta_logp = drift[-1], delta_logp[-1]
            prior_logp = self.transport.prior_logp(drift)
            logp = prior_logp - delta_logp
            return logp, drift

        return _sample_fn