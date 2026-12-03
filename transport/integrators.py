import numpy as np
import torch as th
import torch.nn as nn
from torchdiffeq import odeint
from .path import expand_t_like_x


def instant_x1_estimate(xt, t, v_pred, shifted_t=False):
    """Extrapolate clean sample estimate s_hat = x_t + (1 - t) * v_pred."""
    if shifted_t:
        t = t + 1
    if t.shape != v_pred.shape:
        t = expand_t_like_x(t, v_pred)
    return xt + (1 - t) * v_pred


class sde:
    """SDE solver class."""
    def __init__(
        self,
        drift,
        diffusion,
        *,
        t0,
        t1,
        num_steps,
        sampler_type,
    ):
        assert t0 < t1, "SDE sampler has to be in forward time"

        self.num_timesteps = num_steps
        self.t = th.linspace(t0, t1, num_steps)
        self.dt = self.t[1] - self.t[0]
        self.drift = drift
        self.diffusion = diffusion
        self.sampler_type = sampler_type

    def __Euler_Maruyama_step(self, x, mean_x, t, model, **model_kwargs):
        w_cur = th.randn(x.size()).to(x)
        t = th.ones(x.size(0)).to(x) * t
        dw = w_cur * th.sqrt(self.dt)
        drift = self.drift(x, t, model, **model_kwargs)
        diffusion = self.diffusion(x, t)
        mean_x = x + drift * self.dt
        x = mean_x + th.sqrt(2 * diffusion) * dw
        return x, mean_x

    def __Heun_step(self, x, _, t, model, **model_kwargs):
        w_cur = th.randn(x.size()).to(x)
        dw = w_cur * th.sqrt(self.dt)
        t_cur = th.ones(x.size(0)).to(x) * t
        diffusion = self.diffusion(x, t_cur)
        xhat = x + th.sqrt(2 * diffusion) * dw
        K1 = self.drift(xhat, t_cur, model, **model_kwargs)
        xp = xhat + self.dt * K1
        K2 = self.drift(xp, t_cur + self.dt, model, **model_kwargs)
        return xhat + 0.5 * self.dt * (K1 + K2), xhat

    def __forward_fn(self):
        sampler_dict = {
            "Euler": self.__Euler_Maruyama_step,
            "Heun": self.__Heun_step,
        }
        try:
            sampler = sampler_dict[self.sampler_type]
        except KeyError:
            raise NotImplementedError("Sampler type not implemented.")
        return sampler

    def sample(self, init, model, **model_kwargs):
        x = init
        mean_x = init
        samples = []
        sampler = self.__forward_fn()
        for ti in self.t[:-1]:
            with th.no_grad():
                x, mean_x = sampler(x, mean_x, ti, model, **model_kwargs)
                samples.append(x)
        return samples


class ode:
    """ODE solver class."""
    def __init__(
        self,
        drift,
        *,
        t0,
        t1,
        sampler_type,
        num_steps,
        atol,
        rtol,
        timestep_shift,
    ):
        assert t0 < t1, "ODE sampler has to be in forward time"

        self.drift = drift
        self.t = th.linspace(t0, t1, num_steps)

        if timestep_shift > 0:
            def compute_tm(t_n, timestep_shift):
                numerator = timestep_shift * t_n
                denominator = 1 + (timestep_shift - 1) * t_n
                return numerator / denominator
            self.t = th.tensor([compute_tm(t_n, timestep_shift) for t_n in self.t])

        self.atol = atol
        self.rtol = rtol
        self.sampler_type = sampler_type

    def sample(self, x, model, **model_kwargs):
        device = x[0].device if isinstance(x, tuple) else x.device

        def _fn(t, x):
            t = th.ones(x[0].size(0)).to(device) * t if isinstance(x, tuple) else th.ones(x.size(0)).to(device) * t
            return self.drift(x, t, model, **model_kwargs)

        t = self.t.to(device)
        atol = [self.atol] * len(x) if isinstance(x, tuple) else [self.atol]
        rtol = [self.rtol] * len(x) if isinstance(x, tuple) else [self.rtol]
        return odeint(
            _fn,
            x,
            t,
            method=self.sampler_type,
            atol=atol,
            rtol=rtol,
        )


class ode_selfcond:
    """Self-conditioned ODE solver supporting SRC KxR scouting and vanilla self-conditioning."""
    def __init__(
        self,
        drift,
        *,
        t0,
        t1,
        sampler_type,
        num_steps,
        atol,
        rtol,
        timestep_shift,
        sg_kwargs,
    ):
        assert t0 < t1, "ODE sampler has to be in forward time"

        self.drift = drift
        self.t = th.linspace(t0, t1, num_steps)

        if timestep_shift > 0:
            def compute_tm(t_n, timestep_shift):
                numerator = timestep_shift * t_n
                denominator = 1 + (timestep_shift - 1) * t_n
                return numerator / denominator
            self.t = th.tensor([compute_tm(t_n, timestep_shift) for t_n in self.t])

        self.atol = atol
        self.rtol = rtol
        self.sampler_type = sampler_type
        self.sg_kwargs = sg_kwargs

    def sample(self, x, model, **model_kwargs):
        device = x[0].device if isinstance(x, tuple) else x.device
        mode = self.sg_kwargs.get("sc_inference_mode", "dynamic_scout_fixed_dt")

        if mode == "dynamic_scout_fixed_dt":
            return self._sample_dynamic_scout_fixed_dt(x, model, device, **model_kwargs)

        # Vanilla self-conditioning carry ("current"/"reference") or unconditioned ("none")
        x_pred = th.zeros_like(x).to(device)
        shifted_t = self.sg_kwargs.get("shifted_t", False)

        def _fn(t, x):
            nonlocal x_pred
            t_b = th.ones(x[0].size(0)).to(device) * t if isinstance(x, tuple) else th.ones(x.size(0)).to(device) * t
            if mode in ("current", "reference"):
                model_kwargs["s"] = x_pred
            elif mode == "none":
                model_kwargs["s"] = th.zeros_like(x).to(device)
            else:
                raise ValueError(f"Unsupported sc_inference_mode: {mode!r}")

            model_output = self.drift(x, t_b, model, **model_kwargs)
            x_pred = instant_x1_estimate(x, t_b, model_output, shifted_t=shifted_t)
            return model_output

        t = self.t.to(device)
        atol = [self.atol] * len(x) if isinstance(x, tuple) else [self.atol]
        rtol = [self.rtol] * len(x) if isinstance(x, tuple) else [self.rtol]
        return odeint(
            _fn,
            x,
            t,
            method=self.sampler_type,
            atol=atol,
            rtol=rtol,
        )

    def _sample_dynamic_scout_fixed_dt(self, x_init, model, device, **model_kwargs):
        """SRC KxR inference (Algorithm 3 in the paper).

        At each main Euler step i:
          - If R == 0 (or i >= active_steps): pass s=None (no scouting; NFE = T).
          - Otherwise run R refinement rounds from (x, t_i), starting with s_0 = 0:
              Round r = 1..R: take K Euler steps of fixed size scout_dt (clipped at t_end)
              conditioned on s_{r-1}, then extrapolate s_r at the arrived scout state.
          - Take one main Euler step at (x, t_i) conditioned on s_R, then discard s_R.

        Total NFE per sample = T * (R * (K + 1) + 1) (with T main Euler intervals).
        """
        scout_dt = float(self.sg_kwargs.get("scout_dt", 0.02))
        scout_num_steps = int(self.sg_kwargs.get("scout_num_steps", 4))
        scout_rounds = int(self.sg_kwargs.get("scout_rounds", 2))
        scout_active_pct = float(self.sg_kwargs.get("scout_active_pct", 1.0))
        scout_stride = int(self.sg_kwargs.get("scout_stride", 1))
        shifted_t = bool(self.sg_kwargs.get("shifted_t", False))
        free_x1_estimate = bool(self.sg_kwargs.get("free_x1_estimate", False))

        t_full = self.t.to(device)
        N = len(t_full)
        t_end = t_full[-1].item()
        active_steps = 0 if scout_rounds <= 0 else int(scout_active_pct * (N - 1))

        def _direct_x1_estimate(x_cur, t_b, s_in=None):
            sk = {**model_kwargs, "s": s_in}
            v = model(x_cur, t_b, **sk)
            return instant_x1_estimate(x_cur, t_b, v, shifted_t=shifted_t)

        def _scout_signal(x_cur, step_idx):
            t_cur = t_full[step_idx].item()
            t_b = th.ones(x_cur.size(0), device=device, dtype=t_full.dtype) * t_full[step_idx]

            if t_cur >= t_end:
                return _direct_x1_estimate(x_cur, t_b, s_in=None).detach()

            # K = 0: in-place refinement at fixed (x_cur, t_cur)
            if scout_num_steps == 0:
                x_pred = _direct_x1_estimate(x_cur, t_b, s_in=None).detach()
                for _ in range(1, scout_rounds):
                    x_pred = _direct_x1_estimate(x_cur, t_b, s_in=x_pred).detach()
                return x_pred

            # Fixed-dt scout schedule clipped at t_end
            t_scout_vals = [t_cur]
            for _ in range(scout_num_steps):
                nxt = t_scout_vals[-1] + scout_dt
                if nxt >= t_end:
                    t_scout_vals.append(t_end)
                    break
                t_scout_vals.append(nxt)
            t_scout = th.tensor(t_scout_vals, device=device, dtype=t_full.dtype)
            actual_scout_steps = len(t_scout) - 1
            t_final = th.ones(x_cur.size(0), device=device, dtype=t_full.dtype) * t_scout[-1]

            x_pred = None  # Round 1 uses null conditioning s = None (zeros in model)
            for _ in range(scout_rounds):
                x_s = x_cur.detach().clone()
                v_last = None
                for j in range(actual_scout_steps):
                    t_s = th.ones(x_s.size(0), device=device, dtype=t_full.dtype) * t_scout[j]
                    dt = t_scout[j + 1] - t_scout[j]
                    sk = {**model_kwargs, "s": x_pred}
                    v_j = model(x_s, t_s, **sk)
                    v_last = v_j
                    x_s = x_s + v_j * dt

                if free_x1_estimate and v_last is not None:
                    x_pred = instant_x1_estimate(x_s.detach(), t_final, v_last.detach(), shifted_t=shifted_t).detach()
                else:
                    x_pred = _direct_x1_estimate(x_s.detach(), t_final, s_in=x_pred).detach()

            return x_pred

        x = x_init.clone()
        samples = [x.clone()]
        cached_s = None

        for i in range(N - 1):
            t_b = th.ones(x.size(0), device=device, dtype=t_full.dtype) * t_full[i]
            dt = t_full[i + 1] - t_full[i]

            if i < active_steps:
                if i % scout_stride == 0:
                    s_cond = _scout_signal(x, i)
                    cached_s = s_cond
                else:
                    s_cond = cached_s
            else:
                s_cond = None

            model_kwargs["s"] = s_cond
            v_main = self.drift(x, t_b, model, **model_kwargs)
            x = x + v_main * dt
            samples.append(x.clone())

        return th.stack(samples, dim=0)
