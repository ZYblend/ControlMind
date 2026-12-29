"""Continuous SISO reference tracking with optional additive feedforward."""
from dataclasses import dataclass
from numbers import Real

import control as ct
import numpy as np


@dataclass(frozen=True)
class Tracking:
    system: ct.StateSpace
    feedforward: ct.StateSpace
    # For state feedback, u = -Kx - Ki*z + F*r with z' = r-y.
    K: np.ndarray | None = None
    Ki: float | None = None

    @property
    def output(self):
        return self.system[0, 0]

    @property
    def effort(self):
        return self.system[1, 0]


def _ss(value):
    if isinstance(value, Real):
        value = ct.tf([float(value)], [1])
    if not isinstance(value, (ct.TransferFunction, ct.StateSpace)) or not value.issiso() or value.dt not in (0, None):
        raise ValueError("Expected continuous SISO dynamics or a scalar gain")
    model = ct.ss(value)
    if value.dt is None and model.nstates:
        raise ValueError("Specify continuous time explicitly")
    if not all(np.isfinite(m).all() for m in (model.A, model.B, model.C, model.D)):
        raise ValueError("Nonfinite dynamics")
    return model


def tracking(plant, feedback=None, *, feedforward=None, Q=None, R=None):
    """Build the reference-to-[output, effort] model. State feedback requires explicit Q and R."""
    state = isinstance(feedback, str)
    if state and feedback not in ("LQR", "LQI"):
        raise ValueError("Use LQR, LQI or a classical controller model")
    if state and not isinstance(plant, ct.StateSpace):
        raise ValueError("Specify a state-space plant in the coordinates used by Q")
    p = _ss(plant)
    if not p.nstates or p.D.item() != 0:
        raise ValueError("Expected a strictly proper dynamic plant")
    A, B, C = p.A, p.B, p.C
    n = p.nstates
    K = Ki = None
    if state:
        integral = feedback == "LQI"
        q, r = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
        if (q.shape != (n + integral, n + integral) or r.shape != (1, 1)
                or not np.isfinite(q).all() or not np.isfinite(r).all()
                or not np.allclose(q, q.T) or np.linalg.eigvalsh(q).min() < -1e-12 or r.item() <= 0):
            raise ValueError("Expected symmetric positive semidefinite Q and positive scalar R")
        a, b = A, B
        if integral:
            a = np.block([[A, np.zeros((n, 1))], [-C, np.zeros((1, 1))]])
            b = np.vstack((B, [[0.]]))
        try:
            gains, _, _ = ct.lqr(a, b, q, r)
        except np.linalg.LinAlgError as exc:
            raise ValueError("No stabilizing Riccati solution for this model and cost") from exc
        K = gains[:, :n]
        Ki = float(gains[0, n]) if integral else None
        # Dynamic block driven by tracking error, separate from full state feedback.
        h = ct.ss([[0]], [[1]], [[-Ki]], [[0]]) if integral else _ss(0)
    else:
        if Q is not None or R is not None:
            raise ValueError("Q and R apply only to LQR and LQI")
        h = _ss(0 if feedback is None else feedback)

    if feedforward is None:
        feedforward = "dc" if feedback is None or (state and feedback == "LQR") else 0
    if isinstance(feedforward, str):
        if feedforward != "dc":
            raise ValueError("Use 'dc', a gain or a stable proper feedforward model")
        # Solve for x and u at unit output, compensating the state feedback at equilibrium.
        try:
            eq = np.linalg.solve(np.block([[A, B], [C, np.zeros((1, 1))]]), np.r_[np.zeros(n), 1.])
        except np.linalg.LinAlgError as exc:
            raise ValueError("No unique unit-output equilibrium") from exc
        feedforward = eq[-1] + ((K @ eq[:-1]).item() if state else 0.)
    f = _ss(feedforward)
    if np.any(f.poles().real >= 0):
        raise ValueError("Feedforward must be stable")

    # Joint states [plant, error controller, feedforward]. Keep internal modes.
    m, k = h.nstates, f.nstates
    ux = np.hstack((-h.D @ C - (K if state else 0), h.C, f.C))
    ur = h.D + f.D
    dynamics = np.vstack((
        np.hstack((A, np.zeros((n, m+k)))) + B @ ux,
        np.hstack((-h.B @ C, h.A, np.zeros((m, k)))),
        np.hstack((np.zeros((k, n+m)), f.A))))
    if not np.all(np.linalg.eigvals(dynamics).real < -1e-9):
        raise ValueError("Unstable or marginal internal dynamics")
    system = ct.ss(dynamics, np.vstack((B @ ur, h.B, f.B)),
                   np.vstack((np.hstack((C, np.zeros((1, m+k)))), ux)),
                   np.vstack(([[0.]], ur)), inputs=["r"], outputs=["y", "u"])
    return Tracking(system, f, K, Ki)
