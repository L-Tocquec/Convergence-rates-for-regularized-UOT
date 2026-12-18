"""Solvers and plots for discrete unbalanced optimal transport."""

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from tqdm.auto import tqdm


def Gaussian_measures(N, M, balanced=True, plot=True):
    """Generate two discrete Gaussian-like measures on [0, 1)."""
    if not all(isinstance(n, (int, np.integer)) and n > 0 for n in (N, M)):
        raise ValueError("N and M must be positive integers.")
    sigma = 0.1
    x = np.arange(N) / N
    y = np.arange(M) / M
    def gaussian(x, center, sigma):
        return np.exp(-((x - center) ** 2) / (2 * sigma**2))
    mu = gaussian(x, 0.2, sigma)
    nu = gaussian(y, 0.7, sigma)
    mu /= mu.sum()
    nu /= nu.sum()
    if not balanced:
        nu *= 1.5
    C = (x[:, None] - y[None, :]) ** 2
    if plot:
        plt.figure(figsize=(8, 6))
        plt.bar(x, mu, width=1 / N, color="b", label=r"$\mu$")
        plt.bar(y, nu, width=1 / M, color="r", label=r"$\nu$")
        plt.legend()
        plt.show()
    return mu, nu, C


def GPCO(N, M, d=2, balanced=False, norm_cost_matrix=False, plot=True):
    """Generate weighted point clouds with outliers in dimension d >= 2."""
    if not all(isinstance(n, (int, np.integer)) and n > 0 for n in (N, M)):
        raise ValueError("N and M must be positive integers.")
    if d < 2:
        raise ValueError("d must be at least 2.")
    mu = np.random.uniform(0, 100, N)
    nu = np.random.uniform(0, 100, M)
    mu /= mu.sum()
    nu /= nu.sum()
    if not balanced:
        nu *= 1.5
    N1 = N // 4
    N2 = N - N1
    x1 = np.random.uniform(2, 6, (N1, d))
    x2 = np.zeros((N2, d))
    x2[:, 0] = np.random.uniform(-8, -3, N2)
    x2[:, 1] = np.random.uniform(-2, 2, N2)
    x = np.vstack((x1, x2))
    M1 = M // 3
    M2 = M // 2
    M3 = M - M1 - M2
    y1 = np.random.uniform(6, 16, (M1, d))
    y2 = np.zeros((M2, d))
    y2[:, 0] = np.random.uniform(-6, -3, M2)
    y2[:, 1] = np.random.uniform(4, 10, M2)
    y3 = np.random.uniform(30, 35, (M3, d))
    y = np.vstack((y1, y2, y3))
    C = 0.5 * np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)
    if norm_cost_matrix:
        C_min, C_max = C.min(), C.max()
        if C_max > C_min:
            C = C / (C_max - C_min)
    if plot:
        if d == 2:
            plt.figure(figsize=(8, 6))
            plt.scatter(x[:, 0], x[:, 1], s=20, c="blue")
            plt.scatter(y[:, 0], y[:, 1], s=20, c="red")
            plt.grid(True)
            plt.show()

        elif d == 3:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(x[:, 0], x[:, 1], x[:, 2], c="blue", marker="o")
            ax.scatter(y[:, 0], y[:, 1], y[:, 2], c="red", marker="o")
            ax.grid(True)
            plt.show()
    return mu, nu, C, x, y


def LO(N, M):
    """Return the row-sum and column-sum operator for a row-major plan."""
    rows = np.kron(np.eye(N), np.ones(M))
    cols = np.kron(np.ones(N), np.eye(M))
    return np.vstack((rows, cols))


def KL_cp(xi, marginals, tau=1.0):
    """Return tau * KL(xi | marginals)."""
    return tau * cp.sum(cp.kl_div(xi, marginals))


def SN_cp(xi, marginals, tau=1.0):
    """Return tau * ||xi - marginals||_2^2."""
    return tau * cp.sum_squares(xi - marginals)


def LT_KL_cp(xi, marginals, tau=1.0):
    """Return F*(-xi) for F = tau * KL(. | marginals)."""
    return tau * cp.sum(cp.multiply(marginals, cp.exp(-xi / tau) - 1))


def LT_SN_cp(xi, marginals, tau=1.0):
    """Return F*(-xi) for F = tau * ||. - marginals||_2^2."""
    return -cp.sum(cp.multiply(xi, marginals)) + cp.sum_squares(xi) / (4 * tau)


def OT(mu, nu, C, *, solver="CLARABEL", tol=1e-11, return_info=False):
    """Compute discrete balanced optimal transport."""
    mu, nu, C = np.asarray(mu, dtype=float), np.asarray(nu, dtype=float), np.asarray(C, dtype=float)
    if (
        mu.ndim != 1
        or nu.ndim != 1
        or C.shape != (mu.size, nu.size)
        or min(mu.size, nu.size) == 0
        or not all(np.all(np.isfinite(a)) for a in (mu, nu, C))
        or np.any(mu < 0)
        or np.any(nu < 0)
    ):
        raise ValueError(
            "Expected finite data of shapes (N,), (M,), (N,M) and nonnegative weights."
        )
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite.")
    if not np.isclose(mu.sum(), nu.sum(), rtol=1e-12, atol=1e-12):
        raise ValueError("Balanced OT requires equal total masses.")
    gamma = cp.Variable(C.shape, nonneg=True)
    constraints = [cp.sum(gamma, axis=1) == mu, cp.sum(gamma, axis=0) == nu]
    problem = cp.Problem(cp.Minimize(cp.sum(cp.multiply(C, gamma))), constraints)
    value = problem.solve(
        solver=solver,
        **(
            {"tol_gap_abs": tol, "tol_gap_rel": tol, "tol_feas": tol}
            if solver == "CLARABEL"
            else {}
        ),
    )
    if (
        problem.status != cp.OPTIMAL
        or gamma.value is None
        or not np.isfinite(value)
        or not np.all(np.isfinite(gamma.value))
    ):
        raise RuntimeError(f"Balanced OT solve failed: {problem.status}.")
    plan = np.asarray(gamma.value)
    info = {
        "gamma": plan,
        "xi": -np.concatenate([constraint.dual_value for constraint in constraints]),
        "primal_value": float(value),
        "status": problem.status,
        "primal_error_bound": np.nan,
        "dual_error_bound": np.nan,
    }
    return (
        (plan.reshape(-1), float(value), info) if return_info else (plan.reshape(-1), float(value))
    )


def Dual_UOT(mu, nu, C, tau=1.0, lt_divergence=LT_KL_cp, *, tol=1e-11, return_plan=False):
    """Return xi, the UOT value and optionally a flat primal optimizer."""
    N, M = len(mu), len(nu)
    q = np.concatenate((mu, nu)).astype(float)
    C = np.asarray(C, dtype=float)
    if C.shape != (N, M) or q.shape != (N + M,) or min(N, M) == 0:
        raise ValueError("Expected shapes (N,), (M,) and (N, M).")
    if (
        np.any(q < 0)
        or tau <= 0
        or tol <= 0
        or not np.isfinite(np.r_[q, C.ravel(), tau, tol]).all()
    ):
        raise ValueError("Use finite data, nonnegative weights and positive tau and tol.")
    if lt_divergence is LT_KL_cp and np.any(q == 0):
        raise ValueError("Remove zero-weight atoms before solving the KL dual.")
    c, A = C.ravel(), LO(N, M)
    xi = cp.Variable(N + M)
    functional = lt_divergence(xi, q, tau)
    constraint = A.T @ xi <= c
    if lt_divergence in (LT_KL_cp, LT_SN_cp):
        # The SN dual is quadratic. For KL, use constrained Newton steps.
        model = functional
        x = np.r_[C.min(axis=1), C.min(axis=0)] / 2
        for _ in range(60):
            if lt_divergence is LT_KL_cp:
                # Tighten the potentials, then build the local quadratic model.
                x[:N] = np.min(C - x[N:], axis=1)
                x[N:] = np.min(C - x[:N, None], axis=0)
                w = q * np.exp(-x / tau)
                h = np.maximum(w, tol) / tau
                model = 0.5 * (h @ cp.square(xi)) - (w + h * x) @ xi
            prob = cp.Problem(cp.Minimize(model), [constraint])
            prob.solve(solver="DAQP", primal_tol=tol, dual_tol=tol, iter_limit=10000)
            if prob.status != cp.OPTIMAL:
                raise RuntimeError(f"Dual UOT failed ({prob.status}).")
            if lt_divergence is LT_SN_cp:
                break
            change = np.max(np.abs(xi.value - x), where=w > tol, initial=0)
            x = xi.value.copy()
            err = np.max(np.abs(A @ constraint.dual_value - q * np.exp(-x / tau)))
            if err <= tol and change <= tol:
                break
        else:
            raise RuntimeError("KL iterations did not converge.")
    else:
        prob = cp.Problem(cp.Minimize(functional), [constraint])
        prob.solve(solver="CLARABEL", tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
        if prob.status != cp.OPTIMAL:
            raise RuntimeError(f"Dual UOT failed ({prob.status}).")
    # The multipliers are a primal plan. Evaluate the original dual objective.
    gamma = np.maximum(constraint.dual_value, 0)
    slack = c - A.T @ xi.value
    if slack.min() < -tol or abs(slack @ gamma) > tol * (1 + gamma.sum()):
        raise RuntimeError("Dual feasibility or complementarity check failed.")
    result = (xi.value, -float(functional.value))
    return (*result, gamma) if return_plan else result


def solve_UOT(mu, nu, C, tau=1.0, tol=1e-11, lt_divergence=LT_KL_cp):
    """Compute the entropy-selected optimal transport plan."""
    N, M = len(mu), len(nu)
    A = LO(N, M)
    c = np.asarray(C).ravel()
    # Solve the dual problem
    xi, value, gamma = Dual_UOT(mu, nu, C, tau, lt_divergence, tol=tol, return_plan=True)
    # Optimal marginals and contact set
    m = A @ gamma
    contact = c - A.T @ xi <= tol
    B = A[:, contact]
    k = B.shape[1]
    # Fixed marginals determine a unique plan when B has full column rank.
    if k == 0 or (k < N + M and np.linalg.matrix_rank(B) == k):
        return gamma, value
    # Entropy selection
    z = cp.Variable(k, nonneg=True)
    functional = cp.sum(cp.kl_div(z, np.ones(k)))
    constraints = [B @ z == m]
    prob = cp.Problem(cp.Minimize(functional), constraints)
    prob.solve(solver="CLARABEL", tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(f"Entropy selection failed (tau={tau}, status={prob.status}).")
    # Recover the transport plan
    plan = np.zeros(N * M)
    plan[contact] = z.value
    return plan, value


UOT = solve_UOT


def Dual_EUOT(mu, nu, C, eps, tau=1.0, penalty="KL", xi0=None, tol=1e-11, max_iter=100):
    """Return potentials, dual value and plan for H(P) = sum P * (log P - 1)."""
    if penalty not in ("KL", "SN"):
        raise ValueError("Choose KL or SN.")
    if not np.isscalar(eps) or not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive scalar.")
    if not np.isfinite(tau) or tau <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tau and tol must be finite and positive.")
    N, M = len(mu), len(nu)
    q = np.concatenate((mu, nu)).astype(np.longdouble)
    C = np.asarray(C, dtype=np.longdouble)
    eps = np.longdouble(eps)
    tau = np.longdouble(tau)
    if q.shape != (N + M,) or C.shape != (N, M) or min(N, M) == 0:
        raise ValueError("Expected arrays of shapes (N,), (M,) and (N, M).")
    if np.any(q < 0) or not np.isfinite(q).all() or not np.isfinite(C).all():
        raise ValueError("Use finite data and nonnegative weights.")
    if penalty == "KL" and np.any(q == 0):
        raise ValueError("Remove zero-weight atoms for KL.")
    if xi0 is not None and np.shape(xi0) != (N + M,):
        raise ValueError("xi0 must have length N + M.")
    # Initialize potentials
    x = np.zeros_like(q) if xi0 is None else np.array(xi0, dtype=np.longdouble, copy=True)
    # One Sinkhorn iteration in log-domain
    if penalty == "KL":
        rho = tau / (tau + eps)
        x[:N] = rho * eps * (np.log(q[:N]) - logsumexp((x[N:] - C) / eps, axis=1))
        x[N:] = rho * eps * (np.log(q[N:]) - logsumexp((x[:N, None] - C) / eps, axis=0))
    # Recenter potentials
    base = x.copy()
    u, v = base[:N, None], base[N:]
    offset = u + v - C
    delta = np.zeros_like(base)
    # Evaluate gradient and transport plan

    def state(delta):
        xi = base + delta
        gamma = np.exp((offset + delta[:N, None] + delta[N:]) / eps)
        s = np.concatenate((gamma.sum(axis=1), gamma.sum(axis=0)))
        if penalty == "KL":
            a = q * np.exp(-xi / tau)
        else:
            a = q - xi / (2 * tau)
        gradient = s - a
        return gradient, gamma, s, a

    # Newton iterations
    for _ in range(max_iter):
        g, gamma, s, a = state(delta)
        # Stopping criterion
        if penalty == "KL":
            err = tau * np.max(np.abs(np.log(s / a)))
        else:
            err = 2 * tau * np.max(np.abs(g))
        if err <= tol:
            break
        # Compute Hessian
        h = a / tau if penalty == "KL" else 1 / (2 * tau)
        H = np.diag(s / eps + h)
        H[:N, N:] = gamma / eps
        H[N:, :N] = gamma.T / eps
        # Diagonal preconditioning
        scale = np.diag(H).copy()
        direction = np.linalg.solve((H / scale[:, None]).astype(float), (-g / scale).astype(float))
        # Backtracking
        step = 1.0
        norm = np.max(np.abs(g))
        for _ in range(50):
            candidate = delta + step * direction
            new_gradient = state(candidate)[0]
            if np.max(np.abs(new_gradient)) < max((1 - 1e-4 * step) * norm, tol / 100):
                delta = candidate
                break
            step *= 0.5
        else:
            raise RuntimeError("Newton step failed.")

    else:
        raise RuntimeError("Newton did not converge.")
    # Recover optimal potentials
    xi = base + delta
    # Compute dual value
    if penalty == "KL":
        Fstar = tau * np.sum(q * np.expm1(-xi / tau))
    else:
        Fstar = np.sum(xi**2) / (4 * tau) - q @ xi
    dual_value = -Fstar - eps * gamma.sum()
    return xi, dual_value, gamma


def solve_EUOT(mu, nu, C, eps, tau=1.0, penalty="KL", *, xi0=None, tol=1e-11):
    """Return the flattened plan and its primal cost for H(P) = sum P * (log P - 1)."""
    _, _, plan = Dual_EUOT(mu, nu, C, eps, tau, penalty, xi0=xi0, tol=tol)
    q = np.concatenate((mu, nu)).astype(np.longdouble)
    m = np.concatenate((plan.sum(axis=1), plan.sum(axis=0)))
    if penalty == "KL":
        pos = m > 0
        marginal_cost = np.sum(m[pos] * np.log(m[pos] / q[pos])) + np.sum(q - m)
    else:
        marginal_cost = np.sum((m - q) ** 2)
    positive = plan[plan > 0]
    entropy = np.sum(positive * (np.log(positive) - 1))
    value = np.sum(C * plan) + tau * marginal_cost + eps * entropy
    return plan.ravel(), value


def plot_primal_traj(
    mu, nu, C, list_tau, list_eps, divergence="KL", *, tol=1e-11, return_info=False, n_fit=50
):
    """Fit the primal error over the n_fit smallest eps with finite positive errors."""
    penalty = getattr(divergence, "__name__", divergence).removeprefix("LT_").removesuffix("_cp")
    if penalty not in ("KL", "SN"):
        raise ValueError("Choose KL or SN.")
    conjugate = LT_KL_cp if penalty == "KL" else LT_SN_cp
    eps = np.unique(np.asarray(list_eps, dtype=float))[::-1]
    taus = tuple(list_tau)
    if not taus or eps.size < 2 or not np.all((0 < eps) & (eps < 1)):
        raise ValueError("Use a nonempty list_tau and at least two distinct eps in (0, 1).")
    if not isinstance(n_fit, (int, np.integer)) or n_fit < 2:
        raise ValueError("n_fit must be at least 2.")
    fig, axes = plt.subplots(
        1, len(taus), figsize=(5 * len(taus), 5), sharex=True, sharey=True, squeeze=False
    )
    results = {}
    for ax, tau in zip(axes.ravel(), taus):
        gamma_star, value = solve_UOT(mu, nu, C, tau, tol=tol, lt_divergence=conjugate)
        xi, plans, diagnostics = None, [], []
        errors = np.empty_like(eps)
        for i, e in enumerate(tqdm(eps, desc=f"tau={tau}")):
            xi, _, gamma = Dual_EUOT(mu, nu, C, e, tau, penalty, xi0=xi, tol=tol, max_iter=100)
            plan = gamma.ravel()
            errors[i] = np.linalg.norm(plan - gamma_star)
            if return_info:
                plans.append(plan)
                diagnostics.append({"gamma": gamma, "xi": xi})
        valid = np.isfinite(errors) & (errors > 0)
        x, y = eps[valid][-n_fit:], errors[valid][-n_fit:]
        slope = np.polyfit(np.log(x), np.log(y), 1)[0] if x.size >= 2 else np.nan
        ax.loglog(
            eps, np.where(valid, errors, np.nan), label=r"$\|\gamma(\varepsilon)-\bar{\gamma}\|$"
        )
        if x.size:
            # Offset the guides so that all three curves remain visible.
            scale = y[-1] / x[-1]
            ax.loglog(eps, 2 * scale * eps, "--", label=r"$O(\varepsilon)$")
            ax.loglog(
                eps,
                0.5 * scale * eps * np.log(eps) / np.log(x[-1]),
                ":",
                label=r"$O(\varepsilon\log(1/\varepsilon))$",
            )
            ax.legend(loc="lower right", fontsize=9)
        else:
            ax.text(0.5, 0.5, "No positive errors", transform=ax.transAxes, ha="center")
        if np.isfinite(slope):
            ax.text(0.05, 0.95, rf"slope $\approx {slope:.2f}$", transform=ax.transAxes, va="top")

        if return_info:
            results[float(tau)] = {
                "eps": eps,
                "errors": errors,
                "slope": slope,
                "eps_fit": x,
                "plans": plans,
                "gamma_star": gamma_star,
                "diagnostics": diagnostics,
                "reference": {"gamma0": gamma_star, "primal_value": value},
                "problem": (np.copy(mu), np.copy(nu), np.copy(C), penalty),
            }
        ax.set(title=rf"$\tau={tau}$", xlabel=r"$\varepsilon$")
        ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    plt.show()
    return (fig, axes, results) if return_info else (fig, axes)


def plot_slope_primal(
    mu,
    nu,
    C,
    list_tau,
    list_eps,
    divergence="KL",
    *,
    tol=1e-11,
    return_info=False,
    primal_results=None,
):
    """Plot local log-log slopes of the primal error, optionally reusing primal_results."""
    penalty = getattr(divergence, "__name__", divergence).removeprefix("LT_").removesuffix("_cp")
    if penalty not in ("KL", "SN"):
        raise ValueError("Choose KL or SN.")
    conjugate = LT_KL_cp if penalty == "KL" else LT_SN_cp
    eps = np.unique(np.asarray(list_eps, dtype=float))[::-1]
    taus = tuple(list_tau)
    if not taus or eps.size < 2 or not np.all((0 < eps) & (eps < 1)):
        raise ValueError("Use a nonempty list_tau and at least two distinct eps in (0, 1).")
    fig, axes = plt.subplots(
        1, len(taus), figsize=(5 * len(taus), 5), sharex=True, sharey=True, squeeze=False
    )
    results = {}
    for ax, tau in zip(axes.ravel(), taus):
        if primal_results is not None:
            if float(tau) not in primal_results:
                raise ValueError(f"No primal results for tau={tau}.")
            prev = primal_results[float(tau)]
            a, b, cost, kind = prev["problem"]
            if (
                kind != penalty
                or not np.array_equal(prev["eps"], eps)
                or not np.array_equal(a, mu)
                or not np.array_equal(b, nu)
                or not np.array_equal(cost, C)
            ):
                raise ValueError("primal_results must match the data, penalty and epsilon grid.")
            errors = np.asarray(prev["errors"])
        else:
            gamma_star, _ = solve_UOT(mu, nu, C, tau, tol=tol, lt_divergence=conjugate)
            xi, errors = None, np.empty_like(eps)
            for i, e in enumerate(tqdm(eps, desc=f"tau={tau}")):
                xi, _, gamma = Dual_EUOT(mu, nu, C, e, tau, penalty, xi0=xi, tol=tol)
                errors[i] = np.linalg.norm(gamma.ravel() - gamma_star.ravel())
        # Differentiate only within consecutive runs of positive, finite errors.
        slope = np.full_like(eps, np.nan)
        valid = np.flatnonzero(np.isfinite(errors) & (errors > 0))
        for idx in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
            if idx.size >= 2:
                slope[idx] = np.gradient(np.log(errors[idx]), np.log(eps[idx]))
        slope_log = 1 - 1 / np.log(1 / eps)
        slope_linear = np.ones_like(eps)
        ax.semilogx(eps, slope, color="tab:blue", label="Local primal slope")
        ax.semilogx(eps, slope_log, "--", color="tab:orange", label=r"$1-1/\log(1/\varepsilon)$")
        ax.semilogx(eps, slope_linear, ":", color="tab:red", label=r"$1$")
        ax.legend(fontsize=9)
        ax.set(title=rf"$\tau={tau}$", xlabel=r"$\varepsilon$")
        ax.grid(True, which="major", alpha=0.3)
        if return_info:
            results[float(tau)] = {
                "eps": eps,
                "errors": errors,
                "slope": slope,
                "slope_log": slope_log,
                "slope_linear": slope_linear,
            }
    fig.tight_layout()
    plt.show()
    return (fig, axes, results) if return_info else (fig, axes)


def plot_dual_traj(
    mu,
    nu,
    C,
    list_tau,
    list_eps,
    lt_divergence="KL",
    *,
    tol=1e-11,
    return_info=False,
    n_fit=50,
    primal_results=None,
):
    """Fit the dual error over the n_fit smallest eps with finite positive errors."""
    penalty = (
        getattr(lt_divergence, "__name__", lt_divergence).removeprefix("LT_").removesuffix("_cp")
    )
    if penalty not in ("KL", "SN"):
        raise ValueError("Choose KL or SN.")
    conjugate = LT_KL_cp if penalty == "KL" else LT_SN_cp
    eps = np.unique(np.asarray(list_eps, dtype=float))[::-1]
    taus = tuple(list_tau)
    if not taus or eps.size < 2 or not np.all((0 < eps) & (eps < 1)):
        raise ValueError("Use a nonempty list_tau and at least two distinct eps in (0, 1).")
    if not isinstance(n_fit, (int, np.integer)) or n_fit < 2:
        raise ValueError("n_fit must be at least 2.")
    fig, axes = plt.subplots(
        1, len(taus), figsize=(5 * len(taus), 5), sharex=True, sharey=True, squeeze=False
    )
    results = {}
    for ax, tau in zip(axes.ravel(), taus):
        if primal_results is not None:
            if float(tau) not in primal_results:
                raise ValueError(f"No primal results for tau={tau}.")
            prev = primal_results[float(tau)]
            a, b, cost, kind = prev["problem"]
            if (
                kind != penalty
                or not np.array_equal(prev["eps"], eps)
                or not np.array_equal(a, mu)
                or not np.array_equal(b, nu)
                or not np.array_equal(cost, C)
            ):
                raise ValueError("primal_results must match the data, penalty and epsilon grid.")
            diagnostics = prev["diagnostics"]
            potentials = [info["xi"] for info in diagnostics]
        else:
            xi, potentials, diagnostics = None, [], []
            for e in tqdm(eps, desc=f"tau={tau}"):
                xi, _, gamma = Dual_EUOT(mu, nu, C, e, tau, penalty, xi0=xi, tol=tol)
                potentials.append(xi)
                if return_info:
                    diagnostics.append({"gamma": gamma, "xi": xi})
        xi_star, value = Dual_UOT(mu, nu, C, tau, lt_divergence=conjugate, tol=tol)
        errors = np.array([np.linalg.norm(xi - xi_star) for xi in potentials], dtype=float)
        valid = np.isfinite(errors) & (errors > 0)
        x, y = eps[valid][-n_fit:], errors[valid][-n_fit:]
        slope = np.polyfit(np.log(x), np.log(y), 1)[0] if x.size >= 2 else np.nan
        ax.loglog(eps, np.where(valid, errors, np.nan), label=r"$\|\xi(\varepsilon)-\bar{\xi}\|$")
        if x.size:
            # Offset the guides so that all three curves remain visible.
            scale = y[-1] / x[-1]
            ax.loglog(eps, 2 * scale * eps, "--", label=r"$O(\varepsilon)$")
            ax.loglog(
                eps,
                0.5 * scale * eps * np.log(eps) / np.log(x[-1]),
                ":",
                label=r"$O(\varepsilon\log(1/\varepsilon))$",
            )
            ax.legend(loc="lower right", fontsize=9)
        else:
            ax.text(0.5, 0.5, "No positive errors", transform=ax.transAxes, ha="center")
        if np.isfinite(slope):
            ax.text(0.05, 0.95, rf"slope $\approx {slope:.2f}$", transform=ax.transAxes, va="top")
        if return_info:
            results[float(tau)] = {
                "eps": eps,
                "errors": errors,
                "slope": slope,
                "eps_fit": x,
                "potentials": potentials,
                "xi_star": xi_star,
                "diagnostics": diagnostics,
                "reference": {"xi": xi_star, "dual_value": value},
            }
        ax.set(title=rf"$\tau={tau}$", xlabel=r"$\varepsilon$")
        ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    plt.show()
    return (fig, axes, results) if return_info else (fig, axes)
