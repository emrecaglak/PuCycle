import numpy as np
import matplotlib.pyplot as plt
from d import solve_distribution_coefficients


# ---------------------------------------------------------------------------
# Component metadata
# Order: [HNO3, Pu(IV), Pu(III), HAN, Hydrazine]
# ---------------------------------------------------------------------------
COMPONENT_NAMES = ("HNO3", "Pu(IV)", "Pu(III)", "HAN", "Hydrazine")
N_COMP = len(COMPONENT_NAMES)

# Distribution-coefficient source per component. None -> D = 0 (non-extractable).
D_KEYS = ("D_H", "D_Pu", "D_Pu3", None, None)

# Per-component convergence scale floor.
SCALE_FLOOR = np.array([1e-8, 1e-8, 1e-8, 1e-6, 1e-6])

# Used only to hand T_total to d.solve_distribution_coefficients.
TBP_MOLARITY_PER_FRACTION = 3.6538

# Redox stoichiometry: Pu(IV) reduced per molecule of reductant consumed.
#   HAN:       2 Pu(IV) + NH3OH+  -> 2 Pu(III) + ...
#   Hydrazine: 4 Pu(IV) + N2H5+   -> 4 Pu(III) + ...
PU4_PER_HAN = 2.0
PU4_PER_HYDRAZINE = 4.0


def _redox_sink(h_in, pu4_in, pu3_in, han_in, hyd_in, flow):
    """
    Stoichiometric-limited redox sink for one stage, in MOLAR FLOW (mol/h),
    evaluated at the AQUEOUS INLET composition to the stage.

    Assumptions (explicit):
      - Pu(IV) + reductant -> Pu(III), instantaneous, stoichiometrically
        limited by the lesser of available Pu(IV) and reducing capacity.
      - HAN reduces 2 mol Pu(IV) per mol HAN; hydrazine reduces 4 mol
        Pu(IV) per mol hydrazine.
      - When Pu(IV) is limiting, the two reductants share the reduction
        PROPORTIONALLY to their available capacities (Option A).
      - Protons released by the reduction are NOT credited to HNO3 (h_a);
        d_h is returned as 0 (deliberate simplification pending a
        free-acidity model).

    Returns (d_h, d_pu4, d_pu3, d_han, d_hyd) in mol/h. These are
    SUBTRACTED from the stage material balance; Pu(III) production is
    returned as a positive number and negated by the caller.
    """
    pu4_cap_han = PU4_PER_HAN * han_in
    pu4_cap_hyd = PU4_PER_HYDRAZINE * hyd_in
    total_capacity = pu4_cap_han + pu4_cap_hyd

    if total_capacity <= 0.0 or pu4_in <= 0.0 or flow <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Reaction extent is capped by the INLET Pu(IV) available, not the
    # outlet residual. This is the stoichiometric ceiling at the stage.
    pu4_cap = min(total_capacity, pu4_in)

    frac_han = pu4_cap_han / total_capacity
    frac_hyd = pu4_cap_hyd / total_capacity

    d_pu4 = flow * pu4_cap
    d_pu3 = flow * pu4_cap
    d_han = flow * pu4_cap * frac_han / PU4_PER_HAN
    d_hyd = flow * pu4_cap * frac_hyd / PU4_PER_HYDRAZINE
    d_h = 0.0
    return d_h, d_pu4, d_pu3, d_han, d_hyd


def _stage_D(stage_aqueous, tbp_fraction, temperature_offset):
    """
    Per-stage distribution coefficients and nitrate salting strength.

    stage_aqueous columns: [HNO3, Pu(IV), Pu(III), HAN, Hydrazine]

    Returns
    -------
    D_arr : ndarray, shape (n_stages, 5)
        Columns: D_H, D_Pu, D_Pu3, 0, 0.
    na_arr : ndarray, shape (n_stages,)
        Nitrate salting strength from d.py.
    """
    tbp_total = TBP_MOLARITY_PER_FRACTION * tbp_fraction
    out = np.zeros_like(stage_aqueous)
    na = np.empty(stage_aqueous.shape[0])
    for i, row in enumerate(stage_aqueous):
        c = solve_distribution_coefficients(
            h_a=float(row[0]),
            pu4_a=float(row[1]),
            pu3_a=float(row[2]),
            han_a=float(row[3]),
            hydrazine_a=float(row[4]),
            F=tbp_fraction,
            dT=temperature_offset,
            T_total=tbp_total,
        )
        out[i, 0] = c["D_H"]
        out[i, 1] = c["D_Pu"]
        out[i, 2] = c["D_Pu3"]
        out[i, 3] = 0.0
        out[i, 4] = 0.0
        na[i] = c["n_a"]
    return out, na


def _analytic_fixed_D_cascade(x_feed, y_org_feed, D, F, E, N):
    """Analytic seed for fixed D. For D=0 components this gives x = x_feed."""
    x = np.zeros((N, x_feed.size))
    for c in range(x_feed.size):
        S = E * D[c] / F
        if abs(S - 1.0) < 1e-8:
            denom = F + E * D[c] / N
            A = (x_feed[c] * (F * N - E * D[c] * (N - 1)) / N
                 + E * y_org_feed[c]) / denom
            B = (x_feed[c] - A) / N
            for i in range(N):
                x[i, c] = A + B * i
        else:
            S_N = S ** N
            S_Nm1 = S ** (N - 1)
            denom_B = (F + E * D[c] * S_Nm1 - (F + E * D[c]) * S_N)
            if abs(denom_B) < 1e-12:
                x[:, c] = x_feed[c]
                continue
            B = E * (y_org_feed[c] - D[c] * x_feed[c]) / denom_B
            A = x_feed[c] - S_N * B
            for i in range(N):
                x[i, c] = A + B * S ** i
    return x


def solve_section(
    F_aq, x_feed, E_org, y_org_feed, N,
    tbp_fraction, temperature_offset,
    x_guess=None, max_iter=100,
    redox=False,
):
    x_feed = np.asarray(x_feed, float)
    y_org_feed = np.asarray(y_org_feed, float)
    N = int(N)
    scale = np.maximum(np.maximum(x_feed, y_org_feed), SCALE_FLOOR)
    aqueous_stage_flows = np.full(N, F_aq)

    def _redox_term(xs, x_feed_arr, aqueous_flow, N_stages):
        """
        Per-stage redox sink (mol/h) at the AQUEOUS INLET composition.

        The aqueous inlet to stage i is:
          - the feed, for the bottom stage (i = N-1)
          - the aqueous leaving the stage above (i+1), for i < N-1
        This is the composition the reductant actually sees on entry,
        before any reaction in the stage.

        Returns array of shape (N_stages, 5): SUBTRACTED from the balance
        (Pu(III) production is a negative entry).
        """
        sink = np.zeros_like(xs)
        if not redox:
            return sink
        inlet_x = np.empty_like(xs)
        inlet_x[-1] = x_feed_arr
        if N_stages > 1:
            inlet_x[:-1] = xs[1:]

        for i in range(N_stages):
            h_in   = inlet_x[i, 0]
            pu4_in = inlet_x[i, 1]
            pu3_in = inlet_x[i, 2]
            han_in = inlet_x[i, 3]
            hyd_in = inlet_x[i, 4]
            d_h, d_pu4, d_pu3, d_han, d_hyd = _redox_sink(
                h_in, pu4_in, pu3_in, han_in, hyd_in, aqueous_flow[i],
            )
            sink[i, 0] = d_h
            sink[i, 1] = d_pu4
            sink[i, 2] = -d_pu3
            sink[i, 3] = d_han
            sink[i, 4] = d_hyd
        return sink

    def _evaluate(x_stages):
        D, _ = _stage_D(x_stages, tbp_fraction, temperature_offset)
        y = D * x_stages
        y_full = np.vstack((y_org_feed[None, :], y))

        aqueous_inlet_rates = np.empty_like(x_stages)
        aqueous_inlet_rates[-1] = F_aq * x_feed
        if N > 1:
            aqueous_inlet_rates[:-1] = aqueous_stage_flows[1:, None] * x_stages[1:]

        bal = (
            aqueous_inlet_rates
            - aqueous_stage_flows[:, None] * x_stages
            - E_org * (y_full[1:] - y_full[:-1])
        )
        bal -= _redox_term(x_stages, x_feed, aqueous_stage_flows, N)
        return (bal / scale).ravel(), D

    D_seed, _ = _stage_D(x_feed[None, :], tbp_fraction, temperature_offset)
    D_seed = D_seed[0]
    x_seed = _analytic_fixed_D_cascade(
        x_feed, y_org_feed, D_seed, F_aq, E_org, N
    )
    unknown = (x_guess if x_guess is not None else x_seed).ravel().astype(float)
    unknown = np.maximum(unknown, 0.0)

    def _fixed_point_refine(u, max_fp=400, tol=1e-9):
        u = u.copy()
        for _fp in range(max_fp):
            xs = u.reshape(N, x_feed.size)
            D, _ = _stage_D(xs, tbp_fraction, temperature_offset)
            y = D * xs
            y_full = np.vstack((y_org_feed[None, :], y))
            sink = _redox_term(xs, x_feed, aqueous_stage_flows, N)
            new = np.empty_like(xs)
            for c in range(x_feed.size):
                aq_in = np.empty(N)
                aq_in[-1] = F_aq * x_feed[c]
                if N > 1:
                    aq_in[:-1] = aqueous_stage_flows[1:] * xs[1:, c]
                for stage in range(N):
                    num = aq_in[stage] + E_org * y_full[stage, c] - sink[stage, c]
                    den = aqueous_stage_flows[stage] + E_org * D[stage, c]
                    val = num / den if den > 0 else 0.0
                    new[stage, c] = max(val, 0.0)
            u_new = 0.5 * (u + new.ravel())
            r, _ = _evaluate(u_new.reshape(N, x_feed.size))
            if np.linalg.norm(r, np.inf) < tol:
                return u_new
            u = u_new
        return u

    for it in range(max_iter):
        x_stages = unknown.reshape(N, x_feed.size)
        res, D = _evaluate(x_stages)
        rnorm = np.linalg.norm(res, np.inf)
        if rnorm < 1e-10:
            break
        J = np.empty((res.size, unknown.size))
        for c in range(unknown.size):
            comp = c % x_feed.size
            step = 1e-7 * max(abs(unknown[c]), scale[comp])
            xp = unknown.copy(); xp[c] += step
            rp, _ = _evaluate(xp.reshape(N, x_feed.size))
            if unknown[c] >= step:
                xm = unknown.copy(); xm[c] -= step
                rm, _ = _evaluate(xm.reshape(N, x_feed.size))
                J[:, c] = (rp - rm) / (2 * step)
            else:
                J[:, c] = (rp - res) / step
        try:
            dx = np.linalg.solve(J, -res)
        except np.linalg.LinAlgError:
            unknown = _fixed_point_refine(unknown)
            continue
        dx_norm = np.linalg.norm(dx, np.inf)
        max_step = 10.0 * np.max(scale)
        if dx_norm > max_step:
            dx *= max_step / dx_norm
        accepted = False
        lam = 1.0
        for _ in range(30):
            trial = unknown + lam * dx
            if np.all(trial >= 0):
                rt, _ = _evaluate(trial.reshape(N, x_feed.size))
                rtn = np.linalg.norm(rt, np.inf)
                if rtn < rnorm:
                    unknown = trial
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            trial = _fixed_point_refine(unknown)
            rt, _ = _evaluate(trial.reshape(N, x_feed.size))
            rtn = np.linalg.norm(rt, np.inf)
            if rtn < rnorm:
                unknown = trial
                continue
            worst = int(np.argmax(np.abs(res)))
            stage = worst // x_feed.size + 1
            comp = worst % x_feed.size
            raise RuntimeError(
                f"Newton line search failed at iteration {it}. "
                f"Worst residual at stage {stage}, component "
                f"{COMPONENT_NAMES[comp]} = {res[worst]:.3e}."
            )
    else:
        trial = _fixed_point_refine(unknown)
        rt, _ = _evaluate(trial.reshape(N, x_feed.size))
        r_current, _ = _evaluate(unknown.reshape(N, x_feed.size))
        if np.linalg.norm(rt, np.inf) < np.linalg.norm(r_current, np.inf):
            unknown = trial
        else:
            raise RuntimeError(f"Newton did not converge in {max_iter} iterations.")

    x_stages = np.maximum(unknown.reshape(N, x_feed.size), 0.0)
    D, na = _stage_D(x_stages, tbp_fraction, temperature_offset)
    y_stages = D * x_stages

    return {
        "x": np.vstack((x_stages, x_feed[None, :])),
        "y": np.vstack((y_org_feed[None, :], y_stages)),
        "raffinate": x_stages[0].copy(),
        "extract": y_stages[-1].copy(),
        "D": D,
        "n_a": na,
        "aqueous_stage_flows": aqueous_stage_flows,
    }


def extraction_scrub_strip_cascade(
    F_ext, x_ext_feed, E_org, y_org_feed, N_ext,
    S_scrub, x_scrub_feed, N_scrub,
    S_strip, x_strip_feed, N_strip,
    tbp_fraction, temperature_offset,
    max_outer=200, outer_tol=1e-8,
):
    """Extraction + scrub + strip with scrub-raffinate recycle."""
    x_ext_feed = np.asarray(x_ext_feed, float)
    x_scrub_feed = np.asarray(x_scrub_feed, float)
    x_strip_feed = np.asarray(x_strip_feed, float)
    y_org_feed = np.asarray(y_org_feed, float)
    assert y_org_feed[3:].sum() == 0.0, \
        "HAN/Hydrazine cannot be fed organically (D=0)."
    recycle = np.zeros_like(x_ext_feed)
    scale = np.maximum(
        np.maximum(np.maximum(x_ext_feed, x_scrub_feed), y_org_feed),
        SCALE_FLOOR,
    )
    scale = np.maximum(scale, x_strip_feed)

    recycle_flow = S_scrub
    scrub_guess = None
    strip_guess = None

    def _run(scrub_guess_in=None, strip_guess_in=None):
        extraction_aqueous_flow = F_ext + recycle_flow
        x_ext_in = (
            F_ext * x_ext_feed + recycle_flow * recycle
        ) / extraction_aqueous_flow
        ext = solve_section(
            extraction_aqueous_flow, x_ext_in, E_org, y_org_feed, N_ext,
            tbp_fraction, temperature_offset,
            redox=False,
        )
        scr = solve_section(
            S_scrub, x_scrub_feed, E_org, ext["extract"], N_scrub,
            tbp_fraction, temperature_offset,
            x_guess=scrub_guess_in,
            redox=True,
        )
        stp = solve_section(
            S_strip, x_strip_feed, E_org, scr["extract"], N_strip,
            tbp_fraction, temperature_offset,
            x_guess=strip_guess_in,
            redox=True,
        )
        return ext, scr, stp

    recycle = x_ext_feed.copy()
    for outer in range(max_outer):
        ext, scr, stp = _run(
            scrub_guess_in=scrub_guess,
            strip_guess_in=strip_guess,
        )
        scrub_guess = scr["x"][:N_scrub].copy()
        strip_guess = stp["x"][:N_strip].copy()
        new_recycle = scr["raffinate"]
        delta = np.max(np.abs(new_recycle - recycle) / scale)
        if delta < outer_tol:
            recycle = new_recycle
            ext, scr, stp = _run(
                scrub_guess_in=scrub_guess,
                strip_guess_in=strip_guess,
            )
            final_recycle = scr["raffinate"]
            final_delta = np.max(np.abs(final_recycle - recycle) / scale)
            if final_delta < outer_tol:
                recycle = final_recycle
                break
            new_recycle = final_recycle
            delta = final_delta
        recycle = 0.5 * (recycle + new_recycle)
    else:
        raise RuntimeError("Recycle did not converge.")

    return {"extraction": ext, "scrub": scr, "strip": stp,
            "recycle": recycle, "recycle_flow": recycle_flow,
            "outer_iterations": outer + 1}


# ---------------------------------------------------------------------------
# Main
# Component order: [HNO3, Pu(IV), Pu(III), HAN, Hydrazine]
# 2x2 grid: Pu(IV), Pu(III) / n_a, parameters
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    N = 9    # extraction stages
    M = 3    # scrub stages
    P = 11   # strip stages

    F_aq = 0.4
    E_org = 2.0
    S_scrub = 0.8
    S_strip = 2.5

    # Component order: [HNO3, Pu(IV), Pu(III), HAN, Hydrazine]
    aqueous_feed       = np.array([5.50, 0.006, 0.0, 0.0,  0.0])
    scrub_aqueous_feed = np.array([3.00, 0.0,   0.0, 0.0,  0.0])
    strip_aqueous_feed = np.array([0.25, 0.0,   0.0, 0.3, 0.1])
    organic_feed       = np.array([0.0,  0.0,   0.0, 0.0,  0.0])

    tbp_fraction = 0.20
    temperature_c = 30.0
    temperature_offset = temperature_c + 273.15 - 298.16

    cascade = extraction_scrub_strip_cascade(
        F_ext=F_aq, x_ext_feed=aqueous_feed,
        E_org=E_org, y_org_feed=organic_feed, N_ext=N,
        S_scrub=S_scrub, x_scrub_feed=scrub_aqueous_feed, N_scrub=M,
        S_strip=S_strip, x_strip_feed=strip_aqueous_feed, N_strip=P,
        tbp_fraction=tbp_fraction, temperature_offset=temperature_offset,
        max_outer=200,
    )
    ext = cascade["extraction"]
    scr = cascade["scrub"]
    stp = cascade["strip"]

    stage_positions = np.arange(N + M + P)
    stage_labels = (
        [f"N{i}" for i in range(1, N + 1)]
        + [f"M{i}" for i in range(1, M + 1)]
        + [f"P{i}" for i in range(1, P + 1)]
    )
    sections = ((ext, N), (scr, M), (stp, P))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), constrained_layout=True)

    def _plot_component(ax, title, component, plot_organic=True, ytop=1e1):
        aqueous = np.concatenate([s["x"][:n, component] for s, n in sections])
        ax.plot(stage_positions, np.ma.masked_less_equal(aqueous, 0.0),
                color="black", linestyle="-", marker="^",
                markerfacecolor="none", markersize=8, label="aqueous")
        if plot_organic:
            organic = np.concatenate([s["y"][1:n + 1, component] for s, n in sections])
            ax.plot(stage_positions, np.ma.masked_less_equal(organic, 0.0),
                    color="black", linestyle="-.", marker="s",
                    markerfacecolor="none", markersize=8, label="organic")
        ax.set_title(title)
        ax.set_xlabel("Stage #")
        ax.set_ylabel("Moles per liter in phase")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-8, top=ytop)
        ax.set_xticks(stage_positions)
        ax.set_xticklabels(stage_labels, rotation=45, ha="right")
        ax.axvline(N - 0.5, color="0.5", linestyle=":", linewidth=1)
        ax.axvline(N + M - 0.5, color="0.5", linestyle=":", linewidth=1)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    _plot_component(axes[0, 0], "Pu(IV)", 1, ytop=1e1)
    _plot_component(axes[0, 1], "Pu(III)", 2, ytop=1e1)

    # Bottom-left: nitrate salting strength n_a
    na_ax = axes[1, 0]
    na = np.concatenate([s["n_a"] for s, _ in sections])
    na_ax.plot(stage_positions, na,
               color="black", linestyle="-", marker="o",
               markerfacecolor="none", markersize=8, label="n$_a$")
    na_ax.set_title("Nitrate salting strength n$_a$")
    na_ax.set_xlabel("Stage #")
    na_ax.set_ylabel("mol/L (nitrate)")
    na_ax.set_xticks(stage_positions)
    na_ax.set_xticklabels(stage_labels, rotation=45, ha="right")
    na_ax.axvline(N - 0.5, color="0.5", linestyle=":", linewidth=1)
    na_ax.axvline(N + M - 0.5, color="0.5", linestyle=":", linewidth=1)
    na_ax.grid(True, linestyle="--", alpha=0.5)
    na_ax.legend()

    # Bottom-right: parameter text
    param_ax = axes[1, 1]
    param_ax.axis("off")

    def _fmt_vec(v):
        return (f"HNO3={v[0]:<5g} Pu4={v[1]:<5g} Pu3={v[2]:<5g} "
                f"HAN={v[3]:<5g} Hyd={v[4]:<5g}")

    params_text = (
        "Stages\n"
        f"  Extraction (N) : {N}\n"
        f"  Scrub      (M) : {M}\n"
        f"  Strip      (P) : {P}\n"
        "\n"
        "Flow rates (L/h)\n"
        f"  Aqueous feed (F_aq)  : {F_aq}\n"
        f"  Organic      (E_org) : {E_org}\n"
        f"  Scrub        (S_scr) : {S_scrub}\n"
        f"  Strip        (S_str) : {S_strip}\n"
        "\n"
        "Initial concentrations (mol/L)\n"
        f"  Aqueous feed : {_fmt_vec(aqueous_feed)}\n"
        f"  Scrub feed   : {_fmt_vec(scrub_aqueous_feed)}\n"
        f"  Strip feed   : {_fmt_vec(strip_aqueous_feed)}\n"
        f"  Organic feed : {_fmt_vec(organic_feed)}\n"
        "\n"
        "Other\n"
        f"  TBP          : {tbp_fraction*100:.0f}% v/o\n"
        f"  Temperature  : {temperature_c} °C\n"
    )
    param_ax.text(0.02, 0.98, params_text,
                  ha="left", va="top", fontsize=9,
                  family="monospace", transform=param_ax.transAxes)

    plt.show()