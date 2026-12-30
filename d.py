import numpy as np

T_REF = 298.16  # K


def nitrate_salting_strength(h_a, pu4_a=0.0, pu3_a=0.0,
                             han_a=0.0, hydrazine_a=0.0, s_a=0.0):
    return (
        h_a
        + 4.0 * pu4_a
        + 3.0 * pu3_a
        + 1.0 * han_a
        + 1.0 * hydrazine_a
        + s_a
    )


def _K_base(n_a):
    return 3.7 * n_a**1.57 + 1.4 * n_a**3.9 + 0.011 * n_a**7.3


def K_Pu3(n_a, F):
    # F dependence is already inside this correlation; do not apply f_F.
    return 0.04 * n_a**1.8 + 0.000156 * F * n_a**7


def K_H(n_a):
    return 0.135 * n_a**0.82 + 0.0052 * n_a**3.44


def tbp_conc_factor(F):
    return 4.0 * F**(-0.17) - 3.0


def temp_factor_H(dT):
    T = T_REF + dT
    tau = 1.0 / T - 1.0 / T_REF
    return np.exp(340.0 * tau)


def temp_factor_Pu(dT):
    T = T_REF + dT
    delta = 1000.0 / T - 1000.0 / T_REF
    return np.exp(-0.2 * delta)


def solve_distribution_coefficients(h_a, F, dT=0.0,
                                    pu4_a=0.0, pu3_a=0.0,
                                    han_a=0.0, hydrazine_a=0.0,
                                    s_a=0.0, T_total=None):
    if (h_a < 0 or pu4_a < 0 or pu3_a < 0
            or han_a < 0 or hydrazine_a < 0 or s_a < 0):
        raise ValueError("Aqueous concentrations cannot be negative.")
    if not 0 < F <= 1:
        raise ValueError("TBP volume fraction F must be in the range (0, 1].")
    if T_REF + dT <= 0:
        raise ValueError("The absolute temperature must be above zero kelvin.")

    if T_total is None:
        T_total = 3.6538 * F
    elif T_total <= 0:
        raise ValueError("Total TBP concentration must be positive.")

    n_a = nitrate_salting_strength(
        h_a, pu4_a=pu4_a, pu3_a=pu3_a,
        han_a=han_a, hydrazine_a=hydrazine_a, s_a=s_a,
    )

    KH0 = K_H(n_a)
    KPu0 = _K_base(n_a) * (
        0.20 + 0.55 * F**1.25 + 0.0074 * n_a**2
    )
    KPu3_0 = K_Pu3(n_a, F)

    f_F = tbp_conc_factor(F)
    fT_Pu = temp_factor_Pu(dT)
    fT_H = temp_factor_H(dT)

    KPu = KPu0 * f_F * fT_Pu
    KPu3 = KPu3_0 * fT_Pu
    KH = KH0 * f_F * fT_H

    # TBP balance: Pu(IV) 2, Pu(III) 3, HNO3 1 (1:1) + 2 (1:2)
    c3 = 3.0 * pu3_a * KPu3
    c2 = 2.0 * pu4_a * KPu + 2.0 * h_a * KH
    c1 = 1.0 + h_a * KH

    coeffs = [c3, c2, c1, -T_total]
    while len(coeffs) > 1 and coeffs[0] == 0:
        coeffs = coeffs[1:]
    roots = np.roots(coeffs)
    real_pos = [
        r.real for r in roots
        if abs(r.imag) < 1e-12 * max(1.0, abs(r.real)) and r.real > 0
    ]
    if not real_pos:
        raise RuntimeError(
            "No positive real root for free TBP concentration; "
            "check inputs (h_a, F, T_total, concentrations)."
        )
    tbp_free = min(real_pos)

    tbp_bound_pu4 = 2.0 * pu4_a * KPu * tbp_free**2
    tbp_bound_pu3 = 3.0 * pu3_a * KPu3 * tbp_free**3
    tbp_bound_h = h_a * KH * (tbp_free + 2.0 * tbp_free**2)

    D_Pu = KPu * tbp_free**2
    D_Pu3 = KPu3 * tbp_free**3
    D_H = KH * (tbp_free + tbp_free**2)

    tbp_bound = tbp_bound_pu4 + tbp_bound_pu3 + tbp_bound_h

    return {
        "D_Pu": D_Pu,
        "D_Pu3": D_Pu3,
        "D_H": D_H,
        "TBP_free": tbp_free,
        "TBP_bound": tbp_bound,
        "TBP_bound_Pu": tbp_bound_pu4,
        "TBP_bound_Pu3": tbp_bound_pu3,
        "TBP_bound_H": tbp_bound_h,
        "TBP_loading_fraction": tbp_bound / T_total,
        "n_a": n_a,
        "K_Pu_star": KPu0,
        "K_Pu": KPu,
        "K_Pu3_star": KPu3_0,
        "K_Pu3": KPu3,
        "K_H": KH,
        "TBP_total": T_total,
    }