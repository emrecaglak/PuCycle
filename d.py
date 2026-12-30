import numpy as np

# ============================================================
# SEPHIS / Richardson correlation constants
# ============================================================
T_REF = 298.16  # K


def nitrate_salting_strength(h_a, pu4_a=0.0, pu3_a=0.0,
                             han_a=0.0, hydrazine_a=0.0, s_a=0.0):
    """
    Total aqueous nitrate 'salting strength' n_a (U(VI) removed).

    h_a        : HNO3 molarity (M)
    pu4_a      : Pu(IV) molarity (M)   -> 4 nitrates
    pu3_a      : Pu(III) molarity (M)  -> 3 nitrates
    han_a      : NH3OH+ (HAN) molarity (M) -> 1 nitrate (assumed)
    hydrazine_a: N2H5+ molarity (M)        -> 1 nitrate (assumed)
    s_a        : inextractable salt nitrate molarity (M)
    """
    return (
        h_a
        + 4.0 * pu4_a
        + 3.0 * pu3_a
        + 1.0 * han_a
        + 1.0 * hydrazine_a
        + s_a
    )


def _K_base(n_a):
    """
    Base pseudo-equilibrium correlation used to seed the Pu(IV) constant.

    NOTE: In the original 3-component model this was K_U(n_a), the
    Richardson U(VI) correlation. With U(VI) removed we keep the same
    numerical base so the Pu(IV) results remain comparable to the
    full model. Replace this with a genuine Pu(IV) correlation if you
    have one.
    """
    return 3.7 * n_a**1.57 + 1.4 * n_a**3.9 + 0.011 * n_a**7.3


def K_Pu3(n_a, F):
    """
    Pu(III) pseudo-equilibrium constant:
        K_Pu(III) = 0.04 * n_a**1.8 + 0.000156 * F * n_a**7

    NOTE: This empirical correlation already contains its own explicit
    F (TBP volume fraction) dependence in the second term. Do NOT apply
    the SEPHIS TBP concentration correction f_F = 4*F^-0.17 - 3 on top
    of this constant -- that would double-count the TBP effect. Only the
    temperature correction is applied downstream.
    """
    return 0.04 * n_a**1.8 + 0.000156 * F * n_a**7


def K_H(n_a):
    """Richardson correlation for HNO3 pseudo-equilibrium constant."""
    return 0.135 * n_a**0.82 + 0.0052 * n_a**3.44


def tbp_conc_factor(F):
    """SEPHIS TBP concentration correction: (4*F^-0.17 - 3)."""
    return 4.0 * F**(-0.17) - 3.0


def temp_factor_H(dT):
    """HNO3 temperature correction: exp(340*tau), tau = 1/T - 1/Tref."""
    T = T_REF + dT
    tau = 1.0 / T - 1.0 / T_REF
    return np.exp(340.0 * tau)


def temp_factor_Pu(dT):
    """
    Pu temperature correction (SEPHIS-Purex expression).
    Used for BOTH Pu(IV) and Pu(III), per model specification.
    """
    T = T_REF + dT
    delta = 1000.0 / T - 1000.0 / T_REF
    return np.exp(-0.2 * delta)


# ============================================================
# Coupled Pu(IV), Pu(III), and HNO3 distribution coefficients
# (U(VI) removed)
# ============================================================
def solve_distribution_coefficients(h_a, F, dT=0.0,
                                    pu4_a=0.0, pu3_a=0.0,
                                    han_a=0.0, hydrazine_a=0.0,
                                    s_a=0.0, T_total=None):
    """
    Solve the coupled Pu(IV), Pu(III), and HNO3 distribution coefficients.

    Stoichiometry (TBP per extracted molecule):
        Pu(IV) : Pu4+ + 4 NO3- + 2 TBP <-> Pu(NO3)4 . 2 TBP   -> 2 TBP
        Pu(III): Pu3+ + 3 NO3- + 3 TBP <-> Pu(NO3)3 . 3 TBP   -> 3 TBP
        HNO3   : 1:1 and 1:2 adducts                          -> 1 or 2 TBP

    Correlation handling:
        K_Pu  : K_Pu0(n_a, F) * f_F * fT_Pu      (f_F applies)
        K_Pu3 : K_Pu3(n_a, F) * fT_Pu            (F already inside; no f_F)
        K_H   : K_H(n_a) * f_F * fT_H            (f_F applies)

    The empirical Pu(III) constant K_Pu3(n_a, F) is unchanged; only the
    TBP exponent in D_Pu3 and in the TBP mass balance is 3, matching the
    Pu(NO3)3 . 3 TBP solvation stoichiometry.

    Parameters
    ----------
    h_a : float
        Aqueous HNO3 molarity (M).
    F : float
        TBP volume fraction (e.g., 0.15 for 15% TBP, 0.30 for 30%).
    dT : float
        Temperature offset from 25 C (K).
    pu4_a, pu3_a : float
        Pu(IV) and Pu(III) molarities (M).
    han_a, hydrazine_a : float
        NH3OH+ (HAN) and N2H5+ (hydrazine) molarities (M).
    s_a : float
        Inextractable salt nitrate molarity (M).
    T_total : float or None
        Total TBP molarity. If None, computed as T_total = 3.6538*F.

    Returns
    -------
    dict with keys: D_Pu, D_Pu3, D_H, TBP_free, n_a, K_Pu, K_Pu3, K_H, ...
    """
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

    # ---- Base pseudo-equilibrium constants at reference conditions ----
    KH0 = K_H(n_a)
    KPu0 = _K_base(n_a) * (
        0.20 + 0.55 * F**1.25 + 0.0074 * n_a**2
    )
    KPu3_0 = K_Pu3(n_a, F)          # unchanged empirical correlation (has F)

    # ---- TBP-concentration and temperature corrections ----
    f_F = tbp_conc_factor(F)
    fT_Pu = temp_factor_Pu(dT)      # same for Pu(IV) and Pu(III)
    fT_H = temp_factor_H(dT)

    # NOTE: K_Pu3 already contains F dependence -> NO f_F for Pu(III).
    KPu = KPu0 * f_F * fT_Pu
    KPu3 = KPu3_0 * fT_Pu           # temperature correction only
    KH = KH0 * f_F * fT_H

    # ---- TBP mass balance ----
    # Pu(IV) : 2 TBP per metal
    # Pu(III): 3 TBP per metal
    # HNO3   : 1 TBP (1:1) + 2 TBP (1:2)
    #
    # T_total = tbp_free
    #         + 2*pu4_a*KPu*tbp_free**2
    #         + 3*pu3_a*KPu3*tbp_free**3
    #         + h_a*KH*(tbp_free + 2*tbp_free**2)
    #
    # Group as a polynomial in tbp_free:
    #   c3*x**3 + c2*x**2 + c1*x - T_total = 0
    c3 = 3.0 * pu3_a * KPu3
    c2 = 2.0 * pu4_a * KPu + 2.0 * h_a * KH
    c1 = 1.0 + h_a * KH

    # Solve c3*x**3 + c2*x**2 + c1*x - T_total = 0 for the smallest
    # positive real root (physical free-TBP concentration).
    coeffs = [c3, c2, c1, -T_total]
    # Strip leading zeros so np.roots handles degenerate cases cleanly.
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

    # ---- Species bound to TBP ----
    tbp_bound_pu4 = 2.0 * pu4_a * KPu * tbp_free**2
    tbp_bound_pu3 = 3.0 * pu3_a * KPu3 * tbp_free**3
    tbp_bound_h = h_a * KH * (tbp_free + 2.0 * tbp_free**2)

    # ---- Distribution coefficients ----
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