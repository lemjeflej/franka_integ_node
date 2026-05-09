#!/usr/bin/env python3
"""
Matrice d'interaction L_s pour l'IBVS (translations seulement).

Features : s = [u, v, a]
    u, v : centroïde du trou en pixels
    a    : surface en pixels²

Vitesse caméra : ᶜv_C = [Tx, Ty, Tz] (m/s)

Loi de commande :
    ᶜv_C = -L_s⁻¹ · Λ · e    avec e = s - s*
"""

import numpy as np

_Z_MIN = 0.03   # profondeur minimale clampée (évite la singularité Z → 0)


def compute_Ls(x, y, a, Z, fx, fy):
    """
    Construit la matrice d'interaction 3×3 pour les features (u, v, a).

    Pour les coordonnées normalisées x = (u-cx)/fx, y = (v-cy)/fy,
    la matrice relie la vitesse caméra à la variation des features :
        ds/dt = L_s · ᶜv_C

    La ligne de l'aire utilise la relation dA/dt = 2·A/Z · Tz
    (l'aire en pixels² croît proportionnellement à la vitesse d'approche).

    Args:
        x, y : coordonnées image normalisées
        a    : surface du trou en pixels²
        Z    : profondeur estimée en mètres
        fx, fy : focales en pixels
    Returns:
        np.ndarray (3, 3)
    """
    Z = max(float(Z), _Z_MIN)   # clamp pour éviter la division par zéro
    return np.array([
        [-fx / Z,    0.0,   fx * x / Z],   # ligne u : dépend de Tx et Tz
        [   0.0,  -fy / Z,  fy * y / Z],   # ligne v : dépend de Ty et Tz
        [   0.0,     0.0,  +2.0 * a / Z],  # ligne a : dépend uniquement de Tz
    ])


def estimate_Z(a, a_star, Z_star):
    """
    Estime la profondeur courante depuis le ratio des surfaces.

    Relation : A ∝ 1/Z²  →  Z = Z* · sqrt(A*/A)

    Args:
        a      : surface courante détectée en pixels²
        a_star : surface cible (à la profondeur Z_star)
        Z_star : profondeur de référence en mètres
    Returns:
        float : profondeur estimée en mètres
    """
    if a <= 0:
        return float(Z_star)
    # clamp du ratio pour éviter sqrt d'une valeur trop petite
    return float(Z_star) * np.sqrt(max(float(a_star) / float(a), 1e-4))
