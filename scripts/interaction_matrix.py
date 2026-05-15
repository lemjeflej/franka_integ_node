#!/usr/bin/env python3
"""
Matrice d'interaction L_s pour l'IBVS (translations seulement).
Features : s = [u, v, a]  —  centroïde (px) + surface (px²)

─── Rappel théorique ────────────────────────────────────────────────────────────

En IBVS, la loi de commande est :  v_c = -L_s⁻¹ · Λ · e
  où  e = s - s*  est l'erreur sur les primitives visuelles,
      v_c = [Tx, Ty, Tz]ᵀ est la vitesse de la caméra (ici translations seulement),
      L_s est la matrice d'interaction (jacobien visuel) :  ṡ = L_s · v_c

─── Dérivation de L_s ───────────────────────────────────────────────────────────

  Point 3-D P = (X, Y, Z) exprimé dans le repère caméra.
  L'objet est fixe → le mouvement de la caméra crée une vitesse apparente de P :
      Ẋ = -Tx,  Ẏ = -Ty,  Ż = -Tz

  Coordonnées normalisées (projection perspective) :  x = X/Z,  y = Y/Z
  Leur dérivée temporelle (règle du quotient) :
      ẋ = (Ẋ·Z - X·Ż) / Z² = -Tx/Z + x·Tz/Z
      ẏ =                     -Ty/Z + y·Tz/Z

  Pixels :  u = fx·x + cx,  v = fy·y + cy  →  u̇ = fx·ẋ,  v̇ = fy·ẏ
      u̇ = -fx·Tx/Z + fx·x·Tz/Z
      v̇ = -fy·Ty/Z + fy·y·Tz/Z

  Aire :  a ∝ 1/Z²  ⟹  ȧ/a = -2·Ż/Z = 2·Tz/Z  ⟹  ȧ = 2·a·Tz/Z

  En matriciel :  [u̇, v̇, ȧ]ᵀ = L_s · [Tx, Ty, Tz]ᵀ

    L_s = [[-fx/Z,    0,   fx·x/Z],   ← ligne u : sensible à Tx et Tz
           [   0,  -fy/Z,  fy·y/Z],   ← ligne v : sensible à Ty et Tz
           [   0,     0,   2·a/Z ]]   ← ligne a : sensible à Tz seulement

  Remarque : la 3ᵉ colonne (terme en Tz) ne sert pas en phase ALIGN_XY
  où l'on impose Tz = 0.  Elle est conservée ici pour la complétude.
"""

import numpy as np

# Profondeur minimale clampée : évite la singularité de L_s quand Z → 0
# (en dessous de 3 cm la commande serait instable de toute façon)
_Z_MIN = 0.03   # m


def compute_Ls(x, y, a, Z, fx, fy):
    """
    Construit et retourne la matrice d'interaction L_s (3×3).

    Paramètres
    ----------
    x, y : coordonnées normalisées du centroïde  (x = (u-cx)/fx)
    a    : surface du contour détecté (px²)
    Z    : profondeur estimée de la cible (m)
    fx, fy : distances focales en pixels

    Retour
    ------
    L_s : np.ndarray (3, 3)  telle que  ṡ = L_s · [Tx, Ty, Tz]ᵀ
    """
    Z = max(float(Z), _Z_MIN)   # sécurité : clamp avant toute division

    # Chaque ligne correspond à la dérivée d'une feature (u, v, a)
    # par rapport aux vitesses de translation (Tx, Ty, Tz).
    return np.array([
        [-fx / Z,    0.0,   fx * x / Z],   # ∂u/∂[Tx,Ty,Tz]
        [   0.0,  -fy / Z,  fy * y / Z],   # ∂v/∂[Tx,Ty,Tz]
        [   0.0,     0.0,  2.0 * a / Z],   # ∂a/∂[Tx,Ty,Tz]
    ])


def estimate_Z(a, a_star, Z_star):
    """
    Estime la profondeur Z à partir du ratio des surfaces détectées.

    Principe : pour un objet plan perpendiculaire à l'axe optique,
    la surface projetée varie en 1/Z²  (loi des carreaux inverses).

    Donc :  a / a* = (Z* / Z)²
    ⟹      Z = Z* · sqrt(a* / a)

    Paramètres
    ----------
    a      : surface mesurée à l'instant courant (px²)
    a_star : surface de référence mesurée à la profondeur Z_star (px²)
    Z_star : profondeur de référence calibrée (m)

    Retour
    ------
    Z estimée (m), toujours ≥ Z_MIN implicite (via clamp dans compute_Ls)
    """
    if a <= 0:
        # Pas de détection valide : on retourne Z* comme valeur par défaut
        return float(Z_star)

    # Clamp du ratio pour éviter sqrt(0) ou sqrt(∞)
    ratio = max(float(a_star) / float(a), 1e-4)
    return float(Z_star) * np.sqrt(ratio)
