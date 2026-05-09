#!/usr/bin/env python3
"""
Palier 5 — Détection du trou.

Fonction principale :
    detect(image) -> (u, v, a) | None

    u, v : centroïde du trou en pixels
    a    : surface du contour en pixels²
    None : aucune détection fiable

Pipeline :
    1. Masque HSV de la plaque bleue (dilaté pour englober le trou)
    2. Seuillage fixe sur le canal V pour isoler les pixels sombres dans cette zone
    3. Morphologie (érosion + dilatation) pour supprimer le bruit
    4. Sélection du plus grand contour suffisamment circulaire
    5. Moments d'ordre 0/1 pour centroïde et aire
"""

import math

import cv2
import numpy as np

# Plage HSV de la plaque bleue (H en [0,179] pour OpenCV)
_BLUE_LOW  = np.array([ 90,  50,  30])
_BLUE_HIGH = np.array([130, 255, 255])

# Kernel morphologique 5×5 pour érosion/dilatation
_KERNEL   = np.ones((5, 5), np.uint8)

# Filtres de qualité sur le contour retenu
_MIN_AREA = 200.0   # aire minimale en pixels² (élimine le bruit résiduel)
_MIN_CIRC = 0.5     # circularité minimale : 4π·A/P² (cercle parfait = 1.0)


def _circularity(contour):
    """Calcule la circularité d'un contour : 4π·A/P²."""
    a = cv2.contourArea(contour)
    p = cv2.arcLength(contour, True)
    return (4 * math.pi * a / (p * p)) if p > 0 else 0


def detect(image):
    """
    Détecte le trou dans l'image et retourne (u, v, a) ou None.

    Paramètres
    ----------
    image : np.ndarray  image BGR (format OpenCV)

    Retour
    ------
    (u, v, a) : centroïde en pixels + aire en pixels²
    None      : aucun contour valide détecté
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 1. Masque de la plaque bleue, dilaté pour englober le trou
    #    (le trou lui-même n'est pas bleu, il faut élargir la zone de recherche)
    blue = cv2.inRange(hsv, _BLUE_LOW, _BLUE_HIGH)
    blue = cv2.dilate(blue, np.ones((30, 30), np.uint8))

    # 2. Pixels sombres dans la zone bleue élargie
    #    (seuil fixe sur V : en dessous de 60 = sombre = trou)
    v_ch = cv2.split(hsv)[2]
    _, dark = cv2.threshold(v_ch, 60, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.bitwise_and(dark, blue)

    # 3. Morphologie : érosion pour supprimer les petits artefacts,
    #    puis dilatation pour reconstituer la forme du trou
    mask = cv2.erode(mask,  _KERNEL, iterations=1)
    mask = cv2.dilate(mask, _KERNEL, iterations=1)

    # 4. Contours circulaires au-dessus du seuil d'aire
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours
                  if cv2.contourArea(c) >= _MIN_AREA
                  and _circularity(c) >= _MIN_CIRC]
    if not candidates:
        return None

    # On retient le plus grand contour circulaire (= le trou)
    best = max(candidates, key=cv2.contourArea)

    # 5. Moments → centroïde (u, v) et aire (a)
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None

    u = M["m10"] / M["m00"]   # coordonnée colonne (axe horizontal)
    v = M["m01"] / M["m00"]   # coordonnée ligne   (axe vertical)
    a = M["m00"]               # aire = moment d'ordre 0
    return (u, v, a)


# ── Validation offline ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import glob
    import os
    import sys

    # Remonte 3 niveaux depuis scripts/ pour atteindre la racine du workspace
    trou_dir = os.path.join(os.path.dirname(__file__),
                            "..", "..", "..", "data", "trou")
    trou_dir = os.path.abspath(trou_dir)

    images = sorted(glob.glob(os.path.join(trou_dir, "img_t_*.jpg")))
    if not images:
        print(f"[ERREUR] Aucune image dans {trou_dir}")
        sys.exit(1)

    print(f"{len(images)} images. Touche pour avancer, Q/Échap pour quitter (3s auto).")

    ok = 0
    for path in images:
        img    = cv2.imread(path)
        result = detect(img)

        out = img.copy()
        if result is not None:
            u, v, a = result
            ok += 1
            pu, pv = int(round(u)), int(round(v))
            r = int(round(math.sqrt(a / math.pi)))
            cv2.circle(out, (pu, pv), r,  (0, 255, 0), 2)     # cercle vert = contour estimé
            cv2.drawMarker(out, (pu, pv), (0, 0, 255),
                           cv2.MARKER_CROSS, 10, 2)             # croix rouge = centroïde
            label = f"u={pu}  v={pv}  r={r}"
        else:
            label = "NON DETECTE"

        name = os.path.basename(path)
        cv2.putText(out, f"{name}  {label}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Detection trou", out)

        # Avance auto après 3 s ou sur pression de touche
        t0 = cv2.getTickCount()
        while True:
            key = cv2.waitKey(50)
            if key != -1:
                if key in (ord('q'), ord('Q'), 27):
                    cv2.destroyAllWindows()
                    print(f"\nDétecté : {ok}/{len(images)} images")
                    sys.exit(0)
                break
            if (cv2.getTickCount() - t0) / cv2.getTickFrequency() >= 3.0:
                break

    cv2.destroyAllWindows()
    print(f"\nDétecté : {ok}/{len(images)} images")
