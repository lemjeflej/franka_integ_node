"""
Palier 5 — Détection du trou par vision.

Fonction principale
───────────────────
    detect(image) -> (u, v, a) | None

    u, v : centroïde du trou en pixels (coordonnées image)
    a    : surface du contour en pixels²  (utilisée pour estimer Z)
    None : aucune détection fiable (trou absent, obstrué ou trop proche)

Pipeline de traitement
──────────────────────
L'image provient de la caméra RealSense montée sur l'outil du robot.
Le trou est un cercle sombre (perçage noir) au centre d'une plaque bleue.

  Étape 1 — Masque de la plaque bleue (espace HSV)
    L'espace HSV (Teinte-Saturation-Valeur) est plus robuste aux variations
    d'éclairage que BGR pour segmenter une couleur.  On isole les pixels
    dont la teinte H ∈ [90°, 130°] (bleu cyan), la saturation suffisante
    (S ≥ 50) et la valeur non nulle (V ≥ 30).
    Le masque est ensuite dilaté (30×30) pour englober le trou, qui est
    adjacent à la plaque et serait sinon en dehors du masque bleu.

  Étape 2 — Isolation des pixels sombres dans cette zone
    Dans l'espace HSV, le canal V (Valeur) mesure la luminosité.
    Un seuillage V < 60 isole les pixels sombres = le trou.
    On restreint ensuite ce masque à la zone bleue élargie de l'étape 1.

  Étape 3 — Morphologie (érosion + dilatation)
    L'érosion supprime les petits artefacts (bruit de 1-2 pixels).
    La dilatation re-remplit les trous morphologiques dans la détection.
    Ensemble (ouverture morphologique), elles lissent le contour du trou.

  Étape 4 — Sélection du meilleur contour circulaire
    On cherche parmi tous les contours détectés celui qui est :
      · suffisamment grand  : aire ≥ _MIN_AREA  (élimine le bruit résiduel)
      · suffisamment rond   : circularité ≥ _MIN_CIRC
    Si plusieurs candidats, on retient le plus grand (le trou réel).

  Étape 5 — Calcul du centroïde et de l'aire par les moments d'image
    Les moments d'ordre 0 et 1 d'un contour binaire donnent :
      m00 = aire totale (en pixels²)
      u = m10 / m00,  v = m01 / m00  (centroïde)
    Cette formule est plus précise que la boîte englobante ou le cercle
    minimal car elle exploite la forme complète du contour.

Utilisation en servoing visuel
───────────────────────────────
  detect() est appelé à chaque frame par integ_visual_servoing_node.py.
  Les valeurs (u, v) sont comparées aux consignes (u*, v*) pour calculer
  l'erreur visuelle, et 'a' est utilisée pour estimer la profondeur Z.
"""

import math

import cv2
import numpy as np

# ── Plage HSV de la plaque bleue ──────────────────────────────────────────────
# OpenCV encode H ∈ [0, 179] (la moitié de 360°).
# Bleu → H ∈ [90, 130]  soit [180°, 260°] en notation standard.
# S ≥ 50 : on rejette les gris et les couleurs très désaturées.
# V ≥ 30 : on rejette le noir total (ombres profondes, non bleu).
_BLUE_LOW  = np.array([ 90,  50,  30])
_BLUE_HIGH = np.array([130, 255, 255])

# Kernel carré 5×5 pour les opérations morphologiques (érosion/dilatation).
# Une taille plus grande lisserait trop et ferait fusionner des contours proches.
_KERNEL = np.ones((5, 5), np.uint8)

# ── Seuils de qualité du contour ──────────────────────────────────────────────
_MIN_AREA = 200.0   # px² — élimine les artefacts de bruit (< ~16×16 px)
_MIN_CIRC = 0.5     # sans unité — cercle parfait = 1.0, carré ≈ 0.785


def _circularity(contour):
    """
    Circularité d'un contour : C = 4π·A / P²

    Vaut 1.0 pour un cercle parfait, moins pour toute autre forme.
    Un trou légèrement elliptique (angle de vue) donne typiquement C ≈ 0.7–0.9.
    On rejette C < 0.5 pour éliminer les rectangles et les artefacts allongés.
    """
    a = cv2.contourArea(contour)
    p = cv2.arcLength(contour, True)
    return (4 * math.pi * a / (p * p)) if p > 0 else 0


def detect(image):
    """
    Détecte le trou dans l'image et retourne (u, v, a) ou None.

    Paramètres
    ----------
    image : np.ndarray  image BGR (format OpenCV, ex. issue de CvBridge)

    Retour
    ------
    (u, v, a) : float — centroïde (pixels) et aire (pixels²)
    None      : aucun contour valide trouvé (trou absent ou obstrué)
    """
    # Conversion BGR → HSV pour la segmentation couleur
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Étape 1 — Masque de la plaque bleue, dilaté pour inclure le trou adjacent
    blue = cv2.inRange(hsv, _BLUE_LOW, _BLUE_HIGH)
    blue = cv2.dilate(blue, np.ones((30, 30), np.uint8))
    # Le kernel 30×30 est volontairement large : le trou peut être à plusieurs
    # dizaines de pixels du bord de la plaque selon la pose du robot.

    # Étape 2 — Pixels sombres (V < 60) limités à la zone bleue élargie
    v_ch = cv2.split(hsv)[2]                          # canal V seul
    _, dark = cv2.threshold(v_ch, 60, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.bitwise_and(dark, blue)                # intersection

    # Étape 3 — Morphologie : supprime bruit, reconstitue la forme circulaire
    mask = cv2.erode(mask,  _KERNEL, iterations=1)
    mask = cv2.dilate(mask, _KERNEL, iterations=1)

    # Étape 4 — Recherche des contours et filtrage
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    candidates = [c for c in contours
                  if cv2.contourArea(c) >= _MIN_AREA
                  and _circularity(c) >= _MIN_CIRC]
    if not candidates:
        return None   # aucun trou trouvé

    # On prend le plus grand candidat valide (le vrai trou domine en surface)
    best = max(candidates, key=cv2.contourArea)

    # Étape 5 — Moments d'image → centroïde (u, v) et aire (a)
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None   # contour dégénéré (ne devrait pas arriver après les filtres)

    u = M["m10"] / M["m00"]   # centroïde horizontal
    v = M["m01"] / M["m00"]   # centroïde vertical
    a = M["m00"]               # aire = moment d'ordre 0
    return (u, v, a)


# ── Validation offline ────────────────────────────────────────────────────────
# Ce bloc s'exécute uniquement si on lance le fichier directement :
#   python3 offline/hole-recog/hole_detection.py
#
# Il pré-traite toutes les images du dataset data/trou/ et ouvre un diaporama
# navigable pour inspecter visuellement les détections.
# Raccourcis : ← ou A pour reculer, → ou D pour avancer, Q/Échap pour quitter.

if __name__ == "__main__":
    import glob
    import os
    import sys

    trou_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "trou")
    trou_dir = os.path.abspath(trou_dir)

    paths = sorted(glob.glob(os.path.join(trou_dir, "img_t_*.jpg")))
    if not paths:
        print(f"[ERREUR] Aucune image dans {trou_dir}")
        sys.exit(1)

    # Pré-traitement de toutes les images avant d'ouvrir le diaporama.
    # Avantage : la navigation est instantanée (pas de recalcul à chaque frame).
    print(f"Chargement de {len(paths)} images...", end="", flush=True)

    slides = []
    for path in paths:
        img    = cv2.imread(path)
        result = detect(img)
        out    = img.copy()
        if result is not None:
            u, v, a = result
            pu, pv  = int(round(u)), int(round(v))
            # r = rayon équivalent d'un cercle de même aire, pour l'affichage
            r       = int(round(math.sqrt(a / math.pi)))
            cv2.circle(out, (pu, pv), r, (0, 255, 0), 2)          # cercle vert
            cv2.drawMarker(out, (pu, pv), (0, 0, 255),             # croix rouge
                           cv2.MARKER_CROSS, 10, 2)
            label = f"u={pu}  v={pv}  r={r}  a={int(a)}"
        else:
            label = "NON DETECTE"
        slides.append((os.path.basename(path), out, result is not None, label))

    ok = sum(1 for _, _, det, _ in slides if det)
    print(f" OK — détecté : {ok}/{len(slides)}")
    print("← → (ou A/D) pour naviguer, Q/Échap pour quitter.")

    # ── Boucle diaporama ──────────────────────────────────────────────────────
    WIN = "Détection trou"
    cv2.namedWindow(WIN)
    idx = 0
    n   = len(slides)
    while True:
        name, out, det, label = slides[idx]
        disp  = out.copy()
        # Jaune = détecté, Rouge = non détecté (cohérent avec les marqueurs)
        color = (0, 255, 255) if det else (0, 0, 255)
        cv2.putText(disp, f"[{idx+1}/{n}]  {name}  {label}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(disp, f"Detecte: {ok}/{n}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow(WIN, disp)
        key = cv2.waitKey(0)
        if key in (ord('q'), ord('Q'), 27):
            break
        if key in (81, ord('a'), ord('A')):
            idx = (idx - 1) % n
        else:
            idx = (idx + 1) % n

    cv2.destroyAllWindows()
    print(f"\nDétecté : {ok}/{n} images")
