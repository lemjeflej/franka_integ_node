"""
Validation de la chaîne de calibration complète (paliers 3 + 4).

Principe :
  On définit un cube à une position connue dans {B} (repère base du robot).
  On projette ses 8 sommets sur une image sauvegardée (palier 2) avec la
  pose robot du moment où la photo a été prise.
  Si le cube dessiné est géométriquement cohérent avec la scène,
  K (palier 3) et ᴼT_C (palier 4) sont corrects.

Prérequis :
  - src/peg_servoing/config/camera_intrinsics.yaml  (palier 3)
  - src/peg_servoing/config/hand_eye.yaml           (palier 4)
  - data/mire/cart_poses.csv + img_NNN.jpg          (palier 2)

Coordonnées monde utiles :
  - Robot base {B} : spawné à world (0, 0, 0.733)
  - Table surface  : Z ≈ 0.0  dans {B}
  - Cible (trou)   : (0.45, 0.0, 0.467) dans {B}
"""

import glob
import os
import sys

import cv2
import numpy as np
import yaml

# Cube défini dans {B} (repère base du robot)
CUBE_CENTER = np.array([0.45, 0.0, -0.021])  # (X, Y, Z) en mètres
#   Position réelle du target : world z=0.7119 − base world z=0.733 → {B} z=−0.021
CUBE_SIDE   = 0.1       # arête du cube en mètres

# ── Chemins ──────────────────────────────────────────────────────────────────

_here    = os.path.dirname(os.path.abspath(__file__))
_ws_root = os.path.abspath(os.path.join(_here, ".."))

PATH_INTRINSICS = os.path.join(_ws_root, "src", "peg_servoing", "config", "camera_intrinsics.yaml")
PATH_HAND_EYE   = os.path.join(_ws_root, "src", "peg_servoing", "config", "hand_eye.yaml")
PATH_POSES_CSV  = os.path.join(_ws_root, "data", "mire", "cart_poses.csv")
PATH_MIRE_DIR   = os.path.join(_ws_root, "data", "mire")
PATH_OUT        = os.path.join(_ws_root, "data", "cube_projection.jpg")

# ── Chargement des données ────────────────────────────────────────────────────

def _load_yaml(path, label):
    if not os.path.exists(path):
        print(f"[ERREUR] {label} introuvable : {path}")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f)

def load_intrinsics():
    d = _load_yaml(PATH_INTRINSICS, "camera_intrinsics.yaml")
    K = np.array([
        [d["fx"],    0,  d["cx"]],
        [   0,  d["fy"], d["cy"]],
        [   0,     0,       1  ],
    ], dtype=float)
    return K

def load_hand_eye():
    d = _load_yaml(PATH_HAND_EYE, "hand_eye.yaml")
    # attendu : liste 4×4 ou clé 'matrix'
    if "matrix" in d:
        return np.array(d["matrix"], dtype=float)
    return np.array(d, dtype=float)

def load_robot_pose(index):
    """Charge ᴮT_O (row i) depuis cart_poses.csv."""
    if not os.path.exists(PATH_POSES_CSV):
        print(f"[ERREUR] cart_poses.csv introuvable : {PATH_POSES_CSV}")
        sys.exit(1)
    import csv
    with open(PATH_POSES_CSV, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if int(row[0]) == index:
                vals = list(map(float, row[1:]))  # 16 floats row-major
                return np.array(vals).reshape(4, 4)
    print(f"[ERREUR] index {index} non trouvé dans cart_poses.csv")
    sys.exit(1)

def load_image(index):
    path = os.path.join(PATH_MIRE_DIR, f"img_{index:03d}.jpg")
    if not os.path.exists(path):
        print(f"[ERREUR] image introuvable : {path}")
        sys.exit(1)
    return cv2.imread(path)

# ── Géométrie du cube ─────────────────────────────────────────────────────────

def cube_vertices(center, side):
    """8 sommets du cube en coordonnées homogènes dans {B}."""
    a = side / 2.0
    cx, cy, cz = center
    offsets = [
        (-1, -1, -1), ( 1, -1, -1), ( 1,  1, -1), (-1,  1, -1),  # face basse
        (-1, -1,  1), ( 1, -1,  1), ( 1,  1,  1), (-1,  1,  1),  # face haute
    ]
    return [np.array([cx + dx*a, cy + dy*a, cz + dz*a, 1.0]) for dx, dy, dz in offsets]

# 12 arêtes : indices dans la liste de sommets
CUBE_EDGES = [
    (0,1),(1,2),(2,3),(3,0),   # face basse
    (4,5),(5,6),(6,7),(7,4),   # face haute
    (0,4),(1,5),(2,6),(3,7),   # arêtes verticales
]

# ── Projection ────────────────────────────────────────────────────────────────

def project_point(P_B, T_CB, K):
    """
    Projette un point homogène P_B de {B} vers les pixels.
    T_CB = ᶜT_B  (4×4)
    Retourne (u, v) ou None si le point est derrière la caméra.
    """
    P_C = T_CB @ P_B          # coordonnées dans {C}
    Z   = P_C[2]
    if Z <= 0:
        return None
    u = K[0, 0] * P_C[0] / Z + K[0, 2]
    v = K[1, 1] * P_C[1] / Z + K[1, 2]
    return (int(round(u)), int(round(v)))

def point_in_image(pt, h, w):
    if pt is None:
        return False
    u, v = pt
    return 0 <= u < w and 0 <= v < h

# ── Dessin ────────────────────────────────────────────────────────────────────

def draw_cube(img, projected, edges):
    h, w = img.shape[:2]
    for i, pt in enumerate(projected):
        if point_in_image(pt, h, w):
            cv2.circle(img, pt, 5, (0, 0, 255), -1)        # sommet rouge
            cv2.putText(img, str(i), (pt[0]+6, pt[1]-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)

    for i, j in edges:
        pi, pj = projected[i], projected[j]
        if point_in_image(pi, h, w) and point_in_image(pj, h, w):
            cv2.line(img, pi, pj, (0, 200, 0), 2)           # arête verte

    return img

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    K     = load_intrinsics()
    O_T_C = load_hand_eye()

    images = sorted(glob.glob(os.path.join(PATH_MIRE_DIR, "img_*.jpg")))
    if not images:
        print(f"[ERREUR] Aucune image trouvée dans {PATH_MIRE_DIR}")
        sys.exit(1)

    print(f"{len(images)} images trouvées. Touche / clic / 5s pour avancer, Q pour quitter.")

    advance = [False]

    def on_mouse(event, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            advance[0] = True

    cv2.namedWindow("Projection cube")
    cv2.setMouseCallback("Projection cube", on_mouse)

    for path in images:
        name = os.path.basename(path)                          # img_003.jpg
        idx  = int(name.replace("img_", "").replace(".jpg", ""))

        B_T_O = load_robot_pose(idx)
        img   = load_image(idx)

        B_T_C = B_T_O @ O_T_C
        T_CB  = np.linalg.inv(B_T_C)

        vertices_B = cube_vertices(CUBE_CENTER, CUBE_SIDE)
        projected  = [project_point(v, T_CB, K) for v in vertices_B]

        h, w    = img.shape[:2]
        visible = sum(1 for p in projected if point_in_image(p, h, w))
        print(f"img_{idx:03d} — {visible}/8 sommets visibles")

        img_out = draw_cube(img.copy(), projected, CUBE_EDGES)
        cv2.putText(img_out, f"img_{idx:03d}  ({visible}/8)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imwrite(PATH_OUT, img_out)
        cv2.imshow("Projection cube", img_out)

        advance[0] = False
        t0 = cv2.getTickCount()
        while True:
            key = cv2.waitKey(50)
            if key != -1:
                if key in (ord('q'), ord('Q'), 27):   # Q ou Échap → quitter
                    cv2.destroyAllWindows()
                    return
                break                                  # toute autre touche → suivante
            if advance[0]:
                break
            elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
            if elapsed >= 5.0:
                break

    cv2.destroyAllWindows()
    print("Fin du défilement.")


if __name__ == "__main__":
    main()
