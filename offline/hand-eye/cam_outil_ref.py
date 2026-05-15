"""
Palier 4 — Validation avec les valeurs de référence des profs.

Utilise K_ref (constructeur) et O_TC_ref (profs) pour projeter les coins
via la chaîne robotique. Comparer les résultats avec cam_outil.py.
"""

import csv
import math
import os
import sys

import cv2
import numpy as np
import yaml

_here  = os.path.dirname(os.path.abspath(__file__))
_calib = os.path.join(_here, '..', 'calibration')
sys.path.insert(0, _calib)
from image import Image

IMGS_DIR = os.path.join(_calib, 'imgs')
CSV_PATH = os.path.join(IMGS_DIR, 'cart_poses.csv')
BTM_PATH = os.path.join(_here, 'BTM.yaml')

ROWS, COLS, SQ = 7, 7, 0.02
EXCLUDE = {'calib_0015.jpg'}   # pose robot incorrecte (BTO outlier confirmé)

# ── Valeurs de référence ──────────────────────────────────────────────────────
K_REF = np.array([[607.9,   0.0, 324.9],
                  [  0.0, 607.8, 245.8],
                  [  0.0,   0.0,   1.0]])

O_TC_REF = np.array([[-0.016,  0.999,  0.017,  0.045],
                     [-0.999, -0.016,  0.018,  0.029],
                     [ 0.018, -0.017,  0.999, -0.134],
                     [ 0.,     0.,     0.,     1.   ]])

# ── Chargement des données ────────────────────────────────────────────────────
robot_poses = {}
with open(CSV_PATH, newline='') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        name = os.path.basename(row[0].strip())
        vals = np.array([float(v) for v in row[1:]])
        robot_poses[name] = vals.reshape(4, 4).T

with open(BTM_PATH) as f:
    B_TM = np.array(yaml.safe_load(f)['matrix'])

im_list = sorted(f for f in os.listdir(IMGS_DIR) if f.endswith('.jpg'))
all_ims = [(f, Image(os.path.join(IMGS_DIR, f))) for f in im_list]
pairs   = [(n, im) for n, im in all_ims
           if im.im_pts is not None and n in robot_poses and n not in EXCLUDE]

print(f"K référence :\n{K_REF}\n")

# ── Coins de la mire dans {M} ────────────────────────────────────────────────
OBJ_M = np.array(
    [[(i + 1) * SQ, (7 - j) * SQ, 0.0] for i in range(ROWS) for j in range(COLS)],
    dtype=np.float32,
)

# ── Reprojection via la chaîne robotique (ref) ────────────────────────────────
print("Erreur de reprojection (K_ref + O_TC_ref) :")
print(f"  {'image':20s}  {'chaîne_ref (px)':>15s}")

errors, slideshow = [], []

for name, im in pairs:
    BTO = robot_poses[name]
    Rt  = np.linalg.inv(O_TC_REF) @ np.linalg.inv(BTO) @ B_TM

    ec_list, proj = [], []
    for k, pw in enumerate(OBJ_M):
        u_det, v_det = im.im_pts[k]
        p = K_REF @ (Rt[:3, :3] @ pw + Rt[:3, 3]); p /= p[2]
        ec_list.append(math.hypot(p[0] - u_det, p[1] - v_det))
        proj.append((int(p[0]), int(p[1])))

    ec = np.mean(ec_list)
    errors.append(ec)
    img = cv2.imread(os.path.join(IMGS_DIR, name))
    slideshow.append((name, img, im.im_pts, proj, ec))
    print(f"  {name:20s}  {ec:15.1f}")

print(f"\n  Moyenne chaîne_ref : {np.mean(errors):.1f} px")

# ── Diaporama ─────────────────────────────────────────────────────────────────
print()
print("Diaporama : ← → pour naviguer, Q/Échap pour quitter.")
print("  Jaune=coin0  Rouge=détectés  Vert=chaîne ref")
WIN = "Référence profs — Reprojection chaîne robotique"
cv2.namedWindow(WIN)
idx = 0
n   = len(slideshow)
while True:
    name, img_bgr, im_pts, proj, err = slideshow[idx]
    out = img_bgr.copy()
    for i, (u, v) in enumerate(im_pts):
        cv2.circle(out, (int(u), int(v)), 5,
                   (0, 255, 255) if i == 0 else (0, 0, 255), -1)
    for pu, pv in proj:
        cv2.drawMarker(out, (pu, pv), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
    cv2.putText(out, f"[{idx+1}/{n}]  {name}  erreur={err:.1f} px",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(out, "Jaune=coin0  Rouge=detectes  Vert=chaine_ref",
                (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)
    cv2.imshow(WIN, out)
    key = cv2.waitKey(0)
    if key in (ord('q'), ord('Q'), 27):
        break
    idx = (idx - 1) % n if key in (81, ord('a'), ord('A')) else (idx + 1) % n
cv2.destroyAllWindows()
