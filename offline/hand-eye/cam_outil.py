"""
Palier 4 — Calibration main-œil (hand-eye).

Objectif
────────
Trouver la transformation ᴼT_C : pose de la caméra dans le repère de
l'effecteur (outil).  Cette matrice est fixe (la caméra est solidaire de
l'outil) et est utilisée ensuite par le servoing visuel pour convertir les
vitesses caméra en vitesses base.

Données d'entrée
────────────────
  data/mire/img_NNN.jpg      — photos de la mire à différentes poses
  data/mire/cart_poses.csv   — poses ᴮT_{O,i} correspondantes (column-major)
  offline/hand-eye/BTM.yaml  — pose ᴮT_M : mire dans le repère base
                               (mesurée une seule fois, indépendamment)

Méthode : moyennes sur n poses (Eq. 6 du sujet)
─────────────────────────────────────────────────
Pour chaque image i :

  ᶜT_{M,i}  — pose de la mire dans la caméra → solvePnP (OpenCV)
  ᴮT_{O,i}  — pose de l'effecteur dans la base → encodeurs (CSV)
  ᴮT_M      — pose de la mire dans la base → mesure directe (BTM.yaml)

  Eq. 6 :  ᴼT_{C,i} = (ᴮT_{O,i})⁻¹ · ᴮT_M · (ᶜT_{M,i})⁻¹

  Interprétation :  on parcourt la chaîne  O → B → M → C
    · (ᴮT_{O,i})⁻¹  :  de l'effecteur vers la base  (= ᴼT_{B,i})
    · ᴮT_M           :  de la base vers la mire
    · (ᶜT_{M,i})⁻¹  :  de la mire vers la caméra    (= ᴹT_{C,i})

  La moyenne est faite séparément sur les translations et sur les vecteurs
  de rotation (représentation axis-angle, plus stable que la moyenne de
  matrices de rotation qui ne resterait pas dans SO(3)).

Questions traitées
──────────────────
  Q1+Q2 : calcul de ᴼT_C et affichage des angles d'Euler + translation
  Q3    : écart-type des n estimées + erreur de reprojection (chaîne vs solvePnP)
  Q4    : comparaison avec la matrice de référence des profs

Fichier de sortie
─────────────────
  offline/hand-eye/cam_outil.yaml  — matrice ᴼT_C (4×4)
  → copié dans src/franka_integ_node/config/hand_eye.yaml pour le servoing
"""

import csv
import math
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

# Chemin vers le module de calibration intrinsèque (zhang_calibrate + Image)
_here  = os.path.dirname(os.path.abspath(__file__))
_calib = os.path.join(_here, '..', 'calibration')
sys.path.insert(0, _calib)
from image import Image, zhang_calibrate

# ── Chemins ───────────────────────────────────────────────────────────────────
IMGS_DIR = os.path.join(_calib, 'imgs')
CSV_PATH = os.path.join(IMGS_DIR, 'cart_poses.csv')
BTM_PATH = os.path.join(_here, 'BTM.yaml')
OUT_PATH = os.path.join(_here, 'cam_outil.yaml')

# ── Paramètres de la mire ─────────────────────────────────────────────────────
# Grille de ROWS×COLS coins intérieurs, pas SQ mètres entre chaque coin
ROWS, COLS, SQ = 7, 7, 0.02   # 7×7 coins, 20 mm de pas

# ── Matrice de référence (profs) ──────────────────────────────────────────────
# Servira pour la comparaison Q4.  Valeurs issues du sujet.
REF = np.array([[-0.016,  0.999,  0.017,  0.045],
                [-0.999, -0.016,  0.018,  0.029],
                [ 0.018, -0.017,  0.999, -0.134],
                [ 0.,     0.,     0.,     1.   ]])

# ── Chargement des poses robot ────────────────────────────────────────────────
# Le CSV contient : nom_image, puis 16 valeurs de ᴮT_O stockées en column-major
# (convention Eigen/Franka).  reshape(4,4).T remet la matrice dans l'ordre
# standard ligne-par-ligne.
robot_poses = {}
with open(CSV_PATH, newline='') as f:
    reader = csv.reader(f)
    next(reader)   # saute la ligne d'en-tête
    for row in reader:
        name = os.path.basename(row[0].strip())
        vals = np.array([float(v) for v in row[1:]])
        robot_poses[name] = vals.reshape(4, 4).T   # column-major Franka → std

# ── Chargement de ᴮT_M ───────────────────────────────────────────────────────
with open(BTM_PATH) as f:
    B_TM = np.array(yaml.safe_load(f)['matrix'])

# ── Chargement des images et détection des coins ──────────────────────────────
# Image() détecte automatiquement les coins de la mire (findChessboardCorners).
# On ne garde que les images dont la mire est visible ET dont on a la pose robot.
im_list = sorted(f for f in os.listdir(IMGS_DIR) if f.endswith('.jpg'))
all_ims = [(f, Image(os.path.join(IMGS_DIR, f))) for f in im_list]
pairs   = [(n, im) for n, im in all_ims if im.im_pts is not None and n in robot_poses]

# ── Calibration intrinsèque (Zhang) ──────────────────────────────────────────
# zhang_calibrate ajuste fx, fy, cx, cy sur l'ensemble des images valides.
# On utilise K ici uniquement pour solvePnP (calcul de ᶜT_{M,i}).
K = zhang_calibrate([im for _, im in pairs])
print(f"{len(pairs)}/{len(all_ims)} images valides")
print(f"K :\n{np.round(K, 2)}\n")

# ── Coordonnées 3-D des coins dans le repère mire {M} ─────────────────────────
# L'origine {M} est le coin extérieur haut-droit (vue caméra), là où BTM.yaml
# a été mesuré.  La relation entre indices image (i, j) et position dans {M} :
#   · X_image (→) ≈ −Y_M  →  coordonnée Y_M = (7−j)·sq
#   · Y_image (↓) ≈ +X_M  →  coordonnée X_M = (i+1)·sq
# (un roulis d'environ 90° de la caméra crée cette permutation x/y)
OBJ_M = np.array(
    [[(i + 1) * SQ, (7 - j) * SQ, 0.0] for i in range(ROWS) for j in range(COLS)],
    dtype=np.float32,
)

# ── solvePnP — calcul de ᶜT_{M,i} pour chaque image ─────────────────────────
# calib_0015 exclu : la pose robot enregistrée est incorrecte
# (erreur chaîne = 127 px contre 0.24 px pour toutes les autres images —
#  probablement un problème d'acquisition au moment du shot).
EXCLUDE = {'calib_0015.jpg'}

data = []
for name, im in pairs:
    if name in EXCLUDE:
        continue
    ok, rvec, tvec = cv2.solvePnP(
        OBJ_M, im.im_pts.astype(np.float32),
        K, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE,
    )
    # tvec[2] < 0 signifie que la mire serait derrière la caméra : rejet
    if not ok or tvec.ravel()[2] < 0:
        continue
    R_c, _ = cv2.Rodrigues(rvec)   # vecteur rotation → matrice 3×3
    data.append((name, R_c, tvec.ravel()))

im_dict = {n: im for n, im in pairs}
print(f"{len(data)} images utilisées\n")

# ── Q1+Q2 — Calcul de ᴼT_C par la méthode des moyennes (Eq. 6) ──────────────
# Pour chaque image i, on applique l'Eq. 6 :
#   ᴼT_{C,i} = (ᴮT_{O,i})⁻¹ · ᴮT_M · (ᶜT_{M,i})⁻¹
# Puis on moyenne les n estimées :
#   · translations : moyenne euclidienne directe
#   · rotations    : conversion en vecteur de rotation (axis-angle), moyenne,
#                    puis reconversion en matrice — garantit un résultat dans SO(3)
translations, rotvecs = [], []
for name, R_c, t_c in data:
    # Construction de ᶜT_M sous forme 4×4
    cTM = np.eye(4)
    cTM[:3, :3] = R_c
    cTM[:3,  3] = t_c

    # Eq. 6 : chemin O→B→M→C dans la chaîne cinématique
    OTC_i = np.linalg.inv(robot_poses[name]) @ B_TM @ np.linalg.inv(cTM)

    translations.append(OTC_i[:3, 3])
    rotvecs.append(Rotation.from_matrix(OTC_i[:3, :3]).as_rotvec())

# Assemblage de la moyenne
O_TC = np.eye(4)
O_TC[:3, :3] = Rotation.from_rotvec(np.mean(rotvecs, axis=0)).as_matrix()
O_TC[:3,  3] = np.mean(translations, axis=0)

eul = Rotation.from_matrix(O_TC[:3, :3]).as_euler('xyz', degrees=True)
print("Q1+Q2 — ᴼT_C (moyenne sur n images) :")
print(np.round(O_TC, 4))
print(f"  euler xyz = {np.round(eul, 1)} deg\n")

# ── Q3 — Écart-type des n estimées ───────────────────────────────────────────
# Un faible écart-type indique une bonne cohérence entre les poses.
# Une valeur élevée signale un problème : poses trop proches, mire mal vue, etc.
t_std  = np.std(translations, axis=0) * 1000   # en mm
rv_std = np.degrees(np.std(rotvecs, axis=0))   # en degrés
print("Q3 — Écart-type :")
print(f"  t  : [{t_std[0]:.1f}  {t_std[1]:.1f}  {t_std[2]:.1f}] mm")
print(f"  θu : [{rv_std[0]:.2f}  {rv_std[1]:.2f}  {rv_std[2]:.2f}] deg\n")

# ── Q3 — Erreur de reprojection via la chaîne robotique ──────────────────────
# Pour chaque image, on recalcule ᶜT_{M,i} à partir de la chaîne robot
# (sans solvePnP) et on projette les coins OBJ_M dans l'image.
# L'erreur "chaîne" mesure la qualité globale de la calibration :
#   si grande → ᴼT_C ou ᴮT_M sont imprécises
# L'erreur "solvePnP" est la borne inférieure : elle ne dépend que du bruit
# de détection des coins, pas de la calibration.
#
# ᶜT_{M,i} reconstruite = inv(ᴼT_C) · inv(ᴮT_{O,i}) · ᴮT_M
print("Q3 — Erreur de reprojection (chaîne robotique) :")
print(f"  {'image':20s}  {'chaîne (px)':>11s}  {'solvePnP (px)':>13s}")

errors_chain, errors_direct = [], []
slideshow = []

for name, R_c, t_c in data:
    BTO = robot_poses[name]
    # Pose de la mire reconstruite depuis la chaîne cinématique
    Rt  = np.linalg.inv(O_TC) @ np.linalg.inv(BTO) @ B_TM
    im_pts = im_dict[name].im_pts

    ec_list, ed_list, proj = [], [], []
    for k, pw in enumerate(OBJ_M):
        u_det, v_det = im_pts[k]

        # Projection via la chaîne (Rt = ᶜT_M reconstruit)
        p = K @ (Rt[:3, :3] @ pw + Rt[:3, 3]); p /= p[2]
        ec_list.append(math.hypot(p[0] - u_det, p[1] - v_det))
        proj.append((int(p[0]), int(p[1])))

        # Projection directe solvePnP (référence)
        p = K @ (R_c @ pw + t_c); p /= p[2]
        ed_list.append(math.hypot(p[0] - u_det, p[1] - v_det))

    ec, ed = np.mean(ec_list), np.mean(ed_list)
    errors_chain.append(ec)
    errors_direct.append(ed)
    img = cv2.imread(os.path.join(IMGS_DIR, name))
    slideshow.append((name, img, im_pts, proj, ec))
    print(f"  {name:20s}  {ec:11.1f}  {ed:13.2f}")

print(f"\n  Moyenne chaîne  : {np.mean(errors_chain):.1f} px")
print(f"  Moyenne solvePnP: {np.mean(errors_direct):.2f} px  (borne inf du bruit)\n")

# ── Q4 — Comparaison avec la référence des profs ─────────────────────────────
# Norme de Frobenius sur la partie rotation : mesure l'écart entre deux
# matrices de rotation (∈ [0, 2√2] ≈ [0, 2.83] ; 0 = identiques).
eul_ref = Rotation.from_matrix(REF[:3, :3]).as_euler('xyz', degrees=True)
frob    = np.linalg.norm(O_TC[:3, :3] - REF[:3, :3])
dt      = np.abs(O_TC[:3, 3] - REF[:3, 3]) * 1000   # en mm

print("Q4 — Comparaison avec la référence des profs :")
print(f"  Calculé   : euler = {np.round(eul, 1)} deg  "
      f"t = {np.round(O_TC[:3, 3] * 1000, 1)} mm")
print(f"  Référence : euler = {np.round(eul_ref, 1)} deg  "
      f"t = {np.round(REF[:3, 3] * 1000, 1)} mm")
print(f"  Écart t   : [{dt[0]:.1f}  {dt[1]:.1f}  {dt[2]:.1f}] mm")
print(f"  Écart R   : {frob:.4f}  (Frobenius)")

# ── Sauvegarde ────────────────────────────────────────────────────────────────
with open(OUT_PATH, 'w') as f:
    yaml.dump({'matrix': O_TC.tolist()}, f, default_flow_style=None)
print(f"\nSauvegardé : {OUT_PATH}")

# ── Diaporama de reprojection ─────────────────────────────────────────────────
# Permet d'inspecter visuellement la qualité de la calibration image par image.
# Légende :
#   Jaune  = coin 0 (origine de la mire, sert de référence visuelle)
#   Rouge  = coins détectés par findChessboardCorners (vérité terrain)
#   Vert   = coins reprojetés via la chaîne robot (ce qu'on veut aligner)
print()
print("Diaporama : ← → pour naviguer, Q/Échap pour quitter.")
print("  Jaune=coin0  Rouge=détectés  Vert=chaîne robot")
WIN = "Palier 4 — Reprojection chaîne robotique"
cv2.namedWindow(WIN)
idx = 0
n   = len(slideshow)
while True:
    name, img_bgr, im_pts, proj, err = slideshow[idx]
    out = img_bgr.copy()

    # Points détectés (rouge), coin 0 mis en évidence (jaune)
    for i, (u, v) in enumerate(im_pts):
        cv2.circle(out, (int(u), int(v)), 5,
                   (0, 255, 255) if i == 0 else (0, 0, 255), -1)

    # Points reprojetés via la chaîne (vert)
    for pu, pv in proj:
        cv2.drawMarker(out, (pu, pv), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)

    cv2.putText(out, f"[{idx+1}/{n}]  {name}  erreur={err:.1f} px",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(out, "Jaune=coin0  Rouge=detectes  Vert=chaine_robot",
                (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)
    cv2.imshow(WIN, out)
    key = cv2.waitKey(0)
    if key in (ord('q'), ord('Q'), 27):
        break
    idx = (idx - 1) % n if key in (81, ord('a'), ord('A')) else (idx + 1) % n

cv2.destroyAllWindows()

# ── Diagnostic par image (commenté — décommenter si besoin de déboguer) ───────
# Affiche ᴼT_{C,i} pour chaque image individuellement, utile pour identifier
# une image aberrante avant de l'ajouter à EXCLUDE.
#
# print("\nDiagnostic OTC_i par image (toutes images, EXCLUDE inclus) :")
# print(f"  {'image':20s}  {'θu xyz (deg)':>30s}  {'t xyz (mm)':>30s}")
# for name, im in pairs:
#     ok, rvec, tvec = cv2.solvePnP(
#         OBJ_M, im.im_pts.astype(np.float32),
#         K, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE,
#     )
#     if not ok or tvec.ravel()[2] < 0:
#         continue
#     R_c_i, _ = cv2.Rodrigues(rvec)
#     t_c_i = tvec.ravel()
#     cTM_i = np.eye(4); cTM_i[:3, :3] = R_c_i; cTM_i[:3, 3] = t_c_i
#     OTC_i = np.linalg.inv(robot_poses[name]) @ B_TM @ np.linalg.inv(cTM_i)
#     e = np.degrees(Rotation.from_matrix(OTC_i[:3, :3]).as_rotvec())
#     t = OTC_i[:3, 3] * 1000
#     flag = "  ← EXCLU" if name in EXCLUDE else ""
#     print(f"  {name:20s}  [{e[0]:6.1f} {e[1]:6.1f} {e[2]:6.1f}]  "
#           f"[{t[0]:6.1f} {t[1]:6.1f} {t[2]:6.1f}]{flag}")
