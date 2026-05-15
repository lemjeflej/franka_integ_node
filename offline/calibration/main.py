import math
import os

import cv2
import numpy as np

from image import Image, zhang_calibrate


if __name__ == '__main__':
    im_list = sorted([f for f in os.listdir('./imgs') if f.endswith('.jpg')])
    all_images = [Image(os.path.join('./imgs', f), debug=False) for f in im_list]
    images = [im for im in all_images if im.im_pts is not None]
    print(f"{len(images)}/{len(all_images)} images avec damier détecté\n")

    # ── Q1 — Coordonnées 3D des coins dans le repère mire ────────────────────
    print("=" * 60)
    print(f"Q1 — Coordonnées des coins dans le repère mire (carrés {images[0].square_size*100:.0f} cm)")
    print(f"     Grille {images[0].rows}×{images[0].cols} = {images[0].rows * images[0].cols} coins intérieurs")
    print(f"     5 premiers coins (X, Y) en mètres :")
    for i in range(min(5, len(images[0].plane_pts))):
        x, y = images[0].plane_pts[i]
        print(f"       coin {i:2d} : X={x:.4f}  Y={y:.4f}")

    # ── Q2 — calcul spread (affiché avec Q4) ────────────────────────────────
    # trials and trebulations : j'ai eu du mal à faire en sorte que le coin 0 soit toujours le même,
    c0_u = [im.im_pts[0, 0] for im in images]
    c0_v = [im.im_pts[0, 1] for im in images]
    spread_u = max(c0_u) - min(c0_u)
    spread_v = max(c0_v) - min(c0_v)

    # ── Calibration Zhang (SVD) ───────────────────────────────────────────────
    K      = zhang_calibrate(images)
    alpha  = K[0, 0]
    beta   = K[1, 1]
    u0     = K[0, 2]
    v0     = K[1, 2]
    c      = K[0, 1]

    # ── Q3 — Paramètres intrinsèques + extrinsèques ──────────────────────────
    print()
    print("=" * 60)
    print("Q3 — Paramètres intrinsèques obtenus")
    print(f"     fx (alpha) = {alpha:8.2f} px")
    print(f"     fy (beta)  = {beta:8.2f} px")
    print(f"     cx (u0)    = {u0:8.2f} px   (centre image 640px → attendu ≈ 320)")
    print(f"     cy (v0)    = {v0:8.2f} px   (centre image 480px → attendu ≈ 240)")
    print(f"     skew (c)   = {c:8.4f}      (≈ 0 attendu pour un capteur standard)")
    print()
    # print("Q3 — Paramètres extrinsèques (exemple : image 0)")
    # R0, t0 = images[0].find_extrinsic(K)
    # print(f"     Matrice de rotation R :")
    # for row in R0:
    #     print(f"       [{row[0]:8.4f}  {row[1]:8.4f}  {row[2]:8.4f}]")
    # print(f"     Vecteur de translation t (m) :")
    # print(f"       [{t0[0]:8.4f}  {t0[1]:8.4f}  {t0[2]:8.4f}]")
    # print()
    print("     Translations ᶜt_M — toutes les images (repère caméra, en m) :")
    print(f"     {'img':>4s}  {'tx':>8s}  {'ty':>8s}  {'tz':>8s}")
    for i, im in enumerate(images):
        _, t_i = im.find_extrinsic(K)
        print(f"     {i:>4d}  {t_i[0]:>8.4f}  {t_i[1]:>8.4f}  {t_i[2]:>8.4f}")

    # ── Q2+Q4 — Position coin 0 & reprojection ───────────────────────────────
    print()
    print("=" * 60)
    print("Q2+Q4 — Position de coin 0 et reprojection (repère mire → image)")
    print(f"     → Ordre canonique garanti (ambiguïté 90°/180° corrigée dans image.py).")
    errors = []
    all_proj = []
    print(f"     {'img':>4s}  {'u0(px)':>7s}  {'v0(px)':>7s}  {'err(px)':>8s}")
    for i, im in enumerate(images):
        R, t = im.find_extrinsic(K)
        u0_px, v0_px = im.im_pts[0]
        X, Y = im.plane_pts[0]
        pt3d = np.array([X, Y, 0.0, 1.0])
        proj = K @ np.hstack([R, t.reshape(3, 1)]) @ pt3d
        proj /= proj[2]
        err = math.hypot(proj[0] - u0_px, proj[1] - v0_px)
        errors.append(err)
        Rt = np.hstack([R, t.reshape(3, 1)])
        proj_pts = []
        for X2, Y2 in im.plane_pts:
            p = K @ Rt @ np.array([X2, Y2, 0.0, 1.0])
            p /= p[2]
            proj_pts.append((int(p[0]), int(p[1])))
        all_proj.append(proj_pts)
        print(f"     {i:>4d}  {u0_px:>7.1f}  {v0_px:>7.1f}  {err:>8.2f}")
    print(f"     Coin 0 — dispersion u : {spread_u:.1f} px  |  v : {spread_v:.1f} px")
    if spread_u < 50 and spread_v < 50:
        print(f"     → ATTENTION : dispersion faible → damier peu déplacé entre images ?")
        print(f"       Un bon étalonnage couvre des poses variées sur toute l'image.")
    else:
        print(f"     → Bonne diversité de poses ({spread_u:.0f}×{spread_v:.0f} px de couverture).")
    print(f"     Erreur reprojection : moyenne = {np.mean(errors):.2f} px  |  max = {np.max(errors):.2f} px")
    print(f"     (< 1 px = bon étalonnage)")

    # ── Diaporama Q2 + Q4 — toutes les images dans une seule fenêtre ─────────
    # la réalité de la projection est plus compliqué que ce que je pensais, 
    # mais le coin n'est pas en haut à gauche comme je le souhaite
    print()
    print("Diaporama : ← → pour naviguer, Q/Échap pour quitter.")
    WIN = "Q2+Q4 — Coins détectés vs reprojetés"
    cv2.namedWindow(WIN)
    idx = 0
    n = len(images)
    while True:
        im = images[idx]
        out = im.im.copy()
        corners_idx = [0, im.cols - 1,
                       (im.rows - 1) * im.cols,
                       im.rows * im.cols - 1]
        for i, (u, v) in enumerate(im.im_pts):
            if i == 0:
                color = (0, 255, 255)    # jaune  — coin 0
            elif i in corners_idx:
                color = (255, 128, 0)    # bleu clair — autres coins extrêmes
            else:
                color = (0, 0, 255)      # rouge — coins intérieurs
            cv2.circle(out, (int(u), int(v)), 5, color, -1)
        # numéroter les 4 coins extrêmes
        for ci in corners_idx:
            u, v = im.im_pts[ci]
            cv2.putText(out, str(ci), (int(u) + 6, int(v) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        for pu, pv in all_proj[idx]:
            cv2.drawMarker(out, (pu, pv), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
        label = (f"[{idx+1}/{n}]  err={errors[idx]:.2f}px  "
                 "Jaune=coin0  BleuClair=coins_extremes  Rouge=interieur")
        cv2.putText(out, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        cv2.imshow(WIN, out)
        key = cv2.waitKey(0)
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (81, ord('a'), ord('A')):   # flèche gauche ou A
            idx = (idx - 1) % n
        else:                                    # n'importe quelle autre touche → suivante
            idx = (idx + 1) % n
    cv2.destroyAllWindows()

    # ── Q5 — Comparaison constructeur + angles FOV ────────────────────────────
    print()
    print("=" * 60)
    print("Q5 — Comparaison avec les paramètres constructeur")
    REF = {'fx': 607.9, 'fy': 607.8, 'cx': 324.9, 'cy': 245.8}
    vals = {'fx': alpha, 'fy': beta, 'cx': u0, 'cy': v0}
    print(f"     {'':6s}  {'Trouvé':>10s}  {'Constructeur':>12s}  {'Écart':>8s}")
    for name in ('fx', 'fy', 'cx', 'cy'):
        print(f"     {name:6s}  {vals[name]:>10.2f}  {REF[name]:>12.1f}  {abs(vals[name]-REF[name]):>8.2f} px")

    print()
    fov_h = 2 * math.degrees(math.atan(640 / (2 * REF['fx'])))
    fov_v = 2 * math.degrees(math.atan(480 / (2 * REF['fy'])))
    print(f"     Angles d'ouverture (paramètres constructeur) :")
    print(f"       FOV horizontal = {fov_h:.2f}°  (attendu 55.52°)")
    print(f"       FOV vertical   = {fov_v:.2f}°  (attendu 43.09°)")
