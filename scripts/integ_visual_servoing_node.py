#!/usr/bin/env python3
"""
Palier 6 — Nœud de servoing visuel par retour d'image (IBVS).

Principe général :
  On détecte le trou dans l'image caméra et on calcule les vitesses à envoyer
  au robot pour que le trou se retrouve à la position cible (u*, v*) dans l'image.
  Une fois aligné, on descend pour insérer le peg dans le trou.

Machine à états :
  WAIT      → le robot reste immobile jusqu'à voir le trou dans l'image
  ALIGN_XY  → on corrige la position XY du robot (pas de descente)
  INSERT    → alignement validé, descente verticale en boucle ouverte
  DONE      → contact détecté (F_ext > seuil), arrêt définitif
"""

import os
import sys
import threading

import numpy as np
import rospy
import rospkg
import yaml
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaState
from geometry_msgs.msg import TwistStamped, WrenchStamped
from sensor_msgs.msg import Image, JointState

# On ajoute les chemins vers nos modules locaux :
#   - hole_detection.py : détecte le trou dans une image
#   - interaction_matrix.py : calcule L_s et estime Z
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', '..', '..', 'offline', 'hole-recog'))
sys.path.insert(0, _here)
from hole_detection import detect
from interaction_matrix import estimate_Z

# Définition des 4 états possibles de la machine à états
WAIT     = 'WAIT'      # robot immobile, attend la détection du trou
ALIGN_XY = 'ALIGN_XY'  # correction latérale XY par IBVS, pas de descente
INSERT   = 'INSERT'    # descente verticale vers le trou
DONE     = 'DONE'      # insertion terminée, arrêt permanent


class IntegVisualServoingNode:

    def __init__(self):
        rospy.init_node('integ_visual_servoing_node', anonymous=True)

        # ── Chargement des fichiers de configuration YAML ─────────────────────
        # rospkg permet de trouver le dossier du package ROS sans chemin absolu
        pkg = rospkg.RosPack().get_path('franka_integ_node')

        # Paramètres intrinsèques de la caméra
        # fx, fy : focales en pixels — relient les distances réelles aux pixels
        # cx, cy : centre optique — pixel qui correspond à l'axe optique
        with open(os.path.join(pkg, 'config', 'camera_intrinsics.yaml')) as f:
            d = yaml.safe_load(f)
        self.fx = d['fx']
        self.fy = d['fy']
        self.cx = d['cx']
        self.cy = d['cy']

        # Calibration main-œil : ᴼT_C exprime la caméra dans le repère outil {O}
        # Obtenue au palier 4 par la méthode de la moyenne (Eq. 6)
        with open(os.path.join(pkg, 'config', 'hand_eye.yaml')) as f:
            d = yaml.safe_load(f)
        self.O_T_C = np.array(d['matrix'])

        # Paramètres du servoing (consignes visuelles, gains, sécurités)
        with open(os.path.join(pkg, 'config', 'servoing_params.yaml')) as f:
            p = yaml.safe_load(f)
        self.u_star   = p['u_star']       # colonne cible du trou dans l'image (px)
        self.v_star   = p['v_star']       # ligne cible du trou dans l'image (px)
        self.a_star   = p['a_star']       # surface cible du trou (px²) à la profondeur Z_star
        self.Z_star   = p['Z_star']       # profondeur de référence caméra→trou (m)
        self.lam_xy   = p['lambda_xy']    # gain du correcteur IBVS (plus grand = plus rapide)
        self.v_max    = p['v_max']        # vitesse max publiée (m/s) — protection sécurité
        self.f_max    = p['f_ext_z_max']  # force de contact max avant arrêt (N)
        self.v_ins    = p['v_insertion']  # vitesse de descente pendant l'insertion (m/s)
        self.eps_px   = p['eps_px']       # tolérance d'alignement en pixels
        self.n_frames = p['n_frames']     # nb de frames alignées consécutivement pour valider

        # ── Initialisation des variables partagées entre threads ──────────────
        # Les callbacks ROS s'exécutent dans des threads séparés de la boucle run()
        # On utilise un Lock pour éviter les conflits d'accès concurrents
        self.bridge = CvBridge()
        self._lock  = threading.Lock()

        self.latest_image            = None   # dernière image caméra reçue
        self.current_joint_positions = None   # angles des 7 articulations
        self.current_cartesian_pose  = None   # pose EE en base (16 floats, column-major)
        self._f_z                    = 0.0    # valeur courante de la force externe en Z (N)

        # ── Abonnements aux topics ROS ────────────────────────────────────────
        rospy.Subscriber('/camera/color/image_raw',
                         Image, self.image_callback)
        rospy.Subscriber('/franka_state_controller/joint_states',
                         JointState, self.joint_states_callback)
        rospy.Subscriber('/franka_state_controller/franka_states',
                         FrankaState, self.cart_states_callback)
        # Force externe mesurée dans le repère outil (frame panda_K)
        # Publié par Gazebo / le vrai robot — utilisé pour détecter le contact
        rospy.Subscriber('/franka_state_controller/F_ext',
                         WrenchStamped, self.fext_callback)

        # ── Publication des consignes de vitesse ──────────────────────────────
        self.cart_vel_pub = rospy.Publisher('/cart_vel_desired',
                                            TwistStamped, queue_size=10)
        self.rate = rospy.Rate(10)  # fréquence de la boucle principale : 10 Hz

        # ── Initialisation de la machine à états ──────────────────────────────
        self._state   = WAIT   # on commence toujours par attendre la détection
        self._aligned = 0      # compteur de frames consécutives dans la tolérance
        self._v_ins_cur = 0.0  # vitesse courante d'insertion (décélération progressive)

        # Sécurité : en cas d'arrêt du nœud, on publie une vitesse nulle
        rospy.on_shutdown(self._stop)
        # On publie v=0 dès le démarrage pour ne pas hériter d'une commande résiduelle
        self._publish(0.0, 0.0, 0.0)

        rospy.loginfo("integ_visual_servoing_node prêt — état initial : WAIT")
        rospy.loginfo("Consigne : u*=%.1f px  v*=%.1f px  a*=%.0f px²",
                      self.u_star, self.v_star, self.a_star)

    # ── Callbacks ROS ─────────────────────────────────────────────────────────

    def joint_states_callback(self, msg):
        """Stocke les positions articulaires des 7 joints du robot."""
        self.current_joint_positions = msg.position

    def cart_states_callback(self, msg):
        """
        Stocke la pose cartésienne du robot (ᴮT_{EE}) sous forme de 16 floats.
        Franka publie cette matrice en ordre column-major — on la reconvertit
        en matrice 4×4 standard dans la boucle run().
        """
        pose = msg.O_T_EE
        self.current_cartesian_pose = (
            pose[0],  pose[1],  pose[2],  pose[3],
            pose[4],  pose[5],  pose[6],  pose[7],
            pose[8],  pose[9],  pose[10], pose[11],
            pose[12], pose[13], pose[14], pose[15]
        )

    def image_callback(self, msg):
        """Convertit le message ROS Image en tableau NumPy BGR et le stocke."""
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self._lock:
                self.latest_image = img
        except Exception as e:
            rospy.logerr("image_callback : erreur de conversion : %s", e)

    def fext_callback(self, msg):
        """
        Reçoit la force externe dans le repère outil (panda_K).
        On ne garde que |Fz| : la composante selon l'axe d'insertion.
        """
        with self._lock:
            self._f_z = abs(msg.wrench.force.z)

    # ── Méthodes utilitaires ──────────────────────────────────────────────────

    def _publish(self, vx, vy, vz):
        """
        Publie une consigne de vitesse cartésienne sur /cart_vel_desired.
        Si la norme dépasse v_max, on réduit proportionnellement les composantes.
        Les rotations sont toujours nulles (translations seulement).
        """
        # Clampage de la vitesse : on ne veut pas dépasser v_max pour la sécurité
        norm = np.linalg.norm([vx, vy, vz])
        if norm > self.v_max:
            scale = self.v_max / norm
            vx, vy, vz = vx * scale, vy * scale, vz * scale

        twist_msg = TwistStamped()
        twist_msg.header.stamp    = rospy.Time.now()
        twist_msg.twist.linear.x  = float(vx)
        twist_msg.twist.linear.y  = float(vy)
        twist_msg.twist.linear.z  = float(vz)
        twist_msg.twist.angular.x = 0.0
        twist_msg.twist.angular.y = 0.0
        twist_msg.twist.angular.z = 0.0
        self.cart_vel_pub.publish(twist_msg)

    def _stop(self):
        """Publie un Twist nul à l'arrêt du nœud pour couper toute commande active."""
        self.cart_vel_pub.publish(TwistStamped())

    # ── Boucle principale ─────────────────────────────────────────────────────

    def run(self):
        """
        Boucle de contrôle à 10 Hz.
        À chaque itération, on lit les capteurs, on détecte le trou,
        et on applique la logique de l'état courant.
        """
        while not rospy.is_shutdown():

            # ── Lecture thread-safe des données capteurs ──────────────────────
            # On prend un "snapshot" des variables partagées sous verrou
            # pour ne pas lire une valeur à moitié écrite par un callback
            with self._lock:
                img = self.latest_image.copy() if self.latest_image is not None else None
                f_z = self._f_z

            # On attend que l'image et la pose robot soient disponibles
            if img is None or self.current_cartesian_pose is None:
                self.rate.sleep()
                continue

            # ── Calcul de la rotation ᴮR_C (caméra→base) ─────────────────────
            # On enchaîne ᴮT_O (robot) et ᴼT_C (main-œil) pour obtenir ᴮT_C
            # column-major Franka → matrice 4×4 standard via reshape + transpose
            B_T_O = np.array(self.current_cartesian_pose).reshape(4, 4).T
            B_R_C = (B_T_O @ self.O_T_C)[:3, :3]

            # ── Détection du trou dans l'image ────────────────────────────────
            # detect() retourne (u, v, a) si un trou est trouvé, None sinon
            result = detect(img)

            # =================================================================
            # ÉTAT WAIT — robot immobile, on attend de voir le trou
            # =================================================================
            if self._state == WAIT:
                if result is not None:
                    # Première détection : on passe à l'alignement
                    self._state = ALIGN_XY
                    rospy.loginfo("WAIT → ALIGN_XY (trou détecté pour la première fois)")
                else:
                    # Pas encore de trou visible → on ne bouge pas
                    rospy.loginfo_throttle(2.0, "WAIT — trou non visible, robot immobile")
                    self._publish(0.0, 0.0, 0.0)
                self.rate.sleep()
                continue

            # =================================================================
            # ÉTAT DONE — décélération progressive puis arrêt permanent
            # On réduit la vitesse sur 5 frames pour éviter le choc brutal
            # =================================================================
            if self._state == DONE:
                if self._v_ins_cur > 0.001:
                    # On réduit la vitesse de descente d'un cinquième à chaque frame
                    self._v_ins_cur = max(0.0, self._v_ins_cur - self.v_ins / 5.0)
                    self._publish(0.0, 0.0, -self._v_ins_cur)
                else:
                    # Vitesse quasi-nulle → arrêt complet
                    self._publish(0.0, 0.0, 0.0)
                self.rate.sleep()
                continue

            # =================================================================
            # ÉTAT INSERT — descente verticale en boucle ouverte
            # Le robot descend à vitesse constante jusqu'au contact
            # =================================================================
            if self._state == INSERT:
                if f_z > self.f_max:
                    # La force dépasse le seuil → le peg a touché le fond du trou
                    rospy.loginfo(
                        "Contact détecté (F_ext_z = %.2f N > %.1f N) — insertion terminée",
                        f_z, self.f_max)
                    # On mémorise la vitesse courante pour la décélération dans DONE
                    self._v_ins_cur = self.v_ins
                    self._state = DONE
                else:
                    # Pas encore de contact → on continue de descendre selon -Z
                    self._publish(0.0, 0.0, -self.v_ins)
                    rospy.loginfo_throttle(1.0,
                        "INSERT — descente %.3f m/s  |  F_ext_z = %.2f N",
                        self.v_ins, f_z)
                self.rate.sleep()
                continue

            # =================================================================
            # ÉTAT ALIGN_XY — IBVS en XY uniquement, aucune descente
            # On veut amener le centroïde du trou vers (u*, v*) dans l'image
            # =================================================================

            # Sécurité : une force anormale pendant l'alignement = contact non prévu
            if f_z > self.f_max:
                rospy.logwarn_throttle(1.0,
                    "ALIGN_XY — force anormale (%.1f N), robot stoppé", f_z)
                self._publish(0.0, 0.0, 0.0)
                self.rate.sleep()
                continue

            # Si le trou disparaît de l'image, on freeze en attendant qu'il revienne
            if result is None:
                self._aligned = 0   # on remet le compteur à zéro (alignement perdu)
                self._publish(0.0, 0.0, 0.0)
                rospy.loginfo_throttle(1.0,
                    "ALIGN_XY — trou perdu, robot en attente (hold position)")
                self.rate.sleep()
                continue

            # ── Calcul de l'erreur visuelle e = s - s* ────────────────────────
            u, v, a = result
            eu = u - self.u_star   # erreur en pixels sur l'axe horizontal
            ev = v - self.v_star   # erreur en pixels sur l'axe vertical

            # Estimation de la profondeur Z depuis le ratio des surfaces
            # a ∝ 1/Z²  →  Z = Z* · sqrt(a*/a)
            # Plus le trou est grand dans l'image, plus on est proche
            Z = estimate_Z(a, self.a_star, self.Z_star)

            # ── Loi de commande IBVS (translations XY seulement) ─────────────
            # On utilise seulement les 2 premières lignes/colonnes de L_s
            # car on impose Tz = 0 (pas de descente pendant l'alignement).
            #
            # L_xy = [[-fx/Z,    0  ],     inv(L_xy) = [[-Z/fx,   0  ],
            #         [   0,  -fy/Z ]]                   [   0,  -Z/fy]]
            #
            # v_c_xy = -inv(L_xy) · λ · e_xy
            #        = [(Z/fx)·λ·eu,  (Z/fy)·λ·ev]
            v_cx = (Z / self.fx) * self.lam_xy * eu
            v_cy = (Z / self.fy) * self.lam_xy * ev

            # ── Changement de repère {C} → {B} ───────────────────────────────
            # La loi IBVS donne une vitesse exprimée dans le repère caméra {C}
            # Le contrôleur attend une vitesse dans le repère base {B}
            # On utilise ᴮR_C (rotation seule suffit pour les vitesses linéaires)
            v_C = np.array([v_cx, v_cy, 0.0])   # Tz = 0 imposé
            v_B = B_R_C @ v_C

            self._publish(v_B[0], v_B[1], v_B[2])
            rospy.loginfo_throttle(0.5,
                "ALIGN_XY  e=[%+.1f, %+.1f] px  aligned=%d/%d  Z_est=%.3f m",
                eu, ev, self._aligned, self.n_frames, Z)

            # ── Critère d'alignement ──────────────────────────────────────────
            # On exige que l'erreur reste en dessous d'eps_px pendant n_frames
            # images consécutives pour éviter un déclenchement prématuré
            if abs(eu) < self.eps_px and abs(ev) < self.eps_px:
                self._aligned += 1
            else:
                # Si on sort de la tolérance, on repart de zéro
                self._aligned = 0

            if self._aligned >= self.n_frames:
                rospy.loginfo(
                    "Alignement validé (%d frames consécutives) → passage en INSERT",
                    self.n_frames)
                self._state = INSERT

            self.rate.sleep()


if __name__ == '__main__':
    try:
        node = IntegVisualServoingNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
