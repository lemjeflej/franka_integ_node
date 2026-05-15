#!/usr/bin/env python3
"""
Nœud d'acquisition — Palier 5 (calibration hand-eye + dataset trou).

Rôle dans le pipeline
─────────────────────
Ce nœud écoute la caméra et le robot en continu.  Il réagit aux commandes
envoyées par actions_gui.py sur le topic /actions :

  valeur 1 → "shot mire"  : sauvegarde une image + la pose ᴮT_O courante
                             dans data/mire/  (pour la calibration hand-eye)
  valeur 2 → "toggle trou": démarre / arrête l'enregistrement continu de
                             toutes les images dans data/trou/
                             (pour entraîner / valider hole_detection.py)

Formats des fichiers produits
──────────────────────────────
  data/mire/img_NNN.jpg        — image caméra au moment du shot
  data/mire/cart_poses.csv     — index, puis les 16 valeurs de ᴮT_O (row-major)
  data/trou/img_t_NNNNN.jpg    — frames continues pendant l'enregistrement trou

Thread-safety
─────────────
Les callbacks ROS (image_callback, cart_states_callback) tournent dans le
thread spin() et peuvent écrire dans les mêmes variables que le callback
actions_callback.  Un threading.Lock protège tous les accès partagés.
"""

import csv
import os
import threading

import cv2
import numpy as np
import rospy
import rospkg
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaState
from sensor_msgs.msg import Image
from std_msgs.msg import Int32


class IntegVisionNode:

    def __init__(self):
        rospy.init_node('integ_vision_node', anonymous=True)

        # ── Conversion ROS Image ↔ OpenCV ─────────────────────────────────────
        self.bridge = CvBridge()

        # Dernière image et dernière pose reçues (None jusqu'au premier message)
        self.latest_image          = None
        self.current_cartesian_pose = None

        # ── État de l'enregistrement trou ─────────────────────────────────────
        # trou_recording passe à True quand l'utilisateur clique "Start trou"
        # et repasse à False sur "Stop trou".  Toute modification doit se faire
        # sous self._lock pour être cohérente avec image_callback.
        self.trou_recording = False
        self.trou_index     = 0
        self.mire_index     = 0
        self._lock          = threading.Lock()

        # ── Résolution des chemins de sauvegarde ──────────────────────────────
        # rospkg donne le chemin absolu du package dans le workspace ROS.
        # On remonte 2 niveaux (franka_integ_node → src → racine) pour atteindre
        # le répertoire "data/" qui est à la racine du dépôt.
        pkg_path = rospkg.RosPack().get_path('franka_integ_node')
        ws_root  = os.path.abspath(os.path.join(pkg_path, '..', '..'))

        # Les chemins relatifs sont lus depuis les paramètres ROS (launch file).
        # Valeurs par défaut si les paramètres sont absents.
        mire_rel      = rospy.get_param('~mire_dir', 'data/mire')
        trou_rel      = rospy.get_param('~trou_dir', 'data/trou')
        self.mire_dir = os.path.join(ws_root, mire_rel)
        self.trou_dir = os.path.join(ws_root, trou_rel)
        os.makedirs(self.mire_dir, exist_ok=True)
        os.makedirs(self.trou_dir, exist_ok=True)

        # ── Reprise de l'indexation ────────────────────────────────────────────
        # On scanne les fichiers déjà présents pour continuer la numérotation
        # sans écraser les acquisitions précédentes.
        self.mire_index = self._next_mire_index()
        self.trou_index = self._next_trou_index()

        # ── Fichier CSV des poses mire ─────────────────────────────────────────
        # 17 colonnes : index + les 16 valeurs de ᴮT_O aplaties en row-major.
        self.cart_poses_file = os.path.join(self.mire_dir, 'cart_poses.csv')
        if not os.path.exists(self.cart_poses_file):
            with open(self.cart_poses_file, 'w', newline='') as f:
                header = ['index'] + ['t{}{}'.format(i, j)
                                      for i in range(4) for j in range(4)]
                csv.writer(f).writerow(header)

        # ── Abonnements ───────────────────────────────────────────────────────
        rospy.Subscriber('/franka_state_controller/franka_states',
                         FrankaState, self.cart_states_callback)
        rospy.Subscriber('/camera/color/image_raw',
                         Image, self.image_callback)
        # /actions reçoit les commandes numériques depuis actions_gui.py
        rospy.Subscriber('/actions', Int32, self.actions_callback)

        rospy.loginfo("integ_vision_node prêt  mire=%s  trou=%s",
                      self.mire_dir, self.trou_dir)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def actions_callback(self, msg):
        """
        Reçoit les commandes de la GUI :
          1 → shot unique mire (image + pose)
          2 → bascule enregistrement continu trou ON/OFF
        """
        if msg.data == 1:
            self.save_image_and_robot_state()
        elif msg.data == 2:
            with self._lock:
                self.trou_recording = not self.trou_recording
                state = self.trou_recording
            rospy.loginfo("Enregistrement trou : %s", "ON" if state else "OFF")

    def cart_states_callback(self, msg):
        """
        Met à jour la pose courante du robot.

        O_T_EE dans FrankaState est stocké en column-major (convention Eigen),
        soit 16 floats lus colonne par colonne.  reshape(4,4).T produit la
        matrice homogène ᴮT_O standard (lignes = lignes de la matrice).
        """
        pose = np.array(msg.O_T_EE).reshape(4, 4).T
        with self._lock:
            self.current_cartesian_pose = pose

    def image_callback(self, msg):
        """
        Reçoit chaque frame caméra.

        En mode enregistrement trou (trou_recording=True), chaque image
        est sauvegardée immédiatement sur disque.  L'incrément de l'index
        est protégé par le lock pour éviter les doublons en cas de pics CPU.
        La sauvegarde cv2.imwrite est effectuée hors du lock (I/O bloquante).
        """
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            rospy.logerr("image_callback : %s", e)
            return

        with self._lock:
            self.latest_image = img.copy()
            recording = self.trou_recording
            if recording:
                idx = self.trou_index
                self.trou_index += 1

        if recording:
            path = os.path.join(self.trou_dir, 'img_t_{:05d}.jpg'.format(idx))
            cv2.imwrite(path, img)

    # ── Helpers d'indexation ──────────────────────────────────────────────────

    def _next_mire_index(self):
        """Retourne le prochain index libre pour les images mire (img_NNN.jpg)."""
        files = [f for f in os.listdir(self.mire_dir)
                 if f.startswith('img_') and not f.startswith('img_t_')
                 and f.endswith('.jpg')]
        indices = []
        for f in files:
            try:
                indices.append(int(f[4:7]))   # extrait NNN depuis img_NNN.jpg
            except ValueError:
                pass
        return max(indices) + 1 if indices else 0

    def _next_trou_index(self):
        """Retourne le prochain index libre pour les images trou (img_t_NNNNN.jpg)."""
        files = [f for f in os.listdir(self.trou_dir)
                 if f.startswith('img_t_') and f.endswith('.jpg')]
        indices = []
        for f in files:
            try:
                indices.append(int(f[6:11]))  # extrait NNNNN depuis img_t_NNNNN.jpg
            except ValueError:
                pass
        return max(indices) + 1 if indices else 0

    # ── Sauvegarde mire ───────────────────────────────────────────────────────

    def save_image_and_robot_state(self):
        """
        Sauvegarde atomique d'un couple (image, pose) pour la calibration mire.

        L'image est écrite dans data/mire/img_NNN.jpg.
        La pose ᴮT_O est ajoutée en fin de data/mire/cart_poses.csv sous la
        forme d'une ligne : index, t00, t01, ..., t33  (16 valeurs row-major).
        """
        if self.latest_image is None:
            rospy.logwarn("Pas d'image reçue — la caméra est-elle active ?")
            return
        if self.current_cartesian_pose is None:
            rospy.logwarn("Pas de pose reçue — le contrôleur est-il actif ?")
            return

        try:
            with self._lock:
                img  = self.latest_image.copy()
                pose = self.current_cartesian_pose.copy()
                idx  = self.mire_index
                self.mire_index += 1

            img_path = os.path.join(self.mire_dir, 'img_{:03d}.jpg'.format(idx))
            cv2.imwrite(img_path, img)

            # pose.flatten() donne les 16 valeurs row-major de ᴮT_O
            row = [idx] + pose.flatten().tolist()
            with open(self.cart_poses_file, 'a', newline='') as f:
                csv.writer(f).writerow(row)

            rospy.loginfo("Shot mire #%03d sauvegardé", idx)

        except Exception as e:
            rospy.logerr("save_image_and_robot_state : %s", e)

    # ── Boucle principale ─────────────────────────────────────────────────────

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        IntegVisionNode().run()
    except rospy.ROSInterruptException:
        pass
