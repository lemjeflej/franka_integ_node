#!/usr/bin/env python3

# [AJOUT] imports manquants pour csv, threading, numpy, rospkg et Int32
import csv
import os
import threading
import time

import cv2
import numpy as np
import rospy
import rospkg
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaState
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, Int32

class IntegVisionNode:
    def __init__(self):
        # Initialize the node
        rospy.init_node('integ_vision_node', anonymous=True)

        # Init variables
        self.bridge = CvBridge()
        self.latest_image = None
        self.current_cartesian_pose = None

        # [AJOUT] variables pour l'enregistrement continu et la protection des accès concurrents
        self.trou_recording = False
        self.trou_index     = 0
        self.mire_index     = 0
        self._lock          = threading.Lock()  # protège les variables partagées entre callbacks

        # [AJOUT] résolution dynamique des chemins via rospkg + params (évite le hardcoding)
        # rospkg donne le chemin absolu du package dans le workspace
        pkg_path = rospkg.RosPack().get_path('franka_integ_node')
        # Remonte 2 niveaux : franka_integ_node → src → racine workspace
        ws_root = os.path.abspath(os.path.join(pkg_path, '..', '..'))

        # Chemins lus depuis config/paths.yaml (chargé via rosparam dans le launchfile)
        mire_rel = rospy.get_param('~mire_dir', 'data/mire')
        trou_rel = rospy.get_param('~trou_dir', 'data/trou')
        self.mire_dir = os.path.join(ws_root, mire_rel)
        self.trou_dir = os.path.join(ws_root, trou_rel)

        # Define the folder to save images
        os.makedirs(self.mire_dir, exist_ok=True)
        os.makedirs(self.trou_dir, exist_ok=True)

        # [AJOUT] reprend l'indexation là où on s'était arrêté (évite d'écraser les anciennes images)
        self.mire_index = self._next_mire_index()
        self.trou_index = self._next_trou_index()

        # Define the file to save Cartesian poses
        self.cart_poses_file = os.path.join(self.mire_dir, "cart_poses.csv")
        # [AJOUT] crée le header uniquement si le fichier n'existe pas encore
        if not os.path.exists(self.cart_poses_file):
            with open(self.cart_poses_file, 'w', newline='') as f:
                # 17 colonnes : index + 16 valeurs de ᴮT_O (row-major)
                header = ['index'] + ['t{}{}'.format(i, j) for i in range(4) for j in range(4)]
                csv.writer(f).writerow(header)

        # [AJOUT] abonnements aux topics caméra, robot et commandes GUI
        rospy.Subscriber('/franka_state_controller/franka_states',
                         FrankaState, self.cart_states_callback)
        rospy.Subscriber('/camera/color/image_raw',
                         Image, self.image_callback)
        rospy.Subscriber('/actions',
                         Int32, self.actions_callback)

        rospy.loginfo("integ_vision_node prêt  mire=%s  trou=%s",
                      self.mire_dir, self.trou_dir)

    def actions_callback(self, msg):
        # Activate fonctions (e.g. launch self.save_image_and_robot_state() to record a single image+pose)
        # [COMPLÉTÉ]
        if msg.data == 1:
            # Mode mire : un shot image + pose
            self.save_image_and_robot_state()
        elif msg.data == 2:
            # Mode trou : bascule l'enregistrement continu ON/OFF
            with self._lock:
                self.trou_recording = not self.trou_recording
                state = self.trou_recording
            rospy.loginfo("Enregistrement trou : %s", "ON" if state else "OFF")

    def cart_states_callback(self, msg):
        # Store the current Cartesian pose of the robot
        # [COMPLÉTÉ] O_T_EE est column-major (16 floats) → reshape(4,4).T pour matrice homogène standard ᴮT_O
        pose = np.array(msg.O_T_EE).reshape(4, 4).T
        with self._lock:
            self.current_cartesian_pose = pose

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image and store it
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            rospy.logerr(f"Failed to process image: {e}")
            return

        # [AJOUT] enregistrement continu du trou : sauvegarde chaque frame si actif
        with self._lock:
            self.latest_image = img.copy()
            recording = self.trou_recording
            if recording:
                idx = self.trou_index
                self.trou_index += 1  # incrémente sous lock pour éviter les doublons

        # Sauvegarde hors du lock pour ne pas bloquer les autres callbacks
        if recording:
            path = os.path.join(self.trou_dir, 'img_t_{:05d}.jpg'.format(idx))
            cv2.imwrite(path, img)

    # [AJOUT] helpers pour reprendre l'indexation sans écraser les fichiers existants
    def _next_mire_index(self):
        """Retourne le prochain index libre pour les images mire (img_NNN.jpg)."""
        files = [f for f in os.listdir(self.mire_dir)
                 if f.startswith('img_') and not f.startswith('img_t_') and f.endswith('.jpg')]
        if not files:
            return 0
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
        if not files:
            return 0
        indices = []
        for f in files:
            try:
                indices.append(int(f[6:11]))  # extrait NNNNN depuis img_t_NNNNN.jpg
            except ValueError:
                pass
        return max(indices) + 1 if indices else 0

    def save_image_and_robot_state(self):
        if self.latest_image is None:
            rospy.logwarn("No image received yet. Camera might not be active.")
            return

        if self.current_cartesian_pose is None:
            rospy.logwarn("No Cartesian pose received yet. Robot might not be active.")
            return

        try:
            # Save the image & Save the Cartesian pose to the file
            # [COMPLÉTÉ]
            with self._lock:
                img  = self.latest_image.copy()
                pose = self.current_cartesian_pose.copy()
                idx  = self.mire_index
                self.mire_index += 1

            # Sauvegarde image au format img_NNN.jpg (zero-padded sur 3 chiffres)
            img_path = os.path.join(self.mire_dir, 'img_{:03d}.jpg'.format(idx))
            cv2.imwrite(img_path, img)

            # Sauvegarde pose : index + 16 valeurs row-major de ᴮT_O
            row = [idx] + pose.flatten().tolist()
            with open(self.cart_poses_file, 'a', newline='') as f:
                csv.writer(f).writerow(row)

            rospy.loginfo("Shot mire #%03d sauvegardé", idx)

        except Exception as e:
            rospy.logerr(f"Failed to save image or robot state: {e}")

    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        node = IntegVisionNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
