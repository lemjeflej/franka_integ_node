#!/usr/bin/env python3

# [AJOUT] imports manquants pour numpy, threading, config et modules locaux
import os
import sys
import threading

import numpy as np
import rospy
import rospkg
import yaml
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaState
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image, JointState

# [AJOUT] modules locaux de détection et de matrice d'interaction
sys.path.insert(0, os.path.dirname(__file__))
from hole_detection import detect
from interaction_matrix import compute_Ls, estimate_Z


class IntegVisualServoingNode:
    def __init__(self):
        # Initialize the node
        rospy.init_node('integ_visual_servoing_node', anonymous=True)

        # Subscribers
        rospy.Subscriber('/camera/color/image_raw', Image, self.image_callback)
        rospy.Subscriber('/franka_state_controller/joint_states', JointState, self.joint_states_callback)
        rospy.Subscriber('/franka_state_controller/franka_states', FrankaState, self.cart_states_callback)

        # Publisher
        self.cart_vel_pub = rospy.Publisher('/cart_vel_desired', TwistStamped, queue_size=10)

        # Rate of the loop
        self.rate = rospy.Rate(10)

        self.bridge = CvBridge()
        self.latest_image = None
        self.current_joint_positions = None
        self.current_cartesian_pose = None

        # [AJOUT] chargement des configs depuis les fichiers yaml du package
        pkg = rospkg.RosPack().get_path('franka_integ_node')

        with open(os.path.join(pkg, 'config', 'camera_intrinsics.yaml')) as f:
            d = yaml.safe_load(f)
        self.fx = d['fx']
        self.fy = d['fy']
        self.cx = d['cx']
        self.cy = d['cy']

        with open(os.path.join(pkg, 'config', 'hand_eye.yaml')) as f:
            d = yaml.safe_load(f)
        # Matrice ᴼT_C (4×4) : exprime la caméra dans le repère outil
        self.O_T_C = np.array(d['matrix'])

        with open(os.path.join(pkg, 'config', 'servoing_params.yaml')) as f:
            p = yaml.safe_load(f)
        self.u_star   = p['u_star']       # consigne u (pixels)
        self.v_star   = p['v_star']       # consigne v (pixels)
        self.a_star   = p['a_star']       # consigne aire (pixels²)
        self.Z_star   = p['Z_star']       # profondeur de référence (m)
        self.lam_xy   = p['lambda_xy']    # gain erreur position
        self.lam_a    = p['lambda_a']     # gain erreur aire
        self.v_max    = p['v_max']        # vitesse max (m/s) — sécurité
        self.f_max    = p['f_ext_z_max']  # force Z max avant arrêt (N)
        self.v_ins    = p['v_insertion']  # vitesse de descente en insertion (m/s)
        self.eps_px   = p['eps_px']       # tolérance d'alignement (pixels)
        self.n_frames = p['n_frames']     # nb frames consécutives pour valider l'alignement

        # [AJOUT] variables d'état pour la machine à états (IBVS → alignement → insertion)
        self.f_ext_z    = 0.0             # composante Z de la force externe (N)
        self._lock      = threading.Lock()  # protège latest_image et current_cartesian_pose
        self._aligned   = 0               # compteur de frames consécutives alignées
        self._inserting = False           # True une fois l'alignement validé

        # [AJOUT] sécurité : publie v=0 à l'arrêt du nœud (évite une commande résiduelle)
        rospy.on_shutdown(self._stop)

        # [AJOUT] publie v=0 au démarrage avant que la boucle commence
        self._publish(0.0, 0.0, 0.0)

        rospy.loginfo("integ_visual_servoing_node prêt — u*=%.1f v*=%.1f a*=%.0f",
                      self.u_star, self.v_star, self.a_star)

    def joint_states_callback(self, msg):
        self.current_joint_positions = msg.position  # Tuple of joint positions

    def cart_states_callback(self, msg):
        # Store the current Cartesian pose of the robot
        pose = msg.O_T_EE
        self.current_cartesian_pose = (
            pose[0], pose[1], pose[2], pose[3],
            pose[4], pose[5], pose[6], pose[7],
            pose[8], pose[9], pose[10], pose[11],
            pose[12], pose[13], pose[14], pose[15]
        )
        # [AJOUT] extraction de la force externe Z et mise à jour thread-safe
        f_z = abs(msg.O_F_ext_hat_K[2])
        with self._lock:
            self.f_ext_z = f_z

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV image and store it
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            rospy.logerr(f"Failed to process image: {e}")

    # [AJOUT] helper de publication avec clampage de vitesse
    def _publish(self, vx, vy, vz):
        """Publie une consigne TwistStamped en clampant la norme à v_max."""
        norm = np.linalg.norm([vx, vy, vz])
        if norm > self.v_max:
            scale = self.v_max / norm
            vx, vy, vz = vx * scale, vy * scale, vz * scale

        twist_msg = TwistStamped()
        twist_msg.header.stamp = rospy.Time.now()
        twist_msg.twist.linear.x = float(vx)
        twist_msg.twist.linear.y = float(vy)
        twist_msg.twist.linear.z = float(vz)
        twist_msg.twist.angular.x = 0.0
        twist_msg.twist.angular.y = 0.0
        twist_msg.twist.angular.z = 0.0
        self.cart_vel_pub.publish(twist_msg)

    # [AJOUT] callback d'arrêt ROS : publie un Twist nul pour ne pas laisser une commande active
    def _stop(self):
        self.cart_vel_pub.publish(TwistStamped())

    def run(self):
        # Main control loop running at a fixed frequency (self.rate)
        while not rospy.is_shutdown():
            if self.latest_image is None or self.current_cartesian_pose is None:
                self.rate.sleep()
                continue

            ##############################
            # Develop your custom code here
            ##############################

            # [AJOUT] Snapshot thread-safe des données capteurs
            with self._lock:
                img   = self.latest_image.copy()
                f_z   = self.f_ext_z
            # O_T_EE est column-major → reshape(4,4).T pour matrice homogène ᴮT_O standard
            B_T_O = np.array(self.current_cartesian_pose).reshape(4, 4).T

            # [AJOUT] Phase 1 : insertion verrouillée (descente boucle ouverte)
            # Une fois l'alignement validé, on descend sans IBVS jusqu'à contact
            if self._inserting:
                rospy.loginfo_throttle(1.0, "Insertion en cours (verrouillée)")
                self._publish(0.0, 0.0, -self.v_ins)
                self.rate.sleep()
                continue

            # [AJOUT] Sécurité force — uniquement hors insertion (le contact est normal pendant la descente)
            if f_z > self.f_max:
                rospy.logwarn_throttle(1.0, "F_ext_z=%.1f N > %.1f N — stop", f_z, self.f_max)
                self._publish(0.0, 0.0, 0.0)
                self.rate.sleep()
                continue

            # [AJOUT] Détection du trou
            result = detect(img)

            # [AJOUT] Phase 2 : trou non visible → descente boucle ouverte
            if result is None:
                self._aligned = 0
                self._publish(0.0, 0.0, -self.v_ins)
                rospy.loginfo_throttle(1.0, "Trou non detecte — boucle ouverte")
                self.rate.sleep()
                continue

            # [AJOUT] Phase 3 : IBVS — trou visible, calcul de l'erreur
            u, v, a = result
            # Coordonnées image normalisées (pour la matrice d'interaction)
            x = (u - self.cx) / self.fx
            y = (v - self.cy) / self.fy

            # Erreur visuelle e = s - s* sur les 3 features [u, v, a]
            e = np.array([u - self.u_star,
                          v - self.v_star,
                          a - self.a_star])

            # Critère d'alignement : |e_u| < eps ET |e_v| < eps pendant n_frames consécutives
            if abs(e[0]) < self.eps_px and abs(e[1]) < self.eps_px:
                self._aligned += 1
            else:
                self._aligned = 0  # réinitialise si l'alignement est perdu

            if self._aligned >= self.n_frames:
                rospy.loginfo("Alignement valide (%d frames) — debut insertion", self.n_frames)
                self._inserting = True
                self._publish(0.0, 0.0, -self.v_ins)
                self.rate.sleep()
                continue

            # [AJOUT] Calcul IBVS : ᶜv_C = -Ls⁻¹ · Λ · e
            Z  = estimate_Z(a, self.a_star, self.Z_star)
            Ls = compute_Ls(x, y, a, Z, self.fx, self.fy)
            # Matrice de gain diagonale : gains séparés pour xy et aire
            Lambda = np.diag([self.lam_xy, self.lam_xy, self.lam_a])

            try:
                v_C = -np.linalg.inv(Ls) @ Lambda @ e
            except np.linalg.LinAlgError:
                # Ls singulière (cas dégénéré) → on attend la prochaine frame
                self._publish(0.0, 0.0, 0.0)
                self.rate.sleep()
                continue

            # [AJOUT] Changement de repère : ᴮv_C = ᴮR_C · ᶜv_C
            # ᴮT_C = ᴮT_O · ᴼT_C  →  on en extrait la rotation ᴮR_C
            B_T_C = B_T_O @ self.O_T_C
            B_R_C = B_T_C[:3, :3]
            v_B   = B_R_C @ v_C  # vitesse exprimée dans le repère de base

            self._publish(v_B[0], v_B[1], v_B[2])
            rospy.loginfo_throttle(0.5,
                "IBVS e=[%+.1f %+.1f %+.0f]  v_B=[%+.3f %+.3f %+.3f]  Z=%.3f",
                e[0], e[1], e[2], v_B[0], v_B[1], v_B[2], Z)

            self.rate.sleep()


if __name__ == '__main__':
    try:
        node = IntegVisualServoingNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
