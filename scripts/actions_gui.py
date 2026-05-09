#!/usr/bin/env python3
"""
GUI Tkinter de déclenchement de l'acquisition.

Publie sur /actions (std_msgs/Int32) :
  1 → shot mire  (une image + une pose)
  2 → toggle enregistrement trou (ON / OFF)
"""

import threading
import tkinter as tk

import rospy
from std_msgs.msg import Int32


class ActionsGui:
    def __init__(self):
        rospy.init_node('actions_gui', anonymous=False)

        # Publisher vers integ_vision_node
        self.pub = rospy.Publisher('/actions', Int32, queue_size=1)

        # État interne du bouton trou (True = enregistrement en cours)
        self.trou_active = False

        # ── Fenêtre Tkinter ────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("Acquisition — Peg-in-Hole")
        self.root.resizable(False, False)

        # Bouton 1 : déclenche un shot image+pose pour la calibration
        tk.Button(
            self.root, text="Shot mire", width=22, height=2,
            command=self._shot_mire
        ).pack(padx=30, pady=(20, 8))

        # Bouton 2 : démarre / arrête l'enregistrement continu du trou
        self.trou_btn = tk.Button(
            self.root, text="Start trou", width=22, height=2,
            command=self._toggle_trou
        )
        self.trou_btn.pack(padx=30, pady=8)

        # Bouton 3 : ferme la GUI et stoppe ROS
        tk.Button(
            self.root, text="Quit", width=22, height=2,
            command=self._quit
        ).pack(padx=30, pady=(8, 20))

        # Fermeture par la croix = même comportement que Quit
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

    # ── Callbacks boutons ──────────────────────────────────────────────

    def _shot_mire(self):
        """Envoie la valeur 1 → integ_vision_node sauvegarde image + pose."""
        self.pub.publish(Int32(data=1))
        rospy.loginfo("Shot mire envoyé")

    def _toggle_trou(self):
        """
        Envoie la valeur 2 → integ_vision_node bascule l'enregistrement continu.
        Met à jour l'apparence du bouton pour indiquer l'état actif/inactif.
        """
        self.pub.publish(Int32(data=2))
        self.trou_active = not self.trou_active
        if self.trou_active:
            # Rouge = enregistrement actif
            self.trou_btn.config(text="Stop trou", bg="#d9534f", fg="white")
        else:
            # Couleur système = enregistrement arrêté
            self.trou_btn.config(text="Start trou", bg=self.root.cget('bg'), fg="black")
        rospy.loginfo("Enregistrement trou : %s", "ON" if self.trou_active else "OFF")

    def _quit(self):
        """Ferme la GUI et demande l'arrêt du nœud ROS."""
        rospy.signal_shutdown("GUI fermée")
        self.root.destroy()

    # ── Boucle principale ──────────────────────────────────────────────

    def run(self):
        """
        Lance rospy.spin() dans un thread daemon (pour traiter les callbacks ROS)
        et démarre la boucle Tkinter dans le thread principal.
        Le thread daemon meurt automatiquement quand la GUI se ferme.
        """
        spin_thread = threading.Thread(target=rospy.spin, daemon=True)
        spin_thread.start()
        self.root.mainloop()


if __name__ == '__main__':
    ActionsGui().run()
