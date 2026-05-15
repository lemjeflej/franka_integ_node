#!/usr/bin/env python3
"""
GUI de déclenchement de l'acquisition — Palier 5.

Rôle dans le pipeline
─────────────────────
Ce nœud est la télécommande de l'opérateur.  Il publie des entiers sur
le topic /actions, que integ_vision_node.py interprète :

  1 → "shot mire"  : capture une image + la pose ᴮT_O pour la calibration
  2 → "toggle trou": démarre / arrête l'enregistrement continu des images
                     du trou (dataset pour régler la détection)

Threading Tkinter / ROS
────────────────────────
Tkinter exige que sa boucle d'événements (mainloop) tourne dans le thread
principal.  ROS exige que rospy.spin() tourne pour traiter les callbacks
entrants (ici aucun, mais la connexion au master doit rester vivante).

Solution : on lance rospy.spin() dans un thread daemon secondaire.
  - "daemon=True" signifie que ce thread est tué automatiquement quand
    le thread principal (Tkinter) se termine — pas de zombie.
  - mainloop() bloque le thread principal jusqu'à la fermeture de la fenêtre.
"""

import threading
import tkinter as tk

import rospy
from std_msgs.msg import Int32


class ActionsGui:

    def __init__(self):
        rospy.init_node('actions_gui', anonymous=False)

        # Publisher vers integ_vision_node — queue_size=1 : on ne garde que
        # le dernier message si le subscriber est lent (commandes GUI).
        self.pub = rospy.Publisher('/actions', Int32, queue_size=1)

        # État interne du bouton trou (True = enregistrement actif)
        # Sert uniquement à mettre à jour l'apparence du bouton côté GUI.
        self.trou_active = False

        # ── Construction de la fenêtre ─────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("Acquisition — Peg-in-Hole")
        self.root.resizable(False, False)

        # Bouton 1 : déclenche un shot image+pose pour la calibration hand-eye
        tk.Button(
            self.root, text="Shot mire", width=22, height=2,
            command=self._shot_mire
        ).pack(padx=30, pady=(20, 8))

        # Bouton 2 : démarre / arrête l'enregistrement continu du trou.
        # Son apparence change (rouge = actif) pour indiquer l'état courant.
        self.trou_btn = tk.Button(
            self.root, text="Start trou", width=22, height=2,
            command=self._toggle_trou
        )
        self.trou_btn.pack(padx=30, pady=8)

        # Bouton 3 : ferme proprement la GUI et arrête le nœud ROS
        tk.Button(
            self.root, text="Quit", width=22, height=2,
            command=self._quit
        ).pack(padx=30, pady=(8, 20))

        # Fermeture par la croix de la fenêtre = même comportement que Quit
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

    # ── Callbacks boutons ──────────────────────────────────────────────────────

    def _shot_mire(self):
        """Envoie la valeur 1 → integ_vision_node sauvegarde image + pose."""
        self.pub.publish(Int32(data=1))
        rospy.loginfo("Shot mire envoyé")

    def _toggle_trou(self):
        """
        Bascule l'enregistrement continu ON/OFF.

        Envoie la valeur 2 à integ_vision_node qui inverse son flag
        trou_recording.  La GUI reflète l'état local (rouge = actif).
        """
        self.pub.publish(Int32(data=2))
        self.trou_active = not self.trou_active
        if self.trou_active:
            # Rouge = enregistrement actif (visible à l'opérateur)
            self.trou_btn.config(text="Stop trou", bg="#d9534f", fg="white")
        else:
            # Couleur système = enregistrement arrêté
            self.trou_btn.config(text="Start trou",
                                 bg=self.root.cget('bg'), fg="black")
        rospy.loginfo("Enregistrement trou : %s",
                      "ON" if self.trou_active else "OFF")

    def _quit(self):
        """Ferme la GUI et demande l'arrêt du nœud ROS."""
        rospy.signal_shutdown("GUI fermée")
        self.root.destroy()

    # ── Boucle principale ──────────────────────────────────────────────────────

    def run(self):
        """
        Lance rospy.spin() dans un thread daemon puis démarre Tkinter.

        L'ordre est important : spin doit être lancé avant mainloop pour que
        le nœud soit opérationnel dès l'ouverture de la fenêtre.
        """
        spin_thread = threading.Thread(target=rospy.spin, daemon=True)
        spin_thread.start()
        self.root.mainloop()   # bloque ici jusqu'à la fermeture de la fenêtre


if __name__ == '__main__':
    ActionsGui().run()
