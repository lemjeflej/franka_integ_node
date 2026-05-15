# franka_integ_node — Projet INTEG · ECN

Insertion **peg-in-hole** autonome sur Franka FR3 avec commande hybride **vision/force**.
Validé en simulation Gazebo (ROS Noetic). Pipeline complet : acquisition → calibration → détection → servoing.

---

## Structure

```
franka_integ_node/
├── scripts/
│   ├── integ_vision_node.py          # nœud acquisition (palier 1)
│   ├── actions_gui.py                # GUI Tkinter → publie sur /actions
│   ├── interaction_matrix.py         # matrice L_s + estimation Z
│   └── integ_visual_servoing_node.py # nœud servoing IBVS (palier 6)
├── config/
│   ├── camera_intrinsics.yaml        # fx, fy, cx, cy
│   ├── hand_eye.yaml                 # ᴼT_C (4×4, calibration main-œil)
│   ├── servoing_params.yaml          # gains, seuils, vitesses
│   └── paths.yaml                    # chemins data/mire et data/trou
├── launch/
│   ├── acquisition.launch            # palier 1-2
│   └── servoing.launch               # palier 6
└── offline/                          # scripts offline, pas besoin de ROS
    ├── calibration/                  # étalonnage caméra (palier 3)
    │   ├── imgs/                     # images mire + cart_poses.csv
    │   ├── image.py                  # détection coins + Zhang
    │   └── main.py
    ├── hand-eye/                     # calibration ᴼT_C (palier 4)
    │   ├── cam_outil.py              # calcul par moyennes (Éq. 6)
    │   ├── cam_outil.yaml            # résultat calculé
    │   └── BTM.yaml                  # ᴮT_M (pose mire dans base)
    ├── hole-recog/                   # détection trou (palier 5)
    │   └── hole_detection.py         # pipeline HSV → detect(img) → (u,v,a)
    ├── validate_projection.py        # vérif reprojection
    └── requirements.txt
```

---

## Lancement

**Acquisition (palier 1-2)**
```bash
roslaunch franka_integ_sim cart_imp_integ_sim.launch
roslaunch franka_integ_node acquisition.launch
```

**Servoing (palier 6)**
```bash
roslaunch franka_integ_sim cart_imp_integ_sim_follow.launch
roslaunch franka_integ_node servoing.launch
```

**Calibration offline (paliers 3-4)**
```bash
cd offline && pip install -r requirements.txt
python3 calibration/main.py      # → fx, fy, cx, cy + ᶜT_M
python3 hand-eye/cam_outil.py    # → ᴼT_C dans hand-eye/cam_outil.yaml
```
Copier ensuite `cam_outil.yaml` → `config/hand_eye.yaml`.

**Validation détection trou (palier 5)**
```bash
python3 offline/hole-recog/hole_detection.py   # diaporama navigable sur data/trou/
```

---

## Machine à états du servoing

```
WAIT ──(trou détecté)──► ALIGN_XY ──(10 frames alignées)──► INSERT ──(F_z > seuil)──► DONE
       ◄──(trou perdu)──
```

| Paramètre       | Valeur              | Rôle                              |
|-----------------|---------------------|-----------------------------------|
| `u_star/v_star` | 371.3 / 180.4 px    | consigne visuelle XY              |
| `a_star`        | 6879 px²            | aire au déclenchement d'insertion |
| `Z_star`        | 0.14 m              | profondeur de référence           |
| `lambda_xy`     | 0.3                 | gain IBVS                         |
| `v_max`         | 0.01 m/s            | saturation vitesse                |
| `v_insertion`   | 0.02 m/s            | vitesse descente                  |
| `f_ext_z_max`   | 2.0 N (sim) / 5.0 N (réel) | seuil arrêt contact       |

---

## Topics clés

| Topic | Type | Direction |
|-------|------|-----------|
| `/camera/color/image_raw` | `sensor_msgs/Image` | entrée |
| `/franka_state_controller/franka_states` | `franka_msgs/FrankaState` | entrée |
| `/franka_state_controller/F_ext` | `geometry_msgs/WrenchStamped` | entrée |
| `/cart_vel_desired` | `geometry_msgs/TwistStamped` | sortie |
| `/actions` | `std_msgs/Int32` | entrée GUI (1=shot mire, 2=toggle trou) |
