# franka_integ_node
Example of ROS nodes for INTEG project at Centrale Nantes

---

## Modifications étudiantes — Palier 1 (acquisition)

Ce README documente les ajouts et compléments apportés au package fourni.
Les modifications dans le code sont identifiées par les marqueurs `# [AJOUT]` et `# [COMPLÉTÉ]`.

### Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| `scripts/actions_gui.py` | Interface Tkinter avec 3 boutons (Shot mire / Start-Stop trou / Quit), publie sur `/actions` |
| `config/paths.yaml` | Chemins de sortie configurables (`data/mire`, `data/trou`), relatifs à la racine du workspace |
| `config/camera_intrinsics.yaml` | Paramètres intrinsèques caméra (palier 3) |
| `config/hand_eye.yaml` | Calibration main-œil ᴼT_C (palier 4) |
| `config/servoing_params.yaml` | Gains, seuils et vitesses du servoing (palier 6) |
| `launch/acquisition.launch` | Lance `integ_vision_node` + `actions_gui` avec chargement des params |
| `launch/servoing.launch` | Lance `integ_visual_servoing_node` avec chargement des configs |

### Modifications dans `scripts/integ_vision_node.py`

Le template fourni contenait la structure de la classe et quelques méthodes partiellement implémentées. Les complétions apportées sont les suivantes.

**Imports** — ajout de `csv`, `threading`, `numpy`, `rospkg` et `Int32` (nécessaires pour l'implémentation).

**`__init__`** — trois blocs ajoutés :
- Variables d'état pour l'enregistrement continu (`trou_recording`, `trou_index`, `mire_index`, `_lock`). Le `threading.Lock` protège les variables partagées entre les callbacks caméra et les callbacks GUI qui tournent dans des threads différents.
- Résolution dynamique des chemins de sortie via `rospkg.RosPack()` et `rospy.get_param()` — remplace le chemin hardcodé `/home/khawarizzmi/...` du template. Les valeurs viennent de `config/paths.yaml` chargé dans le launchfile.
- Abonnements aux trois topics : `/franka_state_controller/franka_states`, `/camera/color/image_raw`, `/actions`.

**`cart_states_callback`** — `print('TO DO')` remplacé. `O_T_EE` est fourni par Franka en **column-major** sur 16 floats ; on applique `.reshape(4,4).T` pour obtenir la matrice homogène ᴮT_O standard (row-major).

**`actions_callback`** — `print('TO DO')` remplacé. Valeur `1` → appel de `save_image_and_robot_state()` ; valeur `2` → bascule du flag `trou_recording`.

**`image_callback`** — le corps du `try` existant est conservé. Un bloc est ajouté après la conversion : si `trou_recording` est actif, chaque frame est sauvegardée sous `img_t_NNNNN.jpg`. L'incrémentation de l'index et la lecture du flag se font sous lock ; l'écriture disque se fait hors lock pour ne pas retarder les autres callbacks.

**`save_image_and_robot_state`** — `print('TO DO')` remplacé. Sauvegarde l'image en `img_NNN.jpg` et ajoute une ligne dans `cart_poses.csv` (index + 16 valeurs de ᴮT_O row-major).

**`_next_mire_index` / `_next_trou_index`** — deux méthodes ajoutées. Elles scannent les fichiers déjà présents dans les dossiers de sortie et retournent `max(indices) + 1`, ce qui permet de reprendre une session d'acquisition sans écraser les images existantes.

### Modifications dans `CMakeLists.txt` et `package.xml`

- Ajout de la dépendance `franka_msgs` (nécessaire pour `FrankaState`).
- Ajout des nouveaux scripts dans `catkin_install_python` (`actions_gui.py`, `hole_detection.py`, `interaction_matrix.py`).
