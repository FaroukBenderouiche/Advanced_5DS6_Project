import math
import numpy as np

from geometry import (
    calculate_angle,
    calculate_heel_rise,
    calculate_knee_ratio,
    calculate_torso_lean,
    euclidean_distance,
    point_to_line_deviation,
)

MIN_VISIBILITY = 0.40



def point_xy(landmark, width=1.0, height=1.0):
    """Convertit un landmark en coordonnées (x, y)."""
    return (
        landmark.x * width if hasattr(landmark, "x") else landmark[0] * width,
        landmark.y * height if hasattr(landmark, "y") else landmark[1] * height,
    )


def classify_squat_depth(knee_angle, relative_hip_knee, femur_tibia_ratio=1.05):
    """
    Distingue avec précision les trois situations de profondeur demandées :
    1. Squat trop peu profond : "Descends un peu plus, tu n'es pas encore assez bas."
    2. Bonne profondeur : "Bonne profondeur, continue comme ça !"
    3. Squat trop profond : "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."

    Ajuste dynamiquement les seuils selon les proportions corporelles (ratio fémur/tibia).
    """
    if knee_angle is None or relative_hip_knee is None:
        return "UNKNOWN", "Mesures de profondeur indisponibles."

    # Normalisation du ratio fémur / tibia (base standard ~ 1.05)
    ratio = max(0.8, min(1.4, femur_tibia_ratio if femur_tibia_ratio is not None else 1.05))

    # Pour un utilisateur aux fémurs longs (ratio élevé), le bassin recule davantage,
    # le pli de hanche atteint le niveau du genou à un angle de genou légèrement plus fermé.
    # Pour des fémurs courts, l'angle au parallèle est légèrement plus ouvert.
    target_angle_min = 72.0 - 6.0 * (ratio - 1.05)
    target_angle_max = 98.0 - 8.0 * (ratio - 1.05)

    # 1. Squat trop profond (excessivement bas, flexion extrême ou hanche bien en dessous du genou)
    if knee_angle < (target_angle_min - 7.0) or (relative_hip_knee > 0.15 and knee_angle < 75.0):
        return "TOO_DEEP", "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."

    # 2. Bonne profondeur (pli de hanche au niveau ou légèrement sous le haut du genou)
    # Combinaison robuste : position verticale relative hanche/genou ET/OU angle calibré
    if (target_angle_min <= knee_angle <= target_angle_max) or (-0.07 <= relative_hip_knee <= 0.14 and knee_angle <= 102.0):
        return "CORRECT", "Bonne profondeur, continue comme ça !"

    # 3. Squat trop peu profond (l'utilisateur fléchit mais ne descend pas assez)
    if knee_angle > target_angle_max or relative_hip_knee < -0.07:
        return "TOO_SHALLOW", "Descends un peu plus, tu n'es pas encore assez bas."

    return "UNKNOWN", "Analyse de la profondeur en cours."


def evaluate_technique(landmarks, width, height, user_proportions=None):
    """
    Analyse biomécanique complète du squat :
    - Angle des genoux et des hanches (côté le plus fiable ou moyenne)
    - Proportions corporelles (fémur / tibia)
    - Position verticale relative hanche/genou normalisée
    - Évaluation adaptative de la profondeur
    - Alignement des genoux (détection du valgus du genou en vue frontale/oblique)
    - Inclinaison du tronc

    Retourne un dictionnaire complet de métriques.
    """
    result = {
        "knee_angle": None,
        "hip_angle": None,
        "trunk_lean": None,
        "relative_hip_knee": None,
        "femur_tibia_ratio": 1.05,
        "depth_category": None,
        "depth_message": None,
        "knee_valgus": False,
        "knee_valgus_message": None,
        "view_orientation": "SIDE",
        "view": "side",
        "primary_side": "left",
        "heel_rise": 0.0,
        "knee_ratio": 1.0,
        "errors": [],
    }

    if landmarks is None or len(landmarks) < 29:
        result["errors"].append("Pose non détectée.")
        return result

    if width <= 0 or height <= 0:
        result["errors"].append("Dimensions d'image invalides.")
        return result

    # MediaPipe joints :
    # Épaules : 11 (gauche), 12 (droite)
    # Hanches : 23 (gauche), 24 (droite)
    # Genoux  : 25 (gauche), 26 (droite)
    # Chevilles : 27 (gauche), 28 (droite)

    left_pts = [landmarks[11], landmarks[23], landmarks[25], landmarks[27]]
    right_pts = [landmarks[12], landmarks[24], landmarks[26], landmarks[28]]

    left_vis = [getattr(p, "visibility", 0.0) for p in left_pts]
    right_vis = [getattr(p, "visibility", 0.0) for p in right_pts]

    left_vis_mean = sum(left_vis) / len(left_vis)
    right_vis_mean = sum(right_vis) / len(right_vis)

    # 1. Orientation de la caméra (Profil, Oblique, Frontale)
    shoulder_w = euclidean_distance(landmarks[11], landmarks[12], width, height)
    hip_w = euclidean_distance(landmarks[23], landmarks[24], width, height)
    torso_len = euclidean_distance(landmarks[11], landmarks[23], width, height)

    if torso_len > 1e-4:
        aspect = max(shoulder_w, hip_w) / torso_len
        if aspect < 0.35:
            result["view_orientation"] = "SIDE"
        elif aspect < 0.85:
            result["view_orientation"] = "OBLIQUE"
        else:
            result["view_orientation"] = "FRONT"

    # 2. Sélection du côté de mesure primaire ou moyenne
    use_left = all(v >= MIN_VISIBILITY for v in left_vis[1:])  # hanche, genou, cheville
    use_right = all(v >= MIN_VISIBILITY for v in right_vis[1:])

    angles_knee = []
    angles_hip = []

    if use_left:
        ang_k_l = calculate_angle(
            point_xy(landmarks[23], width, height),
            point_xy(landmarks[25], width, height),
            point_xy(landmarks[27], width, height),
        )
        if ang_k_l is not None:
            angles_knee.append((ang_k_l, left_vis_mean, "left"))

        ang_h_l = calculate_angle(
            point_xy(landmarks[11], width, height),
            point_xy(landmarks[23], width, height),
            point_xy(landmarks[25], width, height),
        )
        if ang_h_l is not None:
            angles_hip.append(ang_h_l)

    if use_right:
        ang_k_r = calculate_angle(
            point_xy(landmarks[24], width, height),
            point_xy(landmarks[26], width, height),
            point_xy(landmarks[28], width, height),
        )
        if ang_k_r is not None:
            angles_knee.append((ang_k_r, right_vis_mean, "right"))

        ang_h_r = calculate_angle(
            point_xy(landmarks[12], width, height),
            point_xy(landmarks[24], width, height),
            point_xy(landmarks[26], width, height),
        )
        if ang_h_r is not None:
            angles_hip.append(ang_h_r)

    if not angles_knee:
        result["errors"].append("Angle du genou impossible à mesurer avec certitude.")
        return result

    # Calcul de l'angle du genou représentatif
    if len(angles_knee) == 1:
        primary_knee_angle = angles_knee[0][0]
        result["primary_side"] = angles_knee[0][2]
    else:
        # Si les deux côtés sont visibles : pondérer ou moyenner
        primary_knee_angle = sum(a[0] for a in angles_knee) / len(angles_knee)
        result["primary_side"] = "left" if left_vis_mean >= right_vis_mean else "right"

    result["knee_angle"] = primary_knee_angle

    if angles_hip:
        result["hip_angle"] = sum(angles_hip) / len(angles_hip)

    # 3. Proportions corporelles et position verticale relative hanche/genou
    side_idx = 0 if result["primary_side"] == "left" else 1
    hip_pt = landmarks[23 if side_idx == 0 else 24]
    knee_pt = landmarks[25 if side_idx == 0 else 26]
    ankle_pt = landmarks[27 if side_idx == 0 else 28]

    femur_len = euclidean_distance(hip_pt, knee_pt, width, height)
    tibia_len = euclidean_distance(knee_pt, ankle_pt, width, height)

    if tibia_len > 1e-4:
        ratio = femur_len / tibia_len
        result["femur_tibia_ratio"] = ratio
    else:
        ratio = 1.05

    # Si l'utilisateur a des proportions calibrées transmises
    if user_proportions and "femur_tibia_ratio" in user_proportions:
        ratio = user_proportions["femur_tibia_ratio"]

    # Position verticale relative normalisée par la longueur du tibia :
    # En coordonnées image : y grandit vers le bas.
    # En position debout : hanche plus haute que genou -> hip_pt.y < knee_pt.y -> négatif (~ -1.0)
    # Au parallèle : la hanche descend au niveau de l'articulation du genou -> hip_pt.y ~= knee_pt.y -> ~ 0.0
    # En dessous de la parallèle : hip_pt.y > knee_pt.y -> positif (> 0.0)
    tibia_y_span = max(abs((ankle_pt.y - knee_pt.y) * height), 1e-4)
    relative_hip_knee = ((hip_pt.y - knee_pt.y) * height) / tibia_y_span
    result["relative_hip_knee"] = relative_hip_knee

    # Classification de la profondeur
    depth_cat, depth_msg = classify_squat_depth(primary_knee_angle, relative_hip_knee, ratio)
    result["depth_category"] = depth_cat
    result["depth_message"] = depth_msg

    # 4. Alignement des genoux (ratio écartement genoux / chevilles)
    knee_ratio_val = calculate_knee_ratio(landmarks)
    result["knee_ratio"] = knee_ratio_val

    # Uniquement évaluable de manière fiable lorsque la vue n'est pas strictement de profil sagittal
    if result["view_orientation"] in ("FRONT", "OBLIQUE"):
        left_k = landmarks[25]
        right_k = landmarks[26]
        left_a = landmarks[27]
        right_a = landmarks[28]

        # Visibilité suffisante des deux genoux et chevilles
        if (
            min(
                getattr(left_k, "visibility", 0.0),
                getattr(right_k, "visibility", 0.0),
                getattr(left_a, "visibility", 0.0),
                getattr(right_a, "visibility", 0.0),
            )
            >= 0.35
        ):
            knee_separation = abs(left_k.x - right_k.x) * width
            ankle_separation = abs(left_a.x - right_a.x) * width

            # Si les chevilles sont écartées normalement mais que les genoux se rapprochent excessivement
            if ankle_separation > 20:
                alignment_ratio = knee_separation / ankle_separation
                # Si les genoux rentrent fortement à l'intérieur par rapport aux pieds
                if (alignment_ratio < 0.70 or knee_ratio_val < 0.75) and primary_knee_angle < 135:
                    result["knee_valgus"] = True
                    result["knee_valgus_message"] = (
                        "Attention à l'alignement des genoux : pousse tes genoux vers l'extérieur."
                    )

    # 5. Décollement des talons (heel rise normalisé par le tibia)
    if len(landmarks) >= 33:
        if result["primary_side"] == "left":
            heel_pt = landmarks[29]
            foot_pt = landmarks[31]
            kn_pt = landmarks[25]
            ank_pt = landmarks[27]
        else:
            heel_pt = landmarks[30]
            foot_pt = landmarks[32]
            kn_pt = landmarks[26]
            ank_pt = landmarks[28]

        result["heel_rise"] = calculate_heel_rise(heel_pt, foot_pt, kn_pt, ank_pt)

    # 6. Inclinaison approximative du tronc
    sh_mid_x = (landmarks[11].x + landmarks[12].x) * width / 2.0
    sh_mid_y = (landmarks[11].y + landmarks[12].y) * height / 2.0
    hp_mid_x = (landmarks[23].x + landmarks[24].x) * width / 2.0
    hp_mid_y = (landmarks[23].y + landmarks[24].y) * height / 2.0

    dx = sh_mid_x - hp_mid_x
    dy = sh_mid_y - hp_mid_y

    result["trunk_lean"] = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-8))
    result["view"] = "front" if result["view_orientation"] == "FRONT" else "side"

    return result
