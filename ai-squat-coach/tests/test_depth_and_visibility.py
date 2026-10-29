import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera_quality import check_camera_quality
from technique_evaluator import classify_squat_depth, evaluate_technique
from rep_validator import RepValidator


class MockLandmark:
    def __init__(self, x, y, z=0.0, visibility=0.9, presence=0.9):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.visibility = float(visibility)
        self.presence = float(presence)


def build_pose_landmarks(
    hip_knee_y_diff=-0.22,
    knee_valgus_ratio=1.0,
    orientation="SIDE",
    visibility=0.9,
    override_indices=None,
):
    """
    Génère un squelette synthétique MediaPipe (33 points) pour les tests unitaires.
    Simule la cinématique biomécanique réelle du squat :
    - En descendant, le genou avance légèrement (x augmente) et la hanche recule (x diminue).
    - Permet de faire varier précisément la profondeur, le valgus, l'orientation et la visibilité.
    """
    landmarks = [MockLandmark(0.5, 0.5, visibility=visibility) for _ in range(33)]

    is_side = orientation == "SIDE"
    shoulder_spacing = 0.05 if is_side else 0.18
    hip_spacing = 0.04 if is_side else 0.16
    ankle_spacing = 0.04 if is_side else 0.20
    knee_spacing = ankle_spacing * knee_valgus_ratio

    # Flexion biomécanique dans le plan sagittal :
    # Debout : hip_knee_y_diff ~ -0.22 (hanche au-dessus du genou)
    # Parallèle : hip_knee_y_diff ~ 0.0 (hanche au niveau du genou)
    # Trop bas : hip_knee_y_diff ~ +0.08 (hanche sous le genou)
    t = (hip_knee_y_diff - (-0.22)) / (0.08 - (-0.22))
    t = max(0.0, min(1.3, t))

    knee_x_offset = 0.05 * t
    hip_x_offset = -0.12 * t

    # Épaules (y ~ 0.20)
    landmarks[11] = MockLandmark(0.5 - shoulder_spacing / 2 + hip_x_offset * 0.4, 0.20, visibility=visibility)
    landmarks[12] = MockLandmark(0.5 + shoulder_spacing / 2 + hip_x_offset * 0.4, 0.20, visibility=visibility)

    # Genoux fixes en y (y ~ 0.72)
    knee_y = 0.72
    landmarks[25] = MockLandmark(0.5 - knee_spacing / 2 + knee_x_offset, knee_y, visibility=visibility)
    landmarks[26] = MockLandmark(0.5 + knee_spacing / 2 + knee_x_offset, knee_y, visibility=visibility)

    # Chevilles (y ~ 0.92) -> tibia length ~ 0.20
    ankle_y = 0.92
    landmarks[27] = MockLandmark(0.5 - ankle_spacing / 2, ankle_y, visibility=visibility)
    landmarks[28] = MockLandmark(0.5 + ankle_spacing / 2, ankle_y, visibility=visibility)

    # Hanches : y dépend de hip_knee_y_diff
    hip_y = knee_y + hip_knee_y_diff
    landmarks[23] = MockLandmark(0.5 - hip_spacing / 2 + hip_x_offset, hip_y, visibility=visibility)
    landmarks[24] = MockLandmark(0.5 + hip_spacing / 2 + hip_x_offset, hip_y, visibility=visibility)

    if override_indices:
        for idx, pt in override_indices.items():
            landmarks[idx] = pt

    return landmarks


# ============================================================
# 1. Tests de classification de la profondeur
# ============================================================

def test_depth_classification_too_shallow():
    # Angle 115°, hanche bien au-dessus du genou (ratio négatif important)
    cat, msg = classify_squat_depth(115.0, -0.20, femur_tibia_ratio=1.05)
    assert cat == "TOO_SHALLOW"
    assert "Descends un peu plus" in msg


def test_depth_classification_correct():
    # Angle 88°, hanche au niveau de la rotule (ratio ~ 0.0)
    cat, msg = classify_squat_depth(88.0, 0.02, femur_tibia_ratio=1.05)
    assert cat == "CORRECT"
    assert "Bonne profondeur" in msg


def test_depth_classification_too_deep():
    # Angle 58°, hanche très basse sous le genou (ratio positif élevé)
    cat, msg = classify_squat_depth(58.0, 0.22, femur_tibia_ratio=1.05)
    assert cat == "TOO_DEEP"
    assert "Tu es descendu un peu trop bas" in msg


def test_depth_classification_body_proportions():
    # Fémurs longs (ratio 1.25) : un angle de 76° avec hanche au niveau du genou est correct
    cat_long, _ = classify_squat_depth(76.0, 0.02, femur_tibia_ratio=1.25)
    assert cat_long == "CORRECT"

    # Fémurs courts (ratio 0.88) : un angle de 98° avec hanche au niveau du genou est correct
    cat_short, _ = classify_squat_depth(98.0, 0.00, femur_tibia_ratio=0.88)
    assert cat_short == "CORRECT"


# ============================================================
# 2. Tests de visibilité et qualité de cadrage caméra
# ============================================================

def test_camera_quality_legs_not_visible():
    # Jambes occultées (faible visibilité) alors que le haut du corps est visible
    landmarks = build_pose_landmarks(visibility=0.9)
    for idx in [23, 24, 25, 26, 27, 28]:
        landmarks[idx].visibility = 0.15

    ready, msg = check_camera_quality(landmarks, 640, 480)
    assert not ready
    assert "Je ne vois pas suffisamment tes jambes" in msg


def test_camera_quality_out_of_frame():
    # Pieds hors du cadre (y > 0.99)
    landmarks = build_pose_landmarks(
        override_indices={27: MockLandmark(0.5, 1.05, visibility=0.95)}
    )
    ready, msg = check_camera_quality(landmarks, 640, 480)
    assert not ready
    assert "Place ton corps entièrement dans le cadre" in msg


def test_camera_quality_low_lighting_frame():
    landmarks = build_pose_landmarks(visibility=0.9)
    # Image trop sombre (moyenne < 30)
    dark_frame = np.zeros((480, 640, 3), dtype=np.uint8) + 15
    ready, msg = check_camera_quality(landmarks, 640, 480, frame=dark_frame)
    assert not ready
    assert "Améliore légèrement l'éclairage" in msg


def test_camera_quality_blurry_frame():
    landmarks = build_pose_landmarks(visibility=0.9)
    # Image uniforme / totalement floue (variance laplacienne = 0)
    blurry_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    ready, msg = check_camera_quality(landmarks, 640, 480, frame=blurry_frame)
    assert not ready
    assert "Améliore légèrement l'éclairage" in msg


def test_camera_quality_frontal_camera_angle_guidance():
    # Vue strictement de face (largeur épaules/hanches très large par rapport au torse)
    landmarks = [MockLandmark(0.5, 0.5, visibility=0.9) for _ in range(33)]
    landmarks[11] = MockLandmark(0.30, 0.20, visibility=0.9)
    landmarks[12] = MockLandmark(0.70, 0.20, visibility=0.9)
    landmarks[23] = MockLandmark(0.32, 0.50, visibility=0.9)
    landmarks[24] = MockLandmark(0.68, 0.50, visibility=0.9)
    landmarks[25] = MockLandmark(0.32, 0.72, visibility=0.9)
    landmarks[26] = MockLandmark(0.68, 0.72, visibility=0.9)
    landmarks[27] = MockLandmark(0.32, 0.92, visibility=0.9)
    landmarks[28] = MockLandmark(0.68, 0.92, visibility=0.9)

    ready, msg = check_camera_quality(landmarks, 640, 480)
    assert not ready
    assert "Place la caméra de côté pour une meilleure analyse de la profondeur" in msg


def test_camera_quality_valid_side_view():
    landmarks = build_pose_landmarks(orientation="SIDE", visibility=0.95)
    ready, msg = check_camera_quality(landmarks, 640, 480)
    assert ready
    assert "Position correcte" in msg


# ============================================================
# 3. Tests d'alignement des genoux (Knee Valgus)
# ============================================================

def test_knee_valgus_detection():
    # Vue oblique/3/4 avec genoux qui rentrent vers l'intérieur (separation genoux << chevilles)
    landmarks = build_pose_landmarks(
        orientation="OBLIQUE",
        knee_valgus_ratio=0.45,  # genoux effondrés vers l'intérieur
        hip_knee_y_diff=-0.05,
    )
    metrics = evaluate_technique(landmarks, 640, 480)
    assert metrics["knee_valgus"] is True
    assert "pousse tes genoux vers l'extérieur" in metrics["knee_valgus_message"]


def test_knee_alignment_normal():
    # Vue oblique/3/4 avec genoux bien alignés
    landmarks = build_pose_landmarks(
        orientation="OBLIQUE",
        knee_valgus_ratio=1.05,  # genoux ouverts dans l'axe
        hip_knee_y_diff=-0.05,
    )
    metrics = evaluate_technique(landmarks, 640, 480)
    assert metrics["knee_valgus"] is False


# ============================================================
# 4. Tests du cycle complet de répétitions dans RepValidator
# ============================================================

def test_rep_validator_complete_valid_rep():
    validator = RepValidator()

    # 1. Position debout initiale
    stand_lm = build_pose_landmarks(hip_knee_y_diff=-0.22)
    for _ in range(5):
        validator.update(stand_lm, 640, 480)
    assert validator.phase == "STANDING"
    assert validator.correct_reps == 0

    # 2. Descente
    descend_lm = build_pose_landmarks(hip_knee_y_diff=-0.06)
    for _ in range(5):
        validator.update(descend_lm, 640, 480)
    assert validator.phase == "DESCENDING"
    assert validator.rep_active is True

    # 3. Profondeur valide atteinte au point bas (hanche au niveau du genou)
    bottom_lm = build_pose_landmarks(hip_knee_y_diff=0.01)
    for _ in range(5):
        res = validator.update(bottom_lm, 640, 480)
    assert validator.phase == "BOTTOM"
    assert "Bonne profondeur" in res["message"]

    # 4. Remontée
    for _ in range(5):
        validator.update(descend_lm, 640, 480)
    assert validator.phase == "ASCENDING"

    # 5. Retour debout -> cycle validé
    for _ in range(6):
        res = validator.update(stand_lm, 640, 480)
    assert validator.phase == "STANDING"
    assert validator.correct_reps == 1
    assert "Bonne profondeur" in res["message"]


def test_rep_validator_shallow_rep_not_counted():
    validator = RepValidator()

    stand_lm = build_pose_landmarks(hip_knee_y_diff=-0.22)
    for _ in range(3):
        validator.update(stand_lm, 640, 480)

    # Descente insuffisante (s'arrête à -0.06, flexion partielle sans atteindre la profondeur voulue)
    shallow_lm = build_pose_landmarks(hip_knee_y_diff=-0.06)
    for _ in range(5):
        validator.update(shallow_lm, 640, 480)

    # Remonte directement sans avoir atteint la profondeur
    for _ in range(6):
        res = validator.update(stand_lm, 640, 480)

    # La répétition ne doit PAS être comptabilisée
    assert validator.correct_reps == 0
    assert "Descends un peu plus" in res["message"]


def test_rep_validator_too_deep_rep_not_counted():
    validator = RepValidator()

    stand_lm = build_pose_landmarks(hip_knee_y_diff=-0.22)
    for _ in range(3):
        validator.update(stand_lm, 640, 480)

    # Descente excessivement basse (hip_knee_y_diff = +0.08)
    too_deep_lm = build_pose_landmarks(hip_knee_y_diff=0.08)
    for _ in range(6):
        validator.update(too_deep_lm, 640, 480)

    # Remonte debout
    for _ in range(5):
        res = validator.update(stand_lm, 640, 480)

    # Non comptabilisée comme correcte
    assert validator.correct_reps == 0
    assert "Tu es descendu un peu trop bas" in res["message"]
