
from pathlib import Path
import math

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# 1. Configuration du modèle
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "pose_landmarker.task"
)


# ============================================================
# 2. Calcul géométrique
# ============================================================

def calculate_angle(a, b, c):
    """
    Calcule l'angle ABC en degrés.

    a, b et c sont des points (x, y).
    Le point b est le sommet de l'angle.

    Retourne un angle entre 0 et 180 degrés,
    ou None si le calcul est impossible.
    """

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


# ============================================================
# 3. Détection de pose MediaPipe
# ============================================================

class PoseDetector:
    """
    Détecte les articulations du corps avec MediaPipe Pose Landmarker.

    Le modèle fonctionne en mode VIDEO et attend un horodatage
    croissant pour chaque image traitée.
    """

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Modèle MediaPipe introuvable : {MODEL_PATH}\n"
                "Télécharge le modèle Pose Landmarker et place-le "
                "dans le dossier models."
            )

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = (
            mp.tasks.vision.PoseLandmarkerOptions
        )
        RunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = (
            PoseLandmarker.create_from_options(options)
        )

        self.last_timestamp_ms = -1

    def detect(self, frame):
        """
        Détecte la pose d'une personne dans une image OpenCV.

        Paramètre :
            frame : image BGR obtenue avec OpenCV.

        Retour :
            Liste des 33 points de pose si une personne est détectée,
            sinon None.
        """

        if frame is None or frame.size == 0:
            return None

        timestamp_ms = max(
            self.last_timestamp_ms + 1,
            0
        )
        self.last_timestamp_ms = timestamp_ms

        # OpenCV fournit des images BGR.
        # MediaPipe attend ici une image RGB.
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if not result.pose_landmarks:
            return None

        return result.pose_landmarks[0]

    def close(self):
        """Libère les ressources du modèle."""

        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
            self.landmarker = None


# ============================================================
# 4. Calcul des angles des genoux
# ============================================================

def get_knee_angle(landmarks, width, height):
    """
    Calcule les angles des genoux gauche et droit.

    Indices MediaPipe :
        Hanche gauche : 23
        Genou gauche  : 25
        Cheville gauche : 27

        Hanche droite : 24
        Genou droit   : 26
        Cheville droite : 28

    Retourne la moyenne des angles suffisamment visibles.
    Retourne None si aucun côté n'est exploitable.

    Remarque :
        Les coordonnées sont projetées dans l'image 2D.
        Cet angle n'est donc pas une mesure biomécanique 3D exacte.
    """

    if landmarks is None or len(landmarks) < 29:
        return None

    if width <= 0 or height <= 0:
        return None

    angles = []

    sides = [
        (23, 25, 27),  # Côté gauche
        (24, 26, 28),  # Côté droit
    ]

    for hip_idx, knee_idx, ankle_idx in sides:

        points = [
            landmarks[hip_idx],
            landmarks[knee_idx],
            landmarks[ankle_idx],
        ]

        # Écarter les points insuffisamment visibles.
        if any(
            getattr(point, "visibility", 0.0) < 0.5
            for point in points
        ):
            continue

        coordinates = [
            (
                point.x * width,
                point.y * height
            )
            for point in points
        ]

        angle = calculate_angle(*coordinates)

        if angle is not None:
            angles.append(angle)

    if not angles:
        return None

    return float(np.mean(angles))
