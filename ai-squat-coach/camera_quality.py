import math
import cv2
import numpy as np

MIN_VISIBILITY = 0.45


def distance(a, b, width=1.0, height=1.0):
    """Calcule la distance entre deux articulations en pixels ou normalisée."""
    ax = a.x * width if hasattr(a, "x") else a[0] * width
    ay = a.y * height if hasattr(a, "y") else a[1] * height
    bx = b.x * width if hasattr(b, "x") else b[0] * width
    by = b.y * height if hasattr(b, "y") else b[1] * height

    return math.hypot(ax - bx, ay - by)


def check_camera_quality(landmarks, width, height, frame=None, allow_front=False):
    """
    Vérifie si la personne et la caméra sont dans des conditions exploitables
    pour analyser le squat avec précision.

    Gère :
    - Présence du corps et des jambes.
    - Cadrage et sortie partielle du cadre.
    - Éclairage et flou.
    - Confiance de détection.
    - Distance de la caméra (trop près / trop loin).
    - Angle de la caméra pour l'analyse de la profondeur.

    Retourne :
        (True, message) si la pose et la caméra sont exploitables.
        (False, message) sinon avec conseil spécifique de repositionnement.
    """


    if landmarks is None or len(landmarks) < 29:
        return False, "Corps non détecté. Place ton corps entièrement dans le cadre."

    if width <= 0 or height <= 0:
        return False, "Image invalide."

    # 1. Vérification de l'image (éclairage et flou) si la frame OpenCV est fournie
    if frame is not None and getattr(frame, "size", 0) > 0:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            # Normaliser la résolution pour un calcul de variance laplacienne cohérent
            # quelle que soit la résolution d'entrée (4K, 1080p, 720p, etc.)
            h_g, w_g = gray.shape[:2]
            if max(h_g, w_g) > 640:
                scale = 640.0 / max(h_g, w_g)
                gray_std = cv2.resize(gray, (int(w_g * scale), int(h_g * scale)))
            else:
                gray_std = gray

            brightness = float(np.mean(gray_std))
            if brightness < 38.0 or brightness > 248.0:
                return False, "Améliore légèrement l'éclairage pour que je puisse analyser ton mouvement."

            blur_variance = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())
            if blur_variance < 18.0:
                return False, "Améliore légèrement l'éclairage pour que je puisse analyser ton mouvement."
        except Exception:
            pass

    # Indices MediaPipe clés :
    # 11-12 : épaules
    # 23-24 : hanches
    # 25-26 : genoux
    # 27-28 : chevilles
    required_indices = [11, 12, 23, 24, 25, 26, 27, 28]

    # 2. Vérification du cadrage (sorties partielles de l'image)
    for idx in required_indices:
        point = landmarks[idx]
        vis = getattr(point, "visibility", 0.0)
        # Si un point est à la frontière immédiate du cadre
        if vis > 0.25:
            if point.x < 0.015 or point.x > 0.985 or point.y < 0.015 or point.y > 0.985:
                return False, "Place ton corps entièrement dans le cadre."

    # 3. Vérification de la visibilité des jambes (côté gauche ou droit)
    left_leg_vis = [getattr(landmarks[idx], "visibility", 0.0) for idx in [23, 25, 27]]
    right_leg_vis = [getattr(landmarks[idx], "visibility", 0.0) for idx in [24, 26, 28]]
    shoulder_vis = [getattr(landmarks[idx], "visibility", 0.0) for idx in [11, 12]]

    left_leg_ok = all(v >= MIN_VISIBILITY for v in left_leg_vis)
    right_leg_ok = all(v >= MIN_VISIBILITY for v in right_leg_vis)
    shoulder_ok = any(v >= MIN_VISIBILITY for v in shoulder_vis)

    if not shoulder_ok:
        # Épaules non visibles
        all_key_vis = [getattr(landmarks[idx], "visibility", 0.0) for idx in required_indices]
        if sum(all_key_vis) / len(all_key_vis) < 0.35:
            return False, "Améliore légèrement l'éclairage pour que je puisse analyser ton mouvement."
        return False, "Place ton corps entièrement dans le cadre."

    if not (left_leg_ok or right_leg_ok):
        # Si les épaules sont visibles mais pas les jambes : la caméra ne voit pas les jambes
        return False, "Je ne vois pas suffisamment tes jambes. Éloigne légèrement la caméra."

    # 4. Vérification de la distance (trop près ou trop loin)
    primary_side = "left" if (sum(left_leg_vis) >= sum(right_leg_vis)) else "right"
    if primary_side == "left":
        body_span_y = abs(landmarks[27].y - landmarks[11].y)
    else:
        body_span_y = abs(landmarks[28].y - landmarks[12].y)

    if body_span_y < 0.22:
        return False, "Rapproche légèrement la caméra."
    if body_span_y > 0.95:
        return False, "Je ne vois pas suffisamment tes jambes. Éloigne légèrement la caméra."

    # 5. Vérification du torse
    torso_length = distance(
        landmarks[11],
        landmarks[23],
        width,
        height,
    )
    if torso_length < 5.0:
        return False, "Place ton corps entièrement dans le cadre."

    # 6. Vérification de l'angle de caméra pour l'estimation de profondeur
    shoulder_width = distance(
        landmarks[11],
        landmarks[12],
        width,
        height,
    )
    hip_width = distance(
        landmarks[23],
        landmarks[24],
        width,
        height,
    )

    if not allow_front and (shoulder_width / torso_length > 0.92 and hip_width / torso_length > 0.85):
        return False, "Place la caméra de côté pour une meilleure analyse de la profondeur du squat."


    return True, "Position correcte. Tu peux commencer."
