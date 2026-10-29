import math
import numpy as np


def calculate_angle(a, b, c):
    """
    Calcule l'angle ABC en degrés.
    b est le sommet de l'angle.
    Chaque point est un tableau ou tuple [x, y] ou [x, y, z] ou un objet avec x, y.
    """
    ax = a.x if hasattr(a, "x") else a[0]
    ay = a.y if hasattr(a, "y") else a[1]

    bx = b.x if hasattr(b, "x") else b[0]
    by = b.y if hasattr(b, "y") else b[1]

    cx = c.x if hasattr(c, "x") else c[0]
    cy = c.y if hasattr(c, "y") else c[1]

    ba = np.array([ax - bx, ay - by], dtype=float)
    bc = np.array([cx - bx, cy - by], dtype=float)

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return None

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(math.degrees(math.acos(cosine)))


def normalized_to_pixel(point, width, height):
    """Convertit un point normalisé en coordonnées pixel."""
    x = int(point.x * width if hasattr(point, "x") else point[0] * width)
    y = int(point.y * height if hasattr(point, "y") else point[1] * height)
    return x, y


def euclidean_distance(p1, p2, width=1.0, height=1.0):
    """
    Calcule la distance euclidienne 2D entre deux points (en coordonnées pixel ou normalisées).
    Les points peuvent être des objets avec attributs x, y ou des tuples/listes.
    """
    x1 = p1.x * width if hasattr(p1, "x") else p1[0] * width
    y1 = p1.y * height if hasattr(p1, "y") else p1[1] * height
    x2 = p2.x * width if hasattr(p2, "x") else p2[0] * width
    y2 = p2.y * height if hasattr(p2, "y") else p2[1] * height

    return float(math.hypot(x1 - x2, y1 - y2))


def point_to_line_deviation(p, a, b, width=1.0, height=1.0):
    """
    Calcule l'écart perpendiculaire signé d'un point p par rapport à la droite (ab).
    Positif si d'un côté, négatif si de l'autre.
    """
    px = p.x * width if hasattr(p, "x") else p[0] * width
    py = p.y * height if hasattr(p, "y") else p[1] * height
    ax = a.x * width if hasattr(a, "x") else a[0] * width
    ay = a.y * height if hasattr(a, "y") else a[1] * height
    bx = b.x * width if hasattr(b, "x") else b[0] * width
    by = b.y * height if hasattr(b, "y") else b[1] * height

    line_len = math.hypot(bx - ax, by - ay)
    if line_len < 1e-8:
        return 0.0

    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return float(cross / line_len)


def exponential_smoothing(current_value, previous_value, alpha=0.35):
    """
    Lissage exponentiel pour réduire le bruit image par image.
    alpha proche de 1 donne plus de poids à la mesure actuelle (moins de retard).
    """
    if previous_value is None:
        return current_value
    if current_value is None:
        return previous_value
    return float(alpha * current_value + (1.0 - alpha) * previous_value)


def _pt_to_xy(pt):
    """Convertit un point (landmark avec x, y ou séquence) en vecteur numpy 2D."""
    if hasattr(pt, "x") and hasattr(pt, "y"):
        return np.array([float(pt.x), float(pt.y)], dtype=float)
    return np.asarray(pt[:2], dtype=float)


def calculate_torso_lean(shoulder_pt, hip_pt):
    """
    Angle en degrés entre le vecteur Hanche -> Épaule et la verticale montante.
    0° = buste parfaitement vertical, 90° = buste horizontal.
    En coordonnées image (y orienté vers le bas), la verticale montante est (0, -1).
    """
    s = _pt_to_xy(shoulder_pt)
    h = _pt_to_xy(hip_pt)
    v = s - h
    norm_v = np.linalg.norm(v)
    if norm_v < 1e-8:
        return 0.0
    cos_angle = -v[1] / norm_v
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def calculate_heel_rise(heel_pt, foot_pt, knee_pt, ankle_pt):
    """
    Montée relative du talon normalisée par la longueur du tibia.
    En coordonnées image (y vers le bas), lorsque le talon se décolle,
    son ordonnée diminue par rapport aux orteils.
    """
    heel = _pt_to_xy(heel_pt)
    foot = _pt_to_xy(foot_pt)
    knee = _pt_to_xy(knee_pt)
    ankle = _pt_to_xy(ankle_pt)
    shin_length = float(np.linalg.norm(knee - ankle))
    if shin_length < 1e-6:
        return 0.0
    return float((foot[1] - heel[1]) / shin_length)


def calculate_knee_ratio(pts, left_knee_idx=25, right_knee_idx=26, left_ankle_idx=27, right_ankle_idx=28):
    """
    Ratio écartement genoux / chevilles.
    pts peut être une liste de landmarks ou un tableau numpy de forme (N, 2+).
    """
    try:
        lk = _pt_to_xy(pts[left_knee_idx])
        rk = _pt_to_xy(pts[right_knee_idx])
        la = _pt_to_xy(pts[left_ankle_idx])
        ra = _pt_to_xy(pts[right_ankle_idx])
        knee_gap = abs(lk[0] - rk[0])
        ankle_gap = abs(la[0] - ra[0])
        return float(knee_gap / (ankle_gap + 1e-6))
    except (IndexError, KeyError, TypeError):
        return 1.0

