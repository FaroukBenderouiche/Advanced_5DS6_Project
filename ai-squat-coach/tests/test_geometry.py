import math
import sys
from pathlib import Path

# Ajouter le répertoire racine du projet pour les imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry import (
    calculate_angle,
    calculate_heel_rise,
    calculate_knee_ratio,
    calculate_torso_lean,
    exponential_smoothing,
    euclidean_distance,
    normalized_to_pixel,
    point_to_line_deviation,
)



class MockPoint:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def test_calculate_angle_right_angle():
    a = (0, 1)
    b = (0, 0)
    c = (1, 0)
    angle = calculate_angle(a, b, c)
    assert angle is not None
    assert math.isclose(angle, 90.0, abs_tol=1e-3)


def test_calculate_angle_straight_line():
    a = (-1, 0)
    b = (0, 0)
    c = (1, 0)
    angle = calculate_angle(a, b, c)
    assert angle is not None
    assert math.isclose(angle, 180.0, abs_tol=1e-3)


def test_calculate_angle_with_objects():
    a = MockPoint(0, 1)
    b = MockPoint(0, 0)
    c = MockPoint(1, 0)
    angle = calculate_angle(a, b, c)
    assert angle is not None
    assert math.isclose(angle, 90.0, abs_tol=1e-3)


def test_calculate_angle_degenerate():
    a = (0, 0)
    b = (0, 0)
    c = (1, 0)
    angle = calculate_angle(a, b, c)
    assert angle is None


def test_normalized_to_pixel():
    p = MockPoint(0.5, 0.25)
    px, py = normalized_to_pixel(p, 640, 480)
    assert px == 320
    assert py == 120


def test_euclidean_distance():
    p1 = MockPoint(0.0, 0.0)
    p2 = MockPoint(3.0, 4.0)
    dist = euclidean_distance(p1, p2)
    assert math.isclose(dist, 5.0, abs_tol=1e-4)


def test_point_to_line_deviation():
    line_a = MockPoint(0.0, 0.0)
    line_b = MockPoint(10.0, 0.0)
    p_off = MockPoint(5.0, 3.0)
    dev = point_to_line_deviation(p_off, line_a, line_b)
    assert math.isclose(abs(dev), 3.0, abs_tol=1e-4)


def test_exponential_smoothing():
    prev = 100.0
    curr = 110.0
    smoothed = exponential_smoothing(curr, prev, alpha=0.3)
    # 0.3 * 110 + 0.7 * 100 = 33 + 70 = 103
    assert math.isclose(smoothed, 103.0, abs_tol=1e-4)
    assert exponential_smoothing(curr, None) == curr
    assert exponential_smoothing(None, prev) == prev


def test_calculate_torso_lean_vertical():
    # Épaule au-dessus de la hanche (verticale parfaite dans coordonnées image y vers bas)
    shoulder = MockPoint(0.5, 0.2)
    hip = MockPoint(0.5, 0.6)
    lean = calculate_torso_lean(shoulder, hip)
    assert math.isclose(lean, 0.0, abs_tol=1e-3)


def test_calculate_torso_lean_inclined():
    # 45 degrés d'inclinaison
    shoulder = MockPoint(0.8, 0.3)
    hip = MockPoint(0.5, 0.6)
    lean = calculate_torso_lean(shoulder, hip)
    assert math.isclose(lean, 45.0, abs_tol=1e-2)


def test_calculate_heel_rise_flat():
    # Talon et pied au même niveau y
    heel = MockPoint(0.5, 0.95)
    foot = MockPoint(0.6, 0.95)
    knee = MockPoint(0.5, 0.70)
    ankle = MockPoint(0.5, 0.90)
    rise = calculate_heel_rise(heel, foot, knee, ankle)
    assert math.isclose(rise, 0.0, abs_tol=1e-3)


def test_calculate_heel_rise_lifted():
    # Talon soulevé (y diminue vers le haut de l'image)
    heel = MockPoint(0.5, 0.90)
    foot = MockPoint(0.6, 0.95)
    knee = MockPoint(0.5, 0.75)
    ankle = MockPoint(0.5, 0.95)
    rise = calculate_heel_rise(heel, foot, knee, ankle)
    assert rise > 0.10


def test_calculate_knee_ratio():
    # Knees width = 0.20, Ankles width = 0.20 -> ratio = 1.0
    pts = {
        25: MockPoint(0.40, 0.70),
        26: MockPoint(0.60, 0.70),
        27: MockPoint(0.40, 0.90),
        28: MockPoint(0.60, 0.90),
    }
    ratio = calculate_knee_ratio(pts)
    assert math.isclose(ratio, 1.0, abs_tol=1e-3)

    # Inward caving knees (valgus): Knees width = 0.10 -> ratio = 0.5
    pts[25] = MockPoint(0.45, 0.70)
    pts[26] = MockPoint(0.55, 0.70)
    ratio_valgus = calculate_knee_ratio(pts)
    assert math.isclose(ratio_valgus, 0.5, abs_tol=1e-3)

