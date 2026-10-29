import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from squat_analyzer import SquatAnalyzer


def test_squat_analyzer_standing():
    analyzer = SquatAnalyzer()
    res = analyzer.update(165.0)
    assert res["phase"] == "STANDING"
    assert res["repetitions"] == 0
    assert "debout" in res["feedback"]


def test_squat_analyzer_too_shallow():
    analyzer = SquatAnalyzer()
    # Début descente
    analyzer.update(140.0)
    # Ne descend qu'à 115° puis remonte
    analyzer.update(115.0)
    analyzer.update(125.0)
    res = analyzer.update(160.0)
    assert analyzer.repetitions == 0
    assert "Descends un peu plus" in res["feedback"]


def test_squat_analyzer_correct_rep():
    analyzer = SquatAnalyzer()
    analyzer.update(160.0)
    # Descente
    analyzer.update(130.0)
    # Profondeur cible atteinte (85°)
    res_bottom = analyzer.update(85.0)
    assert res_bottom["phase"] == "BOTTOM"
    assert "Bonne profondeur" in res_bottom["feedback"]
    # Remontée
    analyzer.update(120.0)
    res_stand = analyzer.update(160.0)
    assert res_stand["repetitions"] == 1
    assert "Bonne profondeur" in res_stand["feedback"]


def test_squat_analyzer_too_deep():
    analyzer = SquatAnalyzer()
    analyzer.update(160.0)
    analyzer.update(130.0)
    # Flexion excessive (55°)
    res_bottom = analyzer.update(55.0)
    assert res_bottom["depth_category"] == "TOO_DEEP"
    assert "Tu es descendu un peu trop bas" in res_bottom["feedback"]
    # Remontée
    analyzer.update(110.0)
    res_stand = analyzer.update(160.0)
    assert analyzer.repetitions == 0
    assert "Tu es descendu un peu trop bas" in res_stand["feedback"]


def test_squat_analyzer_proportions_long_femurs():
    analyzer = SquatAnalyzer()
    # Fémurs longs (ratio 1.25) : 80° est bien dans la cible
    res = analyzer.update(80.0, femur_tibia_ratio=1.25)
    assert res["depth_category"] == "CORRECT"


def test_squat_analyzer_none_angle():
    analyzer = SquatAnalyzer()
    res = analyzer.update(None)
    assert res["phase"] == "UNKNOWN"
    assert "visible" in res["feedback"]


def test_squat_analyzer_live_alerts_side():
    analyzer = SquatAnalyzer()
    # Baseline standing heel
    analyzer.update(165.0, frame_idx=1, view="side", heel=0.0)
    # Start rep with excessive torso lean and heel lift
    res = analyzer.update(95.0, frame_idx=10, view="side", lean=55.0, heel=0.15)
    assert "Torse trop penche" in res["alerts"]
    assert "Talons decolles" in res["alerts"]


def test_squat_analyzer_live_alerts_front():
    analyzer = SquatAnalyzer()
    analyzer.update(165.0, frame_idx=1, view="front")
    # Knees collapsing inward
    res = analyzer.update(110.0, frame_idx=10, view="front", knee_ratio=0.70)
    assert "Genoux vers l'interieur" in res["alerts"]
    assert "genoux" in res["feedback"].lower()


def test_squat_analyzer_no_rep_disqualification_lean():
    analyzer = SquatAnalyzer()
    analyzer.update(165.0, frame_idx=1, view="side")
    analyzer.update(130.0, frame_idx=5, view="side", lean=65.0)
    analyzer.update(88.0, frame_idx=25, view="side", lean=65.0)
    analyzer.update(120.0, frame_idx=40, view="side")
    res_final = analyzer.update(165.0, frame_idx=55, view="side")

    # Excessive lean > 60° should disqualify the rep (NO REP)
    assert analyzer.repetitions == 0
    assert len(analyzer.reps) == 1
    rep = analyzer.reps[0]
    assert rep["valid"] is False
    assert rep["primary_fault"] == "lean"
    assert "NON VALIDE" in rep["recommendation"]

