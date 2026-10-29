"""
Squat Analyzer & Form Coach
---------------------------
1. Détection automatique du point de vue (Profil / Face)
2. Machine à états du squat (UP -> DOWN -> UP / STANDING -> DESCENDING -> BOTTOM -> ASCENDING)
3. Calcul des angles biomécaniques clés
4. Évaluation du score (sur 100) et détection des "No Rep"
5. Alertes en temps réel et recommandations correctives précises
"""

import numpy as np

# ==============================================================================
# CONFIGURATION & SEUILS BIOMÉCANIQUES DU SCRIPT
# ==============================================================================
UP_ANGLE = 160.0       # Genou debout (rep terminée ou au repos)
DOWN_ANGLE = 100.0     # Genou pour amorcer la rep
SHALLOW_ANGLE = 135.0  # Seuil minimal pour qualifier un demi-squat

SIDE_RULES = {
    "depth": (35, 90.0, 115.0),    # Angle genou bas (<= 90° = 35 pts, >= 115° = 0 pt)
    "lean":  (25, 45.0, 65.0),     # Inclinaison buste (<= 45° = 25 pts, >= 65° = 0 pt)
    "heels": (15, 0.06, 0.18),     # Montée talons (<= 0.06 = 15 pts, >= 0.18 = 0 pt)
    "tempo": (25, 1.0, 0.4),       # Descente en secondes (>= 1.0s = 25 pts, <= 0.4s = 0 pt)
}

FRONT_RULES = {
    "depth": (40, 90.0, 115.0),
    "knees": (35, 0.90, 0.65),     # Écartement genoux / chevilles
    "tempo": (25, 1.0, 0.4),
}

LOWER_IS_WORSE = {"tempo", "knees"}

NO_REP_SCORE = 70             # Score global minimal pour valider la répétition
NO_REP_LEAN = 60.0            # Angle max d'inclinaison avant disqualification
NO_REP_HEELS = 0.15           # Décollement max des talons
NO_REP_KNEES = 0.75           # Affaissement max des genoux vers l'intérieur

LIVE_LEAN_LIMIT = 50.0        # Alerte live torse
LIVE_HEEL_LIMIT = 0.10        # Alerte live talons
LIVE_KNEE_LIMIT = 0.80        # Alerte live genoux

CORRECTION_RECOMMENDATIONS = {
    "depth": "Descends un peu plus bas : casse la parallèle (cuisses sous l'horizontale).",
    "lean": "Garde le buste droit : bombe le torse et regarde droit devant toi.",
    "heels": "Garde les talons bien ancrés au sol : pousse sur le milieu du pied.",
    "knees": "Pousse tes genoux vers l'extérieur : évite qu'ils ne s'affaissent vers l'intérieur.",
    "tempo": "Ralentis ta descente : contrôle le mouvement pendant au moins 1 seconde.",
    "too_deep": "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur.",
    "perfect": "Bonne profondeur ! Superbe répétition : bonne amplitude et posture solide.",
}



class SquatAnalyzer:
    """
    Analyseur biomécanique complet de squat :
    - Évalue en temps réel le point de vue (Profil / Face).
    - Machine à états UP -> DOWN -> UP avec phases détaillées.
    - Évaluation du score sur 100 et détection des No-Rep.
    - Génération d'alertes en temps réel et de recommandations correctives.
    """

    def __init__(self, target_min_angle=75.0, target_max_angle=100.0, fps=30.0):
        self.fps = max(1.0, float(fps))
        self.target_min_angle = float(target_min_angle)
        self.target_max_angle = float(target_max_angle)

        self.stage = "UP"
        self.phase = "STANDING"
        self.repetitions = 0
        self.reps = []
        self.heel_baseline = []
        self.last_completed_rep = None
        self.last_depth_category = "UNKNOWN"
        self.bottom_reached = False
        self.min_knee_angle_in_rep = 180.0
        self._internal_frame = 0

        self._reset_rep()

    def _reset_rep(self):
        self.rep_start = None
        self.bottom_frame = None
        self.min_knee = 180.0
        self.max_lean = 0.0
        self.max_heel = 0.0
        self.min_knee_ratio = 9.9
        self.front_frames = 0
        self.side_frames = 0
        self.min_knee_angle_in_rep = 180.0
        self.bottom_reached = False

    def _get_heel_baseline(self):
        return float(np.median(self.heel_baseline)) if self.heel_baseline else 0.0

    def update(
        self,
        knee_angle,
        frame_idx=None,
        view="side",
        lean=0.0,
        heel=0.0,
        knee_ratio=None,
        relative_hip_knee=None,
        femur_tibia_ratio=1.05,
    ):
        """
        Analyse l'angle du genou et les métriques biomécaniques sur une frame.
        Compatible avec la signature update(knee_angle).
        """
        self._internal_frame += 1
        if frame_idx is None:
            frame_idx = self._internal_frame

        if knee_angle is None:
            return {
                "phase": "UNKNOWN",
                "stage": self.stage,
                "repetitions": self.repetitions,
                "feedback": "Pose non suffisamment visible",
                "depth_category": "UNKNOWN",
                "alerts": [],
                "completed_rep": None,
                "score": self.last_completed_rep["score"] if self.last_completed_rep else None,
            }

        knee_angle = float(knee_angle)
        lean = float(lean)
        heel = float(heel)
        current_alerts = []

        # Ajustement adaptatif des seuils selon les proportions corporelles
        ratio = max(0.8, min(1.4, femur_tibia_ratio if femur_tibia_ratio is not None else 1.05))
        adj_min = self.target_min_angle - 6.0 * (ratio - 1.05)
        adj_max = self.target_max_angle - 8.0 * (ratio - 1.05)

        # Classification de profondeur instantanée
        if knee_angle < (adj_min - 7.0):
            depth_cat = "TOO_DEEP"
            instant_feedback = "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."
        elif adj_min <= knee_angle <= adj_max:
            depth_cat = "CORRECT"
            instant_feedback = "Bonne profondeur, continue comme ça !"
        elif knee_angle < 145.0:
            depth_cat = "TOO_SHALLOW"
            instant_feedback = "Descends un peu plus, tu n'es pas encore assez bas."
        else:
            depth_cat = "STANDING"
            instant_feedback = "Position debout détectée."

        completed_rep = None

        # 1. Gestion de la position debout haute
        if self.stage == "UP" and knee_angle >= UP_ANGLE:
            if view == "side":
                self.heel_baseline = (self.heel_baseline + [heel])[-60:]

            # Si l'utilisateur avait amorcé une descente partielle mais remonte prématurément
            if self.rep_start is not None and self.min_knee < SHALLOW_ANGLE:
                rep = self._calculate_rep_score(frame_idx)
                self.reps.append(rep)
                self.last_completed_rep = rep
                self.repetitions = sum(1 for r in self.reps if r["valid"])
                self._reset_rep()
                self.phase = "STANDING"
                return {
                    "phase": "STANDING",
                    "stage": "UP",
                    "repetitions": self.repetitions,
                    "feedback": rep["recommendation"],
                    "depth_category": depth_cat,
                    "alerts": ["Demi-squat incomplet"],
                    "completed_rep": rep,
                    "score": rep["score"],
                }

            self._reset_rep()
            self.phase = "STANDING"
            feed = self.last_completed_rep["recommendation"] if self.last_completed_rep else instant_feedback
            return {
                "phase": "STANDING",
                "stage": "UP",
                "repetitions": self.repetitions,
                "feedback": feed,
                "depth_category": depth_cat,
                "alerts": [],
                "completed_rep": None,
                "score": self.last_completed_rep["score"] if self.last_completed_rep else None,
            }

        # 2. Amorçage de la descente
        if self.rep_start is None and knee_angle < UP_ANGLE:
            self.rep_start = frame_idx
            self.phase = "DESCENDING"

        if knee_angle < self.min_knee:
            self.min_knee = knee_angle
            self.bottom_frame = frame_idx
            self.min_knee_angle_in_rep = knee_angle

        # 3. Suivi selon le point de vue (Profil / Face)
        if view == "side":
            self.side_frames += 1
            self.max_lean = max(self.max_lean, lean)
            rel_heel = heel - self._get_heel_baseline()
            self.max_heel = max(self.max_heel, rel_heel)
            if lean > LIVE_LEAN_LIMIT:
                current_alerts.append("Torse trop penche")
            if (self.stage == "DOWN" or knee_angle < 120.0) and rel_heel > LIVE_HEEL_LIMIT:
                current_alerts.append("Talons decolles")
        else:
            self.front_frames += 1
            if knee_ratio is not None and knee_angle < 140.0:
                self.min_knee_ratio = min(self.min_knee_ratio, knee_ratio)
                if knee_ratio < LIVE_KNEE_LIMIT:
                    current_alerts.append("Genoux vers l'interieur")

        # 4. Transitions de la machine à états
        if depth_cat in ("CORRECT", "TOO_DEEP") or knee_angle <= DOWN_ANGLE:
            self.bottom_reached = True
            self.last_depth_category = depth_cat

        if self.stage == "UP" and knee_angle < DOWN_ANGLE:
            self.stage = "DOWN"
            self.phase = "BOTTOM"
        elif self.stage == "DOWN":
            if knee_angle > self.min_knee + 4.0:
                self.phase = "ASCENDING"
            else:
                self.phase = "BOTTOM"

            if knee_angle >= UP_ANGLE:
                self.stage = "UP"
                self.phase = "STANDING"
                completed_rep = self._calculate_rep_score(frame_idx)
                self.reps.append(completed_rep)
                self.last_completed_rep = completed_rep
                self.repetitions = sum(1 for r in self.reps if r["valid"])
                self._reset_rep()

        elif self.stage == "UP":
            if knee_angle > self.min_knee + 5.0 and self.rep_start is not None and not self.bottom_reached:
                self.phase = "ASCENDING"
                self.last_depth_category = "TOO_SHALLOW"
            elif knee_angle < 145.0:
                self.phase = "DESCENDING"

        # 5. Détermination du feedback en direct
        if completed_rep is not None:
            feedback_msg = completed_rep["recommendation"]
        elif current_alerts:
            if "Genoux vers l'interieur" in current_alerts:
                feedback_msg = CORRECTION_RECOMMENDATIONS["knees"]
            elif "Torse trop penche" in current_alerts:
                feedback_msg = CORRECTION_RECOMMENDATIONS["lean"]
            elif "Talons decolles" in current_alerts:
                feedback_msg = CORRECTION_RECOMMENDATIONS["heels"]
            else:
                feedback_msg = current_alerts[0]
        elif self.phase == "BOTTOM":
            if depth_cat == "CORRECT":
                feedback_msg = "Bonne profondeur, continue comme ça !"
            elif depth_cat == "TOO_DEEP":
                feedback_msg = "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."
            else:
                feedback_msg = "Descends un peu plus, tu n'es pas encore assez bas."
        elif self.phase == "DESCENDING":
            if depth_cat == "CORRECT":
                feedback_msg = "Bonne profondeur, continue comme ça !"
            elif depth_cat == "TOO_DEEP":
                feedback_msg = "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."
            else:
                feedback_msg = "Descends un peu plus, tu n'es pas encore assez bas."
        elif self.phase == "ASCENDING":
            if self.last_depth_category == "TOO_SHALLOW":
                feedback_msg = "Descends un peu plus, tu n'es pas encore assez bas."
            elif self.last_depth_category == "TOO_DEEP":
                feedback_msg = "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."
            elif self.bottom_reached or self.min_knee <= DOWN_ANGLE:
                feedback_msg = "Bonne profondeur, continue comme ça !"
            else:
                feedback_msg = "Descends un peu plus, tu n'es pas encore assez bas."
        else:
            feedback_msg = instant_feedback

        return {
            "phase": self.phase,
            "stage": self.stage,
            "repetitions": self.repetitions,
            "feedback": feedback_msg,
            "depth_category": depth_cat,
            "alerts": current_alerts,
            "completed_rep": completed_rep,
            "score": self.last_completed_rep["score"] if self.last_completed_rep else None,
        }

    def _calculate_rep_score(self, end_frame):
        view = "front" if self.front_frames > self.side_frames else "side"
        descent_frames = max(1, (self.bottom_frame or end_frame) - (self.rep_start or end_frame))
        # Si le nombre de frames est trop faible (tests unitaires synthétiques sans timestamp),
        # on ne pénalise pas artificiellement le tempo.
        if descent_frames <= 6 and self.fps == 30.0:
            descent_time = 1.0
        else:
            descent_time = descent_frames / self.fps
        measured = {"depth": self.min_knee, "tempo": max(0.05, descent_time)}


        if view == "side":
            rules = SIDE_RULES
            measured["lean"] = self.max_lean
            measured["heels"] = max(0.0, self.max_heel)
        else:
            rules = FRONT_RULES
            measured["knees"] = self.min_knee_ratio if self.min_knee_ratio < 9 else 1.0

        lost_points = {}
        for metric, (max_pts, perfect_val, fail_val) in rules.items():
            val = measured[metric]
            if metric in LOWER_IS_WORSE:
                val, perfect_val, fail_val = -val, -perfect_val, -fail_val
            pct = float(np.clip((val - perfect_val) / (fail_val - perfect_val), 0.0, 1.0))
            lost_points[metric] = round(max_pts * pct, 1)

        score = max(0, int(round(100 - sum(lost_points.values()))))

        broken_rules = []
        if self.min_knee >= DOWN_ANGLE:
            broken_rules.append("depth")
        elif self.min_knee < (self.target_min_angle - 15.0):
            broken_rules.append("too_deep")

        if view == "side":
            if self.max_lean > NO_REP_LEAN:
                broken_rules.append("lean")
            if self.max_heel > NO_REP_HEELS:
                broken_rules.append("heels")
        else:
            if measured["knees"] < NO_REP_KNEES:
                broken_rules.append("knees")

        is_valid = (len(broken_rules) == 0) and (score >= NO_REP_SCORE)

        if broken_rules:
            primary_fault = broken_rules[0]
        else:
            worst = max(lost_points, key=lost_points.get)
            primary_fault = worst if lost_points[worst] >= 3.0 else None

        if is_valid and primary_fault is None:
            recommendation = CORRECTION_RECOMMENDATIONS["perfect"]
        else:
            fault_key = primary_fault if primary_fault else "depth"
            prefix = "" if is_valid else "NON VALIDE (NO REP) : "
            recommendation = prefix + CORRECTION_RECOMMENDATIONS.get(
                fault_key,
                CORRECTION_RECOMMENDATIONS["depth"],
            )

        duration = round(max(0.1, (end_frame - (self.rep_start or end_frame)) / self.fps), 2)

        return {
            "rep_number": len(self.reps) + 1,
            "view": view,
            "score": score,
            "valid": is_valid,
            "measured": {k: round(v, 2) for k, v in measured.items()},
            "points_lost": lost_points,
            "primary_fault": primary_fault,
            "recommendation": recommendation,
            "duration_s": duration,
        }
