"""
Gestionnaire et générateur de retours vocaux et textuels en temps réel.
Garantit la hiérarchisation des messages, évite les répétitions en boucle
et stabilise le retour pour l'utilisateur.
"""

CORRECTION_RECOMMENDATIONS = {
    "depth": "Descends plus bas : casse la parallèle (cuisses sous l'horizontale).",
    "lean": "Garde le buste droit : bombe le torse et regarde droit devant toi.",
    "heels": "Garde les talons bien ancrés au sol : pousse sur le milieu du pied.",
    "knees": "Pousse tes genoux vers l'extérieur : évite qu'ils ne s'affaissent vers l'intérieur.",
    "tempo": "Ralentis ta descente : contrôle le mouvement pendant au moins 1 seconde.",
    "too_deep": "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur.",
    "perfect": "Superbe répétition ! Bonne amplitude et posture solide.",
}

LIVE_ALERT_MESSAGES = {
    "lean": "Garde le buste droit : bombe le torse !",
    "heels": "Garde les talons bien ancrés au sol !",
    "knees": "Pousse tes genoux vers l'extérieur !",
}


def generate_feedback(knee_angle, phase, depth_category=None, valgus=False, trunk_lean=None, alerts=None):
    """
    Génère un retour concis et pertinent basé sur les métriques et la phase.
    Maintient la compatibilité avec l'ancienne signature (knee_angle, phase).
    """
    if knee_angle is None:
        return "Repositionne-toi pour rendre les articulations visibles."

    if phase == "UNKNOWN" or phase == "WAITING":
        return "Analyse incertaine : vérifie le cadrage."

    # 1. Alertes posturales actives en direct
    if alerts:
        if "Genoux vers l'interieur" in alerts or valgus:
            return "Attention à l'alignement des genoux : pousse tes genoux vers l'extérieur."
        if "Torse trop penche" in alerts:
            return "Garde le buste droit et le dos gainé."
        if "Talons decolles" in alerts:
            return "Garde les talons bien ancrés au sol : pousse sur le milieu du pied."

    # 1bis. Priorité aux défauts de sécurité biomécanique (valgus du genou)
    if valgus:
        return "Attention à l'alignement des genoux : pousse tes genoux vers l'extérieur."

    # 2. Retour sur la profondeur selon la catégorie
    if depth_category == "TOO_SHALLOW":
        return "Descends un peu plus, tu n'es pas encore assez bas."
    elif depth_category == "CORRECT":
        return "Bonne profondeur, continue comme ça !"
    elif depth_category == "TOO_DEEP":
        return "Tu es descendu un peu trop bas, ajuste légèrement ta profondeur."

    # 3. Retour selon la phase en cours
    if phase == "BOTTOM":
        return "Bonne profondeur, continue comme ça !"
    elif phase == "DESCENDING":
        if knee_angle < 115:
            return "Descends encore un peu : casse la parallèle."
        return "Descends de manière contrôlée."
    elif phase == "ASCENDING":
        return "Pousse fort sur les jambes et remonte !"

    return "Position debout détectée. Prêt pour le squat suivant."



class FeedbackManager:
    """
    Gère la temporisation, la priorité et la déduplication des messages de coaching.
    """

    PRIORITY_VISIBILITY = 100
    PRIORITY_ALIGNMENT = 80
    PRIORITY_DEPTH = 60
    PRIORITY_POSTURE = 40
    PRIORITY_PHASE = 20

    def __init__(self, debounce_frames=3, cooldown_frames=20):
        self.debounce_frames = debounce_frames
        self.cooldown_frames = cooldown_frames
        self.current_message = "Prêt pour le squat."
        self.pending_message = None
        self.pending_count = 0
        self.last_announced_message = None
        self.cooldown_counter = 0

    def update(self, candidate_message, priority=20):
        """
        Met à jour le message sélectionné avec lissage temporel et anti-rebond.
        """
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        if candidate_message == self.current_message:
            self.pending_count = 0
            self.pending_message = None
            return self.current_message

        # Si le message candidat est différent, compter la persistance
        if candidate_message == self.pending_message:
            self.pending_count += 1
        else:
            self.pending_message = candidate_message
            self.pending_count = 1

        # Si l'erreur ou l'instruction persiste plusieurs frames, on bascule
        if self.pending_count >= self.debounce_frames:
            self.current_message = candidate_message
            self.pending_count = 0
            self.pending_message = None
            self.cooldown_counter = self.cooldown_frames

        return self.current_message

    def reset(self):
        self.current_message = "Prêt pour le squat."
        self.pending_message = None
        self.pending_count = 0
        self.last_announced_message = None
        self.cooldown_counter = 0
