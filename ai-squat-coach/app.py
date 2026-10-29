import os
import math
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from pose_detector import PoseDetector
from rep_validator import RepValidator


# ---------------------------------------------------------
# CONFIGURATION STREAMLIT
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Squat Coach",
    page_icon="🏃",
    layout="wide",
)

st.title("AI Squat Coach")
st.caption(
    "Analyse du squat en temps réel avec Computer Vision"
)


# ---------------------------------------------------------
# FONCTIONS D'AFFICHAGE
# ---------------------------------------------------------

SKELETON_CONNECTIONS = [
    (11, 12),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]


def draw_skeleton(frame, landmarks):
    """Dessine les articulations visibles et le squelette."""

    if landmarks is None:
        return frame

    height, width = frame.shape[:2]

    for start, end in SKELETON_CONNECTIONS:
        if max(start, end) >= len(landmarks):
            continue

        p1 = landmarks[start]
        p2 = landmarks[end]

        visibility1 = getattr(p1, "visibility", 0.0)
        visibility2 = getattr(p2, "visibility", 0.0)

        if min(visibility1, visibility2) < 0.40:
            continue

        x1 = int(p1.x * width)
        y1 = int(p1.y * height)
        x2 = int(p2.x * width)
        y2 = int(p2.y * height)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

    for point in landmarks:
        if getattr(point, "visibility", 0.0) < 0.40:
            continue

        x = int(point.x * width)
        y = int(point.y * height)

        cv2.circle(
            frame,
            (x, y),
            4,
            (0, 255, 255),
            -1,
        )

    return frame


def clean_text_for_opencv(text):
    """Nettoie les caractères accentués et caractères spéciaux pour l'affichage OpenCV."""
    if not text:
        return ""
    replacements = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "à": "a", "â": "a", "ä": "a",
        "î": "i", "ï": "i",
        "ô": "o", "ö": "o",
        "ù": "u", "û": "u", "ü": "u",
        "ç": "c",
        "É": "E", "È": "E", "Ê": "E",
        "À": "A", "Â": "A", "Ô": "O",
        "✓": "[OK]", "❌": "[X]", "⚠️": "[!]",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text


def draw_status(frame, result):
    """
    Affiche le tableau de bord biomécanique en temps réel :
    - Compteur de répétitions validées et score de la dernière répétition.
    - Indicateurs d'angle, de vue et de phase.
    - Bannière de consignes en direct (corrections ou validations).
    """
    h, w = frame.shape[:2]

    correct_reps = result.get("correct_reps", 0)
    total_reps = result.get("total_reps", 0)
    phase = result.get("phase", "WAITING")
    knee_angle = result.get("knee_angle")
    trunk_lean = result.get("trunk_lean")
    view = result.get("view", "side")
    score = result.get("score")
    last_rep = result.get("last_rep")
    alerts = result.get("alerts", [])
    live_instruction = result.get("live_instruction") or result.get("message", "")

    # 1. Barre supérieure (HUD principal)
    hud_height = 80
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_height), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.line(frame, (0, hud_height), (w, hud_height), (0, 200, 255), 2)

    # Compteur de squats validés
    cv2.putText(
        frame,
        f"SQUATS: {correct_reps}",
        (20, 35),
        cv2.FONT_HERSHEY_DUPLEX,
        0.95,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )

    # Score de la dernière rep
    if score is not None:
        score_color = (0, 255, 120) if score >= 70 else (0, 80, 255)
        status_tag = "VALIDE" if (last_rep and last_rep.get("valid")) else "NO REP"
        cv2.putText(
            frame,
            f"SCORE: {score}/100 [{status_tag}]",
            (20, 65),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            score_color,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame,
            f"TENTATIVES: {total_reps}",
            (20, 65),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # Informations biomécaniques à droite
    view_text = f"Vue: {'Profil' if view == 'side' else 'Face'}"
    phase_text = f"Phase: {phase}"
    knee_text = f"Genou: {int(knee_angle)} deg" if knee_angle is not None else "Genou: --"
    lean_text = f"Buste: {int(trunk_lean)} deg" if trunk_lean is not None else "Buste: --"

    info_str = f"{view_text}  |  {phase_text}  |  {knee_text}  |  {lean_text}"
    x_pos = max(240, w - 520)
    cv2.putText(
        frame,
        clean_text_for_opencv(info_str),
        (x_pos, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    # 2. Bannière inférieure des consignes en temps réel
    banner_height = 60
    banner_y1 = max(hud_height + 10, h - banner_height - 15)
    banner_y2 = h - 15
    banner_x1 = 15
    banner_x2 = w - 15

    # Déterminer la couleur de la bannière selon l'état
    is_alert = (
        bool(alerts)
        or "Attention" in live_instruction
        or "NON VALIDE" in live_instruction
        or "Descends plus bas" in live_instruction
        or "pousse tes genoux" in live_instruction.lower()
        or "torse" in live_instruction.lower()
        or "talons" in live_instruction.lower()
    )
    is_correct = (
        "Bonne profondeur" in live_instruction
        or "Superbe" in live_instruction
        or "Parfait" in live_instruction
        or "validee" in live_instruction.lower()
    )

    if is_alert:
        bg_color = (25, 25, 160)     # Rouge / bordeaux
        border_color = (0, 0, 255)   # Rouge vif
        icon = "[!]"
    elif is_correct:
        bg_color = (20, 100, 30)     # Vert sombre
        border_color = (0, 255, 100) # Vert vif
        icon = "[OK]"
    else:
        bg_color = (40, 40, 45)      # Gris foncé
        border_color = (0, 200, 255) # Cyan
        icon = "[i]"

    overlay_banner = frame.copy()
    cv2.rectangle(overlay_banner, (banner_x1, banner_y1), (banner_x2, banner_y2), bg_color, -1)
    cv2.addWeighted(overlay_banner, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (banner_x1, banner_y1), (banner_x2, banner_y2), border_color, 2)

    msg_to_draw = f"{icon} {clean_text_for_opencv(live_instruction)}"
    cv2.putText(
        frame,
        msg_to_draw[:95],
        (banner_x1 + 15, banner_y1 + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return frame



# ---------------------------------------------------------
# TRAITEMENT WEBCAM
# ---------------------------------------------------------

class SquatVideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.detector = PoseDetector()
        self.validator = RepValidator()

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        height, width = frame.shape[:2]

        try:
            # 1. Détecter les points du corps.
            landmarks = self.detector.detect(frame)

            # 2. Évaluer la qualité de la pose et le squat.
            result = self.validator.update(
                landmarks,
                width,
                height,
                frame=frame,
            )

            # 3. Dessiner le squelette si disponible.
            draw_skeleton(frame, landmarks)

            # 4. Afficher le statut et le compteur.
            draw_status(frame, result)

        except Exception:
            # Ne pas laisser une erreur de traitement
            # interrompre silencieusement le flux vidéo.
            cv2.putText(
                frame,
                "Erreur d'analyse. Verifie la console.",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(
            frame,
            format="bgr24",
        )


# ---------------------------------------------------------
# SIDEBAR : RÈGLES & CONSIGNES BIOMÉCANIQUES
# ---------------------------------------------------------

with st.sidebar:
    st.header("📋 Critères & Consignes")
    st.markdown(
        r"""
        **Barème d'évaluation (Score sur 100) :**
        - **Profondeur (35-40 pts)** : Casse la parallèle (angle genou $\le 90^\circ$).
        - **Buste (25 pts)** : Reste droit ($\le 45^\circ$, alerte dès $50^\circ$).
        - **Talons (15 pts)** : Reste ancré au sol (décollement $\le 0.06$).
        - **Genoux / Valgus (35 pts)** : Pousse vers l'extérieur (ratio genoux/chevilles $\ge 0.90$).
        - **Tempo (25 pts)** : Descente contrôlée ($\ge 1.0$ seconde).

        ---
        **Validation d'un Squat :**
        - **Score minimal** : $\ge 70/100$
        - **Aucune faute éliminatoire** (No-Rep) :
          - Pas de demi-squat (angle genou $> 100^\circ$)
          - Pas de buste excessivement penché ($> 60^\circ$)
          - Pas de talons décollés ($> 0.15$)
          - Pas d'affaissement des genoux vers l'intérieur ($< 0.75$)
        """
    )

    st.info(
        "💡 **Consignes en direct** :\n"
        "- 🟢 Vert : Répétition correcte / bonne profondeur.\n"
        "- 🔴 Rouge : Correction immédiate (genoux, talons, buste).\n"
        "- 🔵 Bleu : Prêt à démarrer."
    )


# ---------------------------------------------------------
# CHOIX DE LA SOURCE VIDÉO
# ---------------------------------------------------------


source = st.radio(
    "Source vidéo",
    [
        "Webcam en direct",
        "Vidéo enregistrée",
    ],
    horizontal=True,
)


# ---------------------------------------------------------
# MODE 1 : WEBCAM
# ---------------------------------------------------------

if source == "Webcam en direct":

    st.info(
        "Place ton corps entier dans le cadre. "
        "Une vue de profil ou légèrement de trois-quarts permet une analyse "
        "optimale de la profondeur et des genoux."
    )

    st.warning(
        "Le compteur augmente uniquement lorsqu'un cycle complet de squat "
        "avec une profondeur valide est exécuté."
    )

    webrtc_streamer(
        key="ai-squat-live",
        video_processor_factory=SquatVideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )


# ---------------------------------------------------------
# MODE 2 : VIDÉO ENREGISTRÉE
# ---------------------------------------------------------

else:

    uploaded = st.file_uploader(
        "Importer une vidéo de squat",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded is not None:

        if st.button("Analyser la vidéo", type="primary"):

            temp_path = None
            detector = None
            cap = None

            try:
                suffix = Path(uploaded.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False,
                ) as temp_file:
                    temp_file.write(uploaded.getvalue())
                    temp_path = temp_file.name

                cap = cv2.VideoCapture(temp_path)

                if not cap.isOpened():
                    st.error(
                        "Impossible d'ouvrir la vidéo. "
                        "Essaie un autre fichier."
                    )

                else:
                    fps_val = cap.get(cv2.CAP_PROP_FPS)
                    if not fps_val or fps_val <= 0 or np.isnan(fps_val):
                        fps_val = 30.0

                    detector = PoseDetector()
                    validator = RepValidator(fps=float(fps_val))

                    preview = st.empty()
                    m1, m2, m3, m4 = st.columns(4)
                    metric_reps = m1.empty()
                    metric_total = m2.empty()
                    metric_score = m3.empty()
                    metric_view = m4.empty()
                    live_box = st.empty()
                    progress = st.progress(0)

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    frame_number = 0

                    while True:
                        ok, frame = cap.read()

                        if not ok:
                            break

                        frame_number += 1
                        height, width = frame.shape[:2]

                        # Normalisation de la résolution pour fluidifier le traitement (max 720p)
                        if height > 720:
                            scale = 720.0 / height
                            frame = cv2.resize(frame, (int(width * scale), 720))
                            height, width = frame.shape[:2]

                        landmarks = detector.detect(frame)

                        result = validator.update(
                            landmarks,
                            width,
                            height,
                            frame=frame,
                        )

                        draw_skeleton(frame, landmarks)
                        draw_status(frame, result)

                        preview.image(
                            cv2.cvtColor(
                                frame,
                                cv2.COLOR_BGR2RGB,
                            ),
                            channels="RGB",
                            use_container_width=True,
                        )

                        metric_reps.metric("Squats validés", result["correct_reps"])
                        metric_total.metric("Tentatives", result.get("total_reps", 0))
                        last_score = result.get("score")
                        metric_score.metric("Dernier Score", f"{last_score}/100" if last_score is not None else "--")
                        metric_view.metric("Vue", "Profil" if result.get("view") == "side" else "Face")

                        live_instruction = result.get("live_instruction", "")
                        if "Superbe" in live_instruction or "Bonne profondeur" in live_instruction:
                            live_box.success(live_instruction)
                        elif "Attention" in live_instruction or "NON VALIDE" in live_instruction or "Descends" in live_instruction:
                            live_box.warning(live_instruction)
                        else:
                            live_box.info(live_instruction)

                        if total_frames > 0:
                            progress.progress(
                                min(
                                    frame_number / total_frames,
                                    1.0,
                                )
                            )

                    progress.progress(1.0)

                    st.success(
                        "Analyse terminée. "
                        f"Squats valides : {validator.correct_reps} / {len(validator.reps_history)} tentatives."
                    )

                    # Bilan récapitulatif détaillé des répétitions
                    if validator.reps_history:
                        st.subheader("📊 Bilan détaillé des répétitions")
                        reps_data = []
                        for rep in validator.reps_history:
                            reps_data.append({
                                "Répétition": f"#{rep['rep_number']}",
                                "Statut": "✅ Validé" if rep["valid"] else "❌ No Rep",
                                "Score": f"{rep['score']}/100",
                                "Point de vue": "Profil" if rep["view"] == "side" else "Face",
                                "Angle min genou": f"{rep['measured'].get('depth', '--')}°",
                                "Inclinaison max": f"{rep['measured'].get('lean', '--')}°" if 'lean' in rep['measured'] else "--",
                                "Durée": f"{rep['duration_s']}s",
                                "Consigne / Recommandation": rep["recommendation"],
                            })
                        st.dataframe(reps_data, use_container_width=True)


            except Exception as exc:
                st.error(
                    f"Erreur pendant l'analyse : {exc}"
                )

            finally:
                if cap is not None:
                    cap.release()

                if detector is not None:
                    detector.close()

                if temp_path is not None:
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
