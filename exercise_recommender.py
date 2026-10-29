#!/usr/bin/env python3
"""
Exercise recommender (deterministic tool, no LLM).

Given an exercise that was just performed correctly, suggest similar exercises that train the
same muscles. Candidates come from a small knowledge base; each is scored on
  - how many of its muscle-head emphases match the one just trained  (x3 each)
  - whether it uses the same equipment                                (+1)
and a variety penalty (-0.5 per already-picked exercise with the same equipment) keeps the list
from being three variations of the same thing.

    python exercise_recommender.py tricep --equipment cable_rope --emphasis long_head \
           --current "Overhead cable rope extension"
"""
import argparse

# name, equipment, emphasis tags, level, why
KB = {
    "tricep": [
        ("Overhead cable rope extension",     "cable_rope", ["long_head"],                 "intermediate", "long head loaded in a stretched position"),
        ("Single-arm dumbbell overhead extension", "dumbbell", ["long_head"],             "beginner",     "same overhead pattern, one arm at a time"),
        ("Two-hand dumbbell overhead extension",   "dumbbell", ["long_head"],             "beginner",     "same overhead pattern, easy to load progressively"),
        ("Skull crushers",                    "ez_bar",     ["long_head", "medial_head"],  "intermediate", "lying extension that also loads the long head"),
        ("Rope pushdown",                     "cable_rope", ["lateral_head"],              "beginner",     "constant cable tension, elbows fixed at the sides"),
        ("Dumbbell kickbacks",                "dumbbell",   ["lateral_head"],              "beginner",     "peak contraction at full extension"),
        ("Close-grip push-ups",               "bodyweight", ["lateral_head", "medial_head"], "beginner",    "compound movement, no equipment needed"),
        ("Bench dips",                        "bodyweight", ["medial_head", "lateral_head"], "beginner",    "bodyweight triceps volume"),
        ("Close-grip bench press",            "barbell",    ["medial_head", "lateral_head"], "intermediate", "heavy compound triceps lift"),
    ],
    "bicep_curl": [
        ("Incline dumbbell curl",  "dumbbell",   ["long_head"],  "intermediate", "stretched position loads the long head"),
        ("Hammer curl",            "dumbbell",   ["brachialis"], "beginner",     "thicker arm and stronger grip"),
        ("Cable curl",             "cable",      ["short_head"], "beginner",     "constant tension through the range"),
        ("Preacher curl",          "ez_bar",     ["short_head"], "intermediate", "removes momentum"),
        ("Chin-ups",               "bodyweight", ["short_head", "long_head"], "intermediate", "compound pull that loads the biceps"),
    ],
    "squat": [
        ("Goblet squat",           "dumbbell",   ["quads"],      "beginner",     "teaches an upright torso"),
        ("Front squat",            "barbell",    ["quads"],      "intermediate", "more quad and core demand"),
        ("Bulgarian split squat",  "dumbbell",   ["quads", "glutes"], "intermediate", "single-leg strength and balance"),
        ("Leg press",              "machine",    ["quads", "glutes"], "beginner", "heavy loading with less balance demand"),
        ("Walking lunges",         "bodyweight", ["glutes", "quads"], "beginner", "unilateral leg work"),
    ],
    "push_up": [
        ("Diamond push-ups",       "bodyweight", ["triceps"],    "intermediate", "more triceps emphasis"),
        ("Incline push-ups",       "bodyweight", ["chest"],      "beginner",     "easier angle to build volume"),
        ("Pike push-ups",          "bodyweight", ["shoulders"],  "intermediate", "shoulder-dominant push"),
        ("Dumbbell bench press",   "dumbbell",   ["chest"],      "beginner",     "loadable chest press"),
        ("Chest dips",             "bodyweight", ["chest", "triceps"], "advanced", "heavy bodyweight push"),
    ],
    "shoulder": [
        ("Lateral raises",         "dumbbell",   ["side_delts"], "beginner",     "shoulder width"),
        ("Arnold press",           "dumbbell",   ["front_delts", "side_delts"], "intermediate", "longer range of motion"),
        ("Face pulls",             "cable_rope", ["rear_delts"], "beginner",     "shoulder health and posture"),
        ("Front raises",           "dumbbell",   ["front_delts"], "beginner",    "isolated front delts"),
    ],
    "back": [
        ("Lat pulldown",           "cable",      ["lats"],       "beginner",     "vertical pull, easy to scale"),
        ("Seated cable row",       "cable",      ["mid_back"],   "beginner",     "horizontal pull"),
        ("One-arm dumbbell row",   "dumbbell",   ["lats", "mid_back"], "beginner", "unilateral back work"),
        ("Pull-ups",               "bodyweight", ["lats"],       "advanced",     "the standard vertical pull"),
    ],
    "abs": [
        ("Plank",                  "bodyweight", ["core_stability"], "beginner", "anti-extension core strength"),
        ("Hanging knee raises",    "bodyweight", ["lower_abs"],  "intermediate", "lower abs and grip"),
        ("Cable crunch",           "cable_rope", ["upper_abs"],  "intermediate", "loadable spinal flexion"),
        ("Dead bug",               "bodyweight", ["core_stability"], "beginner", "controlled core work"),
    ],
}


def recommend(exercise, equipment=None, emphasis=None, current=None, n=3):
    """Return up to n dicts {name, equipment, level, why, score}, best first."""
    emphasis = set(emphasis or [])
    cur = (current or "").strip().lower()
    pool = [e for e in KB.get(exercise, []) if e[0].lower() != cur]
    picked, used_equipment = [], []
    for _ in range(min(n, len(pool))):
        def score(e):
            s = 3 * len(emphasis & set(e[2])) + (1 if equipment and e[1] == equipment else 0)
            return s - 0.5 * used_equipment.count(e[1])
        best = max(pool, key=lambda e: (score(e), -KB[exercise].index(e)))
        picked.append(dict(name=best[0], equipment=best[1], level=best[3], why=best[4],
                           score=round(score(best), 1)))
        used_equipment.append(best[1])
        pool.remove(best)
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exercise", choices=sorted(KB))
    ap.add_argument("--equipment")
    ap.add_argument("--emphasis", nargs="*", default=[])
    ap.add_argument("--current")
    ap.add_argument("-n", type=int, default=3)
    a = ap.parse_args()
    for i, r in enumerate(recommend(a.exercise, a.equipment, a.emphasis, a.current, a.n), 1):
        print(f"{i}. {r['name']} ({r['equipment']}, {r['level']}) - {r['why']}  [score {r['score']}]")
