"""
scene_analyzer.py
-----------------
Converts YOLO-detected objects into a rich, detailed scene description.
Sends full context to Gemma so captions are precise and specific.
Zero API cost — pure Python logic.
"""

# ─── Object groupings ─────────────────────────────────────────────────────────

PEOPLE = {"person"}

FITNESS = {"dumbbell", "barbell", "sports ball", "tennis racket",
           "baseball bat", "frisbee", "skateboard", "snowboard",
           "skis", "surfboard", "bicycle"}

FOOD_DRINK = {"cup", "wine glass", "bottle", "bowl", "fork", "knife",
              "spoon", "pizza", "hot dog", "sandwich", "donut",
              "cake", "banana", "apple", "orange", "broccoli",
              "carrot", "dining table"}

TECH = {"laptop", "cell phone", "keyboard", "mouse", "remote",
        "tv", "monitor", "tablet"}

FURNITURE = {"chair", "couch", "bed", "bench", "desk", "table"}

OUTDOORS = {"car", "truck", "bus", "motorcycle", "bicycle",
            "boat", "airplane", "train", "traffic light",
            "stop sign", "fire hydrant", "parking meter"}

NATURE = {"bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe",
          "potted plant", "vase", "flower"}

BAGS = {"backpack", "handbag", "suitcase", "tie"}

SPORT_SCENE = {"sports ball", "tennis racket", "baseball bat",
               "baseball glove", "frisbee", "skateboard",
               "snowboard", "skis", "surfboard", "kite"}

SOCIAL = {"wine glass", "bottle", "cup", "dining table"}

SLEEP = {"bed", "pillow"}

BEACH = {"surfboard", "umbrella", "frisbee"}

OFFICE = {"laptop", "keyboard", "mouse", "monitor", "chair", "desk"}

KITCHEN = {"refrigerator", "oven", "microwave", "sink",
           "toaster", "blender"}


# ─── Scene template rules ────────────────────────────────────────────────────
# Each rule: (required_set, bonus_set, scene_label, priority)
# Higher priority wins when multiple rules match equally.

SCENE_RULES = [
    # ── Gym / fitness ──
    ({"person"}, {"dumbbell", "barbell", "sports ball", "bottle"},   "gym workout session",           10),
    ({"person"}, {"bicycle"},                                         "cycling session",                8),
    ({"person"}, {"skateboard"},                                      "skating session",                8),
    ({"person"}, {"surfboard"},                                       "surfing at the beach",           9),
    ({"person"}, {"snowboard", "skis"},                               "hitting the slopes",             9),
    ({"person"}, {"tennis racket", "sports ball"},                    "tennis match",                   9),

    # ── Study / work ──
    ({"person"}, {"laptop", "cup", "chair"},                          "student grinding in a café",    10),
    ({"person"}, {"laptop", "cup"},                                    "working remotely",               8),
    ({"laptop"},  {"cup", "keyboard", "mouse"},                        "deep work mode at the desk",    7),
    ({"person"}, {"laptop"},                                           "late night laptop session",      6),

    # ── Food & dining ──
    ({"person"}, {"dining table", "wine glass", "cup"},               "dinner date night",             10),
    ({"person"}, {"dining table", "cup"},                             "casual meal out",                8),
    ({"dining table"}, {"pizza", "hot dog", "sandwich"},              "foodie moment",                  7),
    ({"person"}, {"pizza"},                                           "pizza night sorted",             8),
    ({"person"}, {"cup"},                                             "coffee o'clock",                 5),

    # ── Outdoors / travel ──
    ({"person"}, {"suitcase", "backpack"},                            "travel mode activated",         10),
    ({"person"}, {"backpack"},                                        "adventure awaits",               7),
    ({"car"},    {"person", "suitcase"},                              "road trip vibes",                9),
    ({"car"},    {"person"},                                          "on the road",                    6),
    ({"boat"},   set(),                                               "out on the open water",          7),
    ({"airplane"}, set(),                                             "jet-setting lifestyle",          9),
    ({"train"},  set(),                                               "catching the train",             7),

    # ── Pets ──
    ({"dog"},    {"person"},                                          "dog parent life",               10),
    ({"cat"},    {"person"},                                          "cat person energy",             10),
    ({"dog"},    set(),                                               "paw-some moment",                7),
    ({"cat"},    set(),                                               "cat being a cat",                7),
    ({"horse"},  {"person"},                                          "horse riding vibes",            10),
    ({"bird"},   set(),                                               "peaceful moment in nature",      6),

    # ── Party / social ──
    ({"person"}, {"bottle", "wine glass", "cup"},                    "night out with the squad",      10),
    ({"person"}, {"wine glass"},                                      "wine night",                     8),

    # ── Beach / nature ──
    ({"person"}, {"surfboard", "umbrella"},                          "beach day getaway",             10),
    ({"person"}, {"umbrella"},                                        "rainy day mood",                 6),
    ({"person"}, {"potted plant", "vase"},                           "plant parent life",              7),

    # ── Home / chill ──
    ({"person"}, {"couch", "tv"},                                    "couch locked, no plans",        9),
    ({"person"}, {"bed"},                                            "bed rotting era",                8),
    ({"person"}, {"couch"},                                          "chilling at home",               7),

    # ── Phone ──
    ({"person"}, {"cell phone"},                                     "chronically online",             8),

    # ── Generic fallback ──
    ({"person"}, set(),                                              "capturing the moment",           1),
]


# ─── Detail enrichment phrases ────────────────────────────────────────────────

DETAIL_PHRASES = {
    # Tech
    "laptop":      "with a laptop open",
    "cell phone":  "phone in hand",
    "keyboard":    "at a keyboard",
    "monitor":     "in front of a monitor",
    "tv":          "watching TV",

    # Drink / food
    "cup":         "with a coffee/drink",
    "wine glass":  "with a wine glass",
    "bottle":      "with a bottle nearby",
    "pizza":       "with pizza",
    "cake":        "with a cake",
    "donut":       "surrounded by donuts",

    # Fitness
    "dumbbell":    "holding dumbbells",
    "sports ball": "with a sports ball",
    "bicycle":     "on a bicycle",
    "skateboard":  "on a skateboard",
    "surfboard":   "with a surfboard",

    # Nature / animals
    "dog":         "with a dog",
    "cat":         "with a cat",
    "horse":       "with a horse",
    "bird":        "near birds",
    "potted plant":"surrounded by plants",

    # Travel
    "suitcase":    "luggage packed",
    "backpack":    "backpack on",
    "airplane":    "at the airport",
    "boat":        "on a boat",

    # Furniture / environment
    "couch":       "on the couch",
    "bed":         "in bed",
    "bench":       "on a bench",
    "chair":       "seated",
    "dining table":"at the table",

    # Social
    "wine glass":  "with wine",
    "umbrella":    "under an umbrella",
}


def build_rich_description(detected_objects: list[str]) -> str:
    """
    Build a detailed, multi-part scene description from detected objects.
    
    Instead of just "student studying in a café", returns something like:
    "student grinding in a café with a laptop open, coffee nearby, seated at a chair"
    
    This gives Gemma much more context for precise captions.
    """
    obj_set = set(o.lower().strip() for o in detected_objects)

    # ── Step 1: Find best matching scene label ────────────────────────────────
    best_label = "an interesting moment"
    best_score = -1
    best_priority = -1

    for required, bonus, label, priority in SCENE_RULES:
        if not required.issubset(obj_set):
            continue
        score = len(bonus & obj_set)
        # Prefer higher score, break ties by priority
        if score > best_score or (score == best_score and priority > best_priority):
            best_score = score
            best_priority = priority
            best_label = label

    # ── Step 2: Collect detail phrases for detected objects ───────────────────
    details = []
    used_phrases = set()

    # Sort by DETAIL_PHRASES key so most specific details come first
    for obj in detected_objects:
        obj_lower = obj.lower().strip()
        if obj_lower in DETAIL_PHRASES:
            phrase = DETAIL_PHRASES[obj_lower]
            if phrase not in used_phrases:
                used_phrases.add(phrase)
                details.append(phrase)

    # ── Step 3: Count people ──────────────────────────────────────────────────
    people_count = detected_objects.count("person")
    if people_count == 2:
        best_label = best_label.replace("person", "two people")
    elif people_count >= 3:
        best_label = best_label.replace("person", f"a group of {people_count} people")

    # ── Step 4: Assemble full description ─────────────────────────────────────
    # Keep top 4 detail phrases to avoid overly long prompts
    top_details = details[:4]

    if top_details:
        description = f"{best_label}, {', '.join(top_details)}"
    else:
        description = best_label

    return description


def format_objects_for_display(detections: list) -> str:
    """
    Accept either list[str] or list[dict] and return display string.
    """
    if not detections:
        return "no objects detected"
    if isinstance(detections[0], dict):
        return ", ".join(d["name"] for d in detections)
    return ", ".join(dict.fromkeys(str(o).lower() for o in detections))
