"""Rule-based textual justifications — WHY this verdict.

The model outputs probabilities + a Grad-CAM heatmap. This module turns those
signals into a human-readable justification, both for tumour findings and for
"no abnormality" verdicts. Thresholds are deliberately conservative and the
text always carries a research-use disclaimer (this is not a medical device).
"""

from __future__ import annotations

import math

from emergen.config import DISPLAY_NAMES

DISCLAIMER = (
    "Research aid only — not a medical diagnosis. "
    "Confirm with a qualified radiologist and the full clinical context."
)


def softmax_entropy(probs: list[float]) -> float:
    return float(-sum(p * math.log(p + 1e-12) for p in probs))


def build_justification(
    probs: list[float],
    labels: list[str],
    cam_info: dict | None,
    focal_score: float = 0.0,
) -> dict:
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top, second = order[0], order[1]
    conf, margin = float(probs[top]), float(probs[top] - probs[second])
    entropy = softmax_entropy([float(p) for p in probs])
    verdict = labels[top]
    is_normal = verdict == "notumor"

    if conf >= 0.80 and margin >= 0.40:
        certainty = "high"
    elif conf >= 0.55 and margin >= 0.15:
        certainty = "moderate"
    else:
        certainty = "low"

    ranking = ", ".join(f"{labels[i]} {probs[i]:.2f}" for i in order)
    parts: list[str] = []

    if is_normal:
        parts.append(
            f"The classifier assigns the highest probability to 'no tumour' "
            f"(p={conf:.2f}, margin over runner-up {labels[second]} = {margin:.2f}, "
            f"entropy = {entropy:.2f})."
        )
        if cam_info is None and focal_score < 0.05:
            parts.append(
                "The Grad-CAM saliency map shows no strong focal hotspot "
                f"(activated fraction {focal_score:.2f}); activation is diffuse and "
                "low, which is the pattern expected when no discrete lesion drives "
                "the decision."
            )
        elif cam_info is not None:
            parts.append(
                f"Saliency shows only a weak diffuse focus in the {cam_info['location']} "
                f"(coverage {cam_info['coverage']:.2f}), below the level typical of a "
                "discrete tumour — consistent with normal anatomical variation rather "
                "than a lesion."
            )
        parts.append(
            "Taken together — top-ranked normal class plus absence of a convincing "
            "focal lesion signature — the image is read as NO ABNORMALITY by this model."
        )
    else:
        name = DISPLAY_NAMES.get(verdict, verdict)
        parts.append(
            f"The classifier ranks '{verdict}' ({name}) first with p={conf:.2f}, "
            f"{margin:.2f} ahead of '{labels[second]}' (entropy {entropy:.2f})."
        )
        if cam_info is not None:
            parts.append(
                f"Grad-CAM localises the decisive evidence to the {cam_info['location']} "
                f"(bbox x[{cam_info['x_min']:.2f}–{cam_info['x_max']:.2f}] "
                f"y[{cam_info['y_min']:.2f}–{cam_info['y_max']:.2f}], "
                f"coverage {cam_info['coverage']:.2f}, peak {cam_info['peak']:.2f}): "
                "a focal hotspot of the kind produced when a discrete lesion, rather "
                "than background anatomy, drives the score."
            )
        else:
            parts.append(
                "Grad-CAM shows a diffuse rather than sharply focal pattern; the class "
                "scores alone support the verdict but localisation is weak — treat the "
                "region cue with caution."
            )
        parts.append(
            f"Full class ranking: {ranking}. The runner-up gap and the focal saliency "
            f"together justify a {certainty}-certainty '{verdict}' call over 'no tumour'."
        )

    if certainty == "low":
        parts.append(
            "Caution: confidence is LOW (close runner-up / high entropy). "
            "Recommend expert review and, if available, additional sequences or views."
        )

    parts.append(DISCLAIMER)
    return {
        "verdict": verdict,
        "display": DISPLAY_NAMES.get(verdict, verdict),
        "is_normal": is_normal,
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "entropy": round(entropy, 4),
        "certainty": certainty,
        "ranking": {labels[i]: round(float(probs[i]), 4) for i in order},
        "text": " ".join(parts),
    }
