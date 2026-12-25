"""Prompts in the structured-JSON form Cosmos 3 was trained on.

Cosmos 3 captions are JSON objects (subjects, background, lighting, aesthetics, cinematography, style, ...,
resolution, duration, fps). A short plain sentence is out of distribution and conditions the model weakly, so the
studio wraps a scene description and a style preset into the same schema.
"""
from __future__ import annotations

import json

STYLES = {
    "photo": dict(medium="Live-action video", style="Realistic handheld footage, natural colours, sharp detail",
                  colors="Natural, true-to-life colours", mood="Calm, everyday"),
    "watercolor": dict(medium="Hand-painted watercolor animation", colors="Soft translucent washes, pastel tones bleeding into wet paper",
                       style="Watercolor painting with visible paper grain, loose brushwork and soft pigment edges", mood="Gentle, airy, dreamlike"),
    "oil": dict(medium="Oil painting animation", colors="Rich saturated pigments, warm ochres and deep blues",
                style="Impasto oil painting with thick visible brush strokes on canvas, in the manner of the post-impressionists", mood="Vivid, expressive"),
    "pencil": dict(medium="Hand-drawn pencil sketch animation", colors="Monochrome graphite greys on off-white paper",
                   style="Detailed graphite pencil drawing with cross-hatching and sketch lines", mood="Quiet, studious"),
    "anime": dict(medium="2D cel animation", colors="Clean flat colours with bright highlights and soft gradient skies",
                  style="Japanese anime film style, crisp line art, cel shading, painted backgrounds", mood="Warm, nostalgic"),
    "clay": dict(medium="Stop-motion claymation", colors="Matte saturated plasticine colours",
                 style="Claymation with hand-sculpted plasticine figures, fingerprints and soft studio lighting", mood="Playful, handmade"),
    "cyberpunk": dict(medium="Cinematic sci-fi footage", colors="Neon magenta and cyan against deep shadow, wet reflections",
                      style="Cyberpunk night city aesthetic, neon signs, holograms, rain-slick surfaces, volumetric haze", mood="Moody, electric"),
    "pixar": dict(medium="3D computer-animated feature film", colors="Warm, saturated, softly lit colours with smooth gradients",
                  style="Stylized 3D animated film look, smooth rounded shapes, big expressive eyes, subsurface-scattered skin, soft global illumination", mood="Friendly, cinematic"),
    "comic": dict(medium="Ink and colour comic book illustration", colors="Bold flat colours, strong black outlines, halftone dot shading",
                  style="Graphic novel comic book art with thick ink outlines, cel shading and halftone dots", mood="Punchy, graphic"),
    "lego": dict(medium="Stop-motion brick animation", colors="Glossy primary plastic colours",
                 style="Everything is built from small plastic toy bricks, studs visible, macro photography", mood="Playful, miniature"),
}


def structured_prompt(scene: str, style: str = "watercolor", width: int = 448, height: int = 256, fps: float = 24.0,
                      seconds: float = 5.0, motion: str = "The camera follows the live scene; motion is smooth and continuous") -> str:
    """Wrap a scene description and a style (preset name or free text) into a Cosmos 3 JSON caption."""
    st = STYLES.get(style) or dict(medium=style, style=style, colors=f"Colours typical of {style}", mood="Consistent with the style")
    g = __import__("math").gcd(width, height)
    caption = {
        "subjects": [{"description": scene, "appearance_details": f"Rendered as: {st['style']}", "action": motion,
                      "state_changes": "Appearance stays consistent from frame to frame"}],
        "background_setting": f"The surroundings of the scene, rendered in the same style: {st['style']}",
        "lighting": {"conditions": "Even, natural lighting", "direction": "Soft front light", "shadows": "Soft shadows"},
        "aesthetics": {"composition": "Stable framing that keeps the layout of the scene", "color_scheme": st["colors"],
                       "mood_atmosphere": st["mood"], "patterns": ""},
        "cinematography": {"camera_motion": "Mostly static camera", "framing": "Medium shot", "camera_angle": "Eye-level",
                           "depth_of_field": "Deep", "focus": "The whole scene in focus", "lens_focal_length": "Standard"},
        "style_medium": st["medium"],
        "artistic_style": st["style"],
        "context": f"{scene} {st['style']}.",
        "actions": [{"time": f"0:00-0:{int(seconds):02d}", "description": motion}],
        "text_and_signage_elements": [],
        "segments": [{"segment_index": 0, "time_range": f"0:00-0:{int(seconds):02d}", "description": f"{scene} {motion}.",
                      "key_changes": "Smooth continuous motion", "camera": "Mostly static"}],
        "transitions": [],
        "temporal_caption": f"{scene} {motion}. The whole video is {st['style']}.",
        "audio_description": "",
        "resolution": {"W": width, "H": height},
        "aspect_ratio": f"{width // g},{height // g}",
        "duration": f"{int(seconds)}s",
        "fps": int(fps),
    }
    return json.dumps(caption)
