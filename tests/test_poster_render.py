"""Tests for src/poster_render.py — the pure-code poster rendering layer.

No network access, no API key: PosterOutput is built by hand here rather
than via PosterAgent, since this module only cares about turning an
already-parsed plan into pixels.
"""

from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from src import poster_render
from src.models import PosterOutput, StyleOutput
from src.poster_render import (
    ANTON_FONT_PATH,
    BALOO2_FONT_PATH,
    BEBAS_NEUE_FONT_PATH,
    DIVIDER_THICKNESS,
    INTER_FONT_PATH,
    MIN_CONTRAST_RATIO,
    MONTSERRAT_FONT_PATH,
    ORBITRON_FONT_PATH,
    OSWALD_FONT_PATH,
    PLAYFAIR_FONT_PATH,
    VARIANT_LABELS,
    _contrast_ratio,
    _draw_divider,
    _draw_text_scrim,
    _extract_hex,
    _resolve_text_color,
    _split_long_word,
    _text_block_bbox,
    _wrap_text,
    render_poster,
    render_poster_variants,
    select_font,
)

SAMPLE_SPEC = PosterOutput(
    headline="Fall Career Fair 2026",
    subtext="Oct 15, 6-9pm at the Student Union",
    background_color="warm terracotta (#C97C5D)",
    text_color="cream (#F5F1ED)",
    accent_color="sage green (#7A9B8E)",
    layout="headline top-center, details bottom-third",
)


def test_select_font_matches_real_style_kit_phrasing():
    """The exact phrasing a real Style Kit has produced for a bold,
    technical font_mood must resolve to Anton, not just a synthetic
    "bold" one-word test case."""
    assert select_font("bold and technical, sans-serif industrial") == ANTON_FONT_PATH


def test_select_font_matches_playful_mood():
    assert select_font("playful and rounded") == BALOO2_FONT_PATH


def test_select_font_matches_elegant_mood():
    assert select_font("elegant and refined, classic serif") == PLAYFAIR_FONT_PATH


def test_select_font_falls_back_to_inter_for_clean_minimal_mood():
    assert select_font("clean and minimal") == INTER_FONT_PATH


def test_select_font_does_not_misfire_on_sans_serif():
    """"sans-serif" contains "serif" as a substring but means the
    opposite — a mood naming it without any other elegant/serif/classic
    wording must NOT resolve to Playfair Display."""
    assert select_font("clean, sans-serif, minimal") == INTER_FONT_PATH


def test_select_font_matches_futuristic_moods_to_orbitron():
    assert select_font("futuristic, sci-fi energy") == ORBITRON_FONT_PATH
    assert select_font("cyberpunk neon vibe") == ORBITRON_FONT_PATH


def test_select_font_does_not_misfire_orbitron_on_technical():
    """Orbitron's sci-fi keywords must never match on the substring
    "tech" inside Anton's own "technical" keyword — otherwise every
    "technical" mood would silently steal Anton's match (see
    test_select_font_matches_real_style_kit_phrasing)."""
    assert select_font("bold and technical, sans-serif industrial") == ANTON_FONT_PATH


def test_select_font_matches_condensed_moods_to_bebas_neue():
    assert select_font("tall, condensed, poster-ready") == BEBAS_NEUE_FONT_PATH


def test_select_font_matches_modern_mood_to_oswald():
    assert select_font("modern and versatile") == OSWALD_FONT_PATH


def test_select_font_matches_professional_moods_to_montserrat():
    assert select_font("professional and corporate") == MONTSERRAT_FONT_PATH


def test_extract_hex_pulls_hex_out_of_a_description():
    assert _extract_hex("warm terracotta (#C97C5D)") == "#C97C5D"


def test_extract_hex_falls_back_when_no_hex_present():
    """LLM output isn't guaranteed to include a hex code — a plain color
    name shouldn't crash rendering, just fall back to a safe default."""
    assert _extract_hex("a nice shade of blue") == "#333333"


def test_wrap_text_splits_long_text_into_multiple_lines():
    """A word-wrap sanity check: given a narrow max_width, a multi-word
    string is split across more than one line, and every line individually
    fits within that width."""
    image = Image.new("RGB", (10, 10))
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)

    lines = _wrap_text(draw, "one two three four five six seven eight", font, max_width=80)

    assert len(lines) > 1
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        assert bbox[2] - bbox[0] <= 80


def test_split_long_word_hard_wraps_a_word_wider_than_max_width():
    """Safety net for the case plain word-wrapping can't help with: a
    single unbreakable token (long URL, run-on string) wider than the
    canvas even alone must still come out as lines that each fit,
    instead of overflowing past the margin uncut."""
    image = Image.new("RGB", (10, 10))
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    long_word = "supercalifragilisticexpialidocious" * 3

    chunks = _split_long_word(draw, long_word, font, max_width=80)

    assert "".join(chunks) == long_word
    for chunk in chunks:
        bbox = draw.textbbox((0, 0), chunk, font=font)
        assert bbox[2] - bbox[0] <= 80


def test_render_poster_writes_a_valid_png_and_svg(tmp_path):
    """End-to-end: render_poster produces a real, openable PNG at the
    requested size, plus a companion SVG with the same stem."""
    output_path = tmp_path / "poster.png"

    result = render_poster(SAMPLE_SPEC, str(output_path), size=(400, 500))

    assert result.png_path == output_path
    assert result.png_path.exists()
    assert result.svg_path == output_path.with_suffix(".svg")
    assert result.svg_path.exists()
    assert result.contrast_warning is None or isinstance(result.contrast_warning, str)
    assert result.assets.background_image is not None

    with Image.open(result.png_path) as image:
        image.verify()
        assert Image.open(result.png_path).size == (400, 500)

    svg_text = result.svg_path.read_text()
    assert svg_text.startswith("<?xml")
    # At this narrow width the headline wraps word-by-word across
    # separate <tspan>s, so check for a word rather than the full phrase.
    assert "Fall" in svg_text
    assert "#C97C5D" in svg_text


def test_render_poster_subtext_uses_the_selected_headline_font(tmp_path):
    """Regression test: the subtext used to stay hardcoded to a default
    font regardless of headline_font_path/style-kit mood — every
    _load_font call (headline's and subtext's) must use the SAME
    selected font family, not a fixed one that never changes."""
    output_path = tmp_path / "poster.png"

    with patch(
        "src.poster_render._load_font", wraps=poster_render._load_font
    ) as mock_load_font:
        render_poster(
            SAMPLE_SPEC,
            str(output_path),
            size=(400, 500),
            headline_font_path=PLAYFAIR_FONT_PATH,
        )

    font_paths_used = {call.args[0] for call in mock_load_font.call_args_list}
    assert font_paths_used == {PLAYFAIR_FONT_PATH}


def test_render_poster_subtext_font_changes_when_a_different_font_is_selected(tmp_path):
    """Same render, two different font selections — the subtext's chosen
    font family must differ between them, proving it actually tracks the
    selector instead of staying fixed."""
    used_font_paths_by_render: list[set] = []

    for font_path in (ANTON_FONT_PATH, PLAYFAIR_FONT_PATH):
        output_path = tmp_path / f"poster-{font_path.stem}.png"
        with patch(
            "src.poster_render._load_font", wraps=poster_render._load_font
        ) as mock_load_font:
            render_poster(
                SAMPLE_SPEC,
                str(output_path),
                size=(400, 500),
                headline_font_path=font_path,
            )
        used_font_paths_by_render.append({call.args[0] for call in mock_load_font.call_args_list})

    assert used_font_paths_by_render[0] == {ANTON_FONT_PATH}
    assert used_font_paths_by_render[1] == {PLAYFAIR_FONT_PATH}
    assert used_font_paths_by_render[0] != used_font_paths_by_render[1]


def test_render_poster_falls_back_to_procedural_background_on_ai_failure(tmp_path):
    """use_ai_background=True with a style kit, but the AI call raises —
    render_poster must still succeed by falling back to the procedural
    gradient+texture background, never crashing poster generation over
    the optional AI feature (missing key, timeout, moderation, network
    error — this covers "any exception" generically)."""
    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="bold",
        layout_tendency="dense, edge-to-edge",
        vibe="energetic",
    )
    output_path = tmp_path / "poster.png"

    def always_fails(*args, **kwargs):
        raise RuntimeError("simulated BFL failure")

    with patch("src.poster_render.generate_ai_background", side_effect=always_fails):
        result = render_poster(
            SAMPLE_SPEC,
            str(output_path),
            size=(400, 500),
            style_kit=style_kit,
            use_ai_background=True,
        )

    assert result.png_path.exists()
    assert result.svg_path.exists()
    with Image.open(result.png_path) as image:
        image.verify()
        assert Image.open(result.png_path).size == (400, 500)


def test_contrast_ratio_flags_a_known_bad_pairing():
    """Light gray text on white is a classic low-contrast pairing —
    well under the 4.5 AA threshold."""
    ratio = _contrast_ratio((200, 200, 200), (255, 255, 255))
    assert ratio < MIN_CONTRAST_RATIO


def test_contrast_ratio_passes_a_known_good_pairing():
    """Pure black on pure white is the maximum possible contrast (21:1),
    comfortably above the 4.5 AA threshold."""
    ratio = _contrast_ratio((0, 0, 0), (255, 255, 255))
    assert ratio >= MIN_CONTRAST_RATIO


def test_resolve_text_color_auto_corrects_an_unlocked_low_contrast_color():
    """A near-white text color against a near-white background fails
    contrast; since it's not locked (came from the AI plan, not a manual
    color-picker edit), it should be swapped for whichever of pure
    black/white contrasts better — here, black."""
    image = Image.new("RGB", (100, 100), (245, 245, 245))
    box = (0, 0, 100, 100)

    resolved_hex, warning = _resolve_text_color(image, box, "#F0F0F0", locked=False)

    assert resolved_hex == "#000000"
    assert warning is False


def test_resolve_text_color_leaves_a_locked_color_untouched_but_warns():
    """A manually-picked color (locked=True) is never overridden, even
    if it fails contrast — only flagged so the UI can show a warning."""
    image = Image.new("RGB", (100, 100), (245, 245, 245))
    box = (0, 0, 100, 100)

    resolved_hex, warning = _resolve_text_color(image, box, "#F0F0F0", locked=True)

    assert resolved_hex == "#F0F0F0"
    assert warning is True


def test_resolve_text_color_leaves_a_passing_color_unchanged():
    """Contrast already clears the threshold — no correction, no warning."""
    image = Image.new("RGB", (100, 100), (255, 255, 255))
    box = (0, 0, 100, 100)

    resolved_hex, warning = _resolve_text_color(image, box, "#000000", locked=False)

    assert resolved_hex == "#000000"
    assert warning is False


def test_render_poster_composites_accent_elements_when_requested(tmp_path):
    """use_accent_elements=True fetches accent images (mocked here) and
    the resulting PosterRenderResult carries them back in .assets for
    caching — the same mechanism a free re-render reuses."""
    from PIL import Image as PILImage

    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="bold",
        layout_tendency="dense, edge-to-edge",
        vibe="energetic",
    )
    output_path = tmp_path / "poster.png"

    def fake_accent_element(*args, **kwargs):
        buffer_image = PILImage.new("RGBA", (64, 64), (255, 0, 0, 255))
        import io

        buffer = io.BytesIO()
        buffer_image.save(buffer, format="PNG")
        return buffer.getvalue()

    with patch("src.poster_render.generate_accent_element", side_effect=fake_accent_element):
        result = render_poster(
            SAMPLE_SPEC,
            str(output_path),
            size=(400, 500),
            style_kit=style_kit,
            use_accent_elements=True,
        )

    assert result.png_path.exists()
    assert len(result.assets.accent_images) == 2


def test_render_poster_variants_produces_three_genuinely_different_treatments(tmp_path):
    """The 3 variants must differ in font, layout position, AND accent
    color usage — not 3 identical renders of the same choices with
    different filenames."""
    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="bold and technical",
        layout_tendency="dense, edge-to-edge",
        vibe="energetic",
    )

    variants = render_poster_variants(SAMPLE_SPEC, str(tmp_path), size=(400, 500), style_kit=style_kit)

    assert [v.label for v in variants] == list(VARIANT_LABELS)
    assert len(variants) == 3

    font_paths = [v.font_path for v in variants]
    assert len(set(font_paths)) == 3, "all 3 variants must use a different font"

    layouts = [v.spec.layout for v in variants]
    assert len(set(layouts)) == 3, "all 3 variants must use a different layout position"

    color_pairs = [(v.spec.text_color, v.spec.accent_color) for v in variants]
    assert len(set(color_pairs)) == 3, "all 3 variants must use accent color differently"

    for variant in variants:
        assert variant.result.png_path.exists()
        with Image.open(variant.result.png_path) as image:
            image.verify()


def test_render_poster_variants_reuses_the_same_background_across_all_three(tmp_path):
    """The 3 variants must share one background — resolved once and
    passed back into each per-variant render via `assets=`, never
    rebuilt from scratch per variant (that would defeat the whole
    point of the single-background cost guarantee, even for the free
    procedural background)."""
    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="clean and minimal",
        layout_tendency="centered",
        vibe="calm",
    )

    with patch(
        "src.poster_render._gradient_background", wraps=poster_render._gradient_background
    ) as mock_gradient:
        render_poster_variants(SAMPLE_SPEC, str(tmp_path), size=(400, 500), style_kit=style_kit)

    assert mock_gradient.call_count == 1


def test_render_poster_variants_makes_exactly_one_ai_background_call(tmp_path):
    """The whole point of PART 2: 3 variants must never triple the paid
    Flux API cost by generating 3 separate AI backgrounds — exactly one
    generate_ai_background call, reused by all 3 variants."""
    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="bold",
        layout_tendency="dense, edge-to-edge",
        vibe="energetic",
    )

    def fake_ai_background(*args, **kwargs):
        import io as _io

        buffer = _io.BytesIO()
        Image.new("RGB", (64, 64), (200, 100, 50)).save(buffer, format="PNG")
        return buffer.getvalue()

    with patch(
        "src.poster_render.generate_ai_background", side_effect=fake_ai_background
    ) as mock_generate:
        variants = render_poster_variants(
            SAMPLE_SPEC,
            str(tmp_path),
            size=(400, 500),
            style_kit=style_kit,
            use_ai_background=True,
        )

    assert mock_generate.call_count == 1
    assert len(variants) == 3
    for variant in variants:
        assert variant.result.png_path.exists()


def test_render_poster_variants_respects_contrast_safety_check(tmp_path):
    """PART 4 carryover check: the "Minimal" variant deliberately
    collapses text_color and accent_color to the same value (see
    _variant_color_treatment) — if that collapsed color fails WCAG
    contrast against the shared background, the existing
    auto-correction safety net must still kick in exactly like it does
    for a normal single-poster render, not get silently bypassed by the
    variant machinery."""
    # A near-white text/accent color against a near-white background
    # fails contrast — same setup as
    # test_resolve_text_color_auto_corrects_an_unlocked_low_contrast_color,
    # but exercised end-to-end through render_poster_variants this time.
    spec = replace(
        SAMPLE_SPEC,
        background_color="#F5F5F5",
        text_color="#F0F0F0",
        accent_color="#EDEDED",
    )
    style_kit = StyleOutput(
        colors=["#F5F5F5"], font_mood="clean and minimal", layout_tendency="centered", vibe="calm"
    )

    variants = render_poster_variants(spec, str(tmp_path), size=(400, 500), style_kit=style_kit)

    minimal_variant = variants[VARIANT_LABELS.index("Minimal")]
    # Every variant is unlocked (lock_colors defaults to False), so the
    # near-white/near-white pairing above must have been auto-corrected
    # to pure black/white — same guarantee _resolve_text_color already
    # gives a normal single-poster render — leaving no contrast warning.
    assert minimal_variant.result.contrast_warning is None


def test_text_block_bbox_is_tight_to_the_widest_line_not_full_canvas_width():
    """The scrim's bounding box must hug the actual rendered text (the
    widest line sets its width), not span the full canvas — otherwise
    the scrim would look like a banner rather than a tight panel."""
    image = Image.new("RGB", (10, 10))
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)

    left, top, right, bottom = _text_block_bbox(
        draw, ["hello", "hi"], font, canvas_width=400, top_y=50, block_height=60
    )

    hello_width = draw.textbbox((0, 0), "hello", font=font)[2]
    assert right - left == hello_width, "box width must match the WIDEST line, not the canvas"
    assert right - left < 400, "box must be tight, not full canvas width"
    # Horizontally centered on the canvas.
    assert left == (400 - hello_width) // 2
    assert (top, bottom) == (50, 110)


def test_render_poster_draws_a_scrim_behind_text_when_enabled(tmp_path):
    """use_text_scrim=True must visibly change pixels behind the text
    compared to use_text_scrim=False — a scrim that isn't actually drawn
    would render byte-identical output."""
    on_path = tmp_path / "scrim_on.png"
    off_path = tmp_path / "scrim_off.png"

    render_poster(SAMPLE_SPEC, str(on_path), size=(1080, 1350), use_text_scrim=True)
    render_poster(SAMPLE_SPEC, str(off_path), size=(1080, 1350), use_text_scrim=False)

    with Image.open(on_path) as on_image, Image.open(off_path) as off_image:
        from PIL import ImageChops

        diff = ImageChops.difference(on_image.convert("RGB"), off_image.convert("RGB"))
        assert diff.getbbox() is not None, "scrim must change rendered pixels"


def test_render_poster_skips_the_scrim_when_disabled(tmp_path):
    """use_text_scrim=False must render successfully with no scrim panel
    — checked directly against _draw_text_scrim never running via a spy,
    rather than inferring it from pixels."""
    output_path = tmp_path / "poster.png"

    with patch(
        "src.poster_render._draw_text_scrim", wraps=poster_render._draw_text_scrim
    ) as mock_scrim:
        render_poster(SAMPLE_SPEC, str(output_path), size=(1080, 1350), use_text_scrim=False)

    mock_scrim.assert_not_called()


def test_render_poster_draws_two_scrims_when_enabled(tmp_path):
    """Headline and subtext scrims are independent — both must be drawn
    (not just one), since they can need different widths/positions."""
    output_path = tmp_path / "poster.png"

    with patch(
        "src.poster_render._draw_text_scrim", wraps=poster_render._draw_text_scrim
    ) as mock_scrim:
        render_poster(SAMPLE_SPEC, str(output_path), size=(1080, 1350), use_text_scrim=True)

    assert mock_scrim.call_count == 2


def test_draw_text_scrim_blends_background_hex_at_reduced_opacity():
    """The scrim pixel must be a BLEND of the background color and
    whatever was underneath — not the pure background color (that would
    mean full opacity, contradicting the 55-65% alpha spec) and not the
    original color unchanged (that would mean nothing was drawn)."""
    size = (400, 300)
    base = Image.new("RGB", size, (255, 255, 255))
    box = (150, 100, 250, 150)

    result = _draw_text_scrim(base, box, "#336655", size)

    center_pixel = result.getpixel((200, 125))
    assert center_pixel != (255, 255, 255), "scrim must actually change the pixel"
    assert center_pixel != (0x33, 0x66, 0x55), "scrim must be translucent, not fully opaque"

    # Well outside the padded box, pixels must be untouched.
    assert result.getpixel((10, 10)) == (255, 255, 255)


def test_draw_text_scrim_pads_and_clamps_to_the_canvas():
    """A box near the canvas edge must not push the scrim off-canvas —
    padding is clamped, not just added unconditionally."""
    size = (200, 200)
    base = Image.new("RGB", size, (255, 255, 255))
    # A box whose padded extent would go negative/over the edge on
    # every side.
    box = (5, 5, 195, 195)

    result = _draw_text_scrim(base, box, "#336655", size)
    assert result.size == size


def test_draw_divider_crisp_when_not_softened():
    """Procedural-background path (soften=False): the divider pixel must
    be the EXACT accent color with no blending, and a pixel outside the
    line's thickness must be completely untouched — a hard, solid line."""
    size = (200, 100)
    y = 50

    result = _draw_divider(Image.new("RGB", size, (255, 255, 255)), size, y, "#336655", soften=False)

    x_center = size[0] // 2
    y_center = int(y + DIVIDER_THICKNESS / 2)
    assert result.getpixel((x_center, y_center)) == (0x33, 0x66, 0x55)
    assert result.getpixel((x_center, y_center - 4)) == (255, 255, 255)


def test_draw_divider_softened_blurs_and_reduces_opacity():
    """AI-background path (soften=True): the divider must differ from
    the crisp version in both ways the task asks for — reduced opacity
    at the line's center (not the pure accent color) AND blur bleed
    beyond the line's nominal thickness (a pixel that stays pure white
    in the crisp version picks up color in the softened one)."""
    size = (200, 100)
    y = 50

    crisp = _draw_divider(Image.new("RGB", size, (255, 255, 255)), size, y, "#336655", soften=False)
    soft = _draw_divider(Image.new("RGB", size, (255, 255, 255)), size, y, "#336655", soften=True)

    x_center = size[0] // 2
    y_center = int(y + DIVIDER_THICKNESS / 2)

    assert soft.getpixel((x_center, y_center)) != crisp.getpixel((x_center, y_center))

    bleed_point = (x_center, y_center - 4)
    assert crisp.getpixel(bleed_point) == (255, 255, 255)
    assert soft.getpixel(bleed_point) != (255, 255, 255)


def test_draw_divider_not_softened_returns_the_same_image_object():
    """soften=False must not pay for any overlay/compositing — it draws
    directly onto and returns the SAME image object, not a new one."""
    size = (200, 100)
    image = Image.new("RGB", size, (255, 255, 255))

    result = _draw_divider(image, size, 50, "#336655", soften=False)

    assert result is image


def test_render_poster_wires_ai_background_flag_to_divider_softening(tmp_path):
    """render_poster must call _draw_divider with soften=True exactly
    when use_ai_background=True, and soften=False otherwise. Checked via
    the actual call argument rather than comparing rendered pixels
    between an AI and a procedural poster — those also differ in their
    background CONTENT, which would conflate "different background" with
    "different divider treatment" and prove the wrong thing.
    """
    style_kit = StyleOutput(
        colors=["warm terracotta (#C97C5D)"],
        font_mood="bold",
        layout_tendency="dense, edge-to-edge",
        vibe="energetic",
    )

    def fake_ai_background(*args, **kwargs):
        import io

        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (200, 100, 50)).save(buffer, format="PNG")
        return buffer.getvalue()

    with (
        patch("src.poster_render.generate_ai_background", side_effect=fake_ai_background),
        patch(
            "src.poster_render._draw_divider", wraps=poster_render._draw_divider
        ) as mock_divider,
    ):
        render_poster(
            SAMPLE_SPEC, str(tmp_path / "ai.png"), size=(400, 500), style_kit=style_kit,
            use_ai_background=True, use_text_scrim=False,
        )
    assert mock_divider.call_args.kwargs["soften"] is True

    with patch(
        "src.poster_render._draw_divider", wraps=poster_render._draw_divider
    ) as mock_divider:
        render_poster(
            SAMPLE_SPEC, str(tmp_path / "procedural.png"), size=(400, 500), style_kit=style_kit,
            use_ai_background=False, use_text_scrim=False,
        )
    assert mock_divider.call_args.kwargs["soften"] is False
