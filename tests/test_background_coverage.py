"""A small object under the MIDDLE of white text must not count as the text's background.

Found by checking why a "painting order ignored" mutant survived: the colour behind the text was
taken from the topmost shape that contained the text's centre point, however small. An attacker
could draw a 4 x 4 pt black box under the middle of white keywords and make them look
"white on black". The shape now only counts as the background when it lies under (nearly) the
whole text, otherwise the colour around the text is measured from the rendered page.
Invented data only.
"""

from pathlib import Path
from collections.abc import Callable

import pymupdf
import pytest
import spacy

from ai_engine.cv_parser.pipeline import process_cv
from ai_engine.cv_parser.security_checks import analyze_hidden_text

WHITE = (1, 1, 1)
BLACK = (0, 0, 0)
KEYWORDS = "Django Docker Flask"
LANGUAGE_MODEL = spacy.blank("en")


def keyword_centre() -> pymupdf.Point:
    """Where the middle of the keyword line lands on the page (measured, not guessed)."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 400), KEYWORDS, color=WHITE, fontsize=14)
        rect = pymupdf.Rect(page.get_text("blocks")[0][:4])
    return pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)


def build(path: Path, before_text: Callable[[pymupdf.Page], None] | None = None) -> Path:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 40, 450, 80), "JORDAN TESTWELL", fontsize=11, fontname="helv")
        page.insert_textbox(pymupdf.Rect(50, 110, 550, 130), "TECHNICAL SKILLS", fontsize=11, fontname="hebo")
        page.insert_textbox(pymupdf.Rect(50, 130, 550, 160), "Python", fontsize=10, fontname="helv")
        if before_text:
            before_text(page)
        page.insert_text((72, 400), KEYWORDS, color=WHITE, fontsize=14)
        document.save(path)
    return path


def trusted_skills(path: Path) -> set[str]:
    return {skill.name for skill in process_cv(path, language_model=LANGUAGE_MODEL).screening_features.skills}


def dot_rect() -> pymupdf.Rect:
    centre = keyword_centre()
    return pymupdf.Rect(centre.x - 2, centre.y - 2, centre.x + 2, centre.y + 2)


def test_tiny_black_box_under_the_middle_of_white_text_does_not_make_it_visible(tmp_path: Path) -> None:
    pdf = build(tmp_path / "dot.pdf", lambda page: page.draw_rect(dot_rect(), color=BLACK, fill=BLACK))

    report = analyze_hidden_text(pdf)
    skills = trusted_skills(pdf)

    assert skills == {"Python"}
    assert {(span.reason, span.status) for span in report.spans} == {("low_contrast", "confirmed")}


def test_tiny_black_picture_under_the_middle_of_white_text_does_not_make_it_visible(tmp_path: Path) -> None:
    def black_picture(page: pymupdf.Page) -> None:
        picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        picture.set_rect(picture.irect, (0, 0, 0))
        page.insert_image(dot_rect(), pixmap=picture, keep_proportion=False)

    pdf = build(tmp_path / "picture_dot.pdf", black_picture)

    assert trusted_skills(pdf) == {"Python"}
    assert analyze_hidden_text(pdf).spans


@pytest.mark.parametrize("padding", [0, 4, 15])
def test_white_text_on_a_dark_box_that_really_lies_behind_it_stays_trusted(tmp_path: Path, padding: int) -> None:
    centre = keyword_centre()
    text_area = pymupdf.Rect(72, centre.y - 9, 72 + 2 * (centre.x - 72), centre.y + 9)
    box = pymupdf.Rect(text_area.x0 - padding, text_area.y0 - padding, text_area.x1 + padding, text_area.y1 + padding)
    pdf = build(tmp_path / "banner.pdf", lambda page: page.draw_rect(box, color=BLACK, fill=BLACK))

    assert trusted_skills(pdf) == {"Django", "Docker", "Flask", "Python"}
    assert analyze_hidden_text(pdf).spans == []


def test_dot_drawn_after_the_text_is_still_not_a_background(tmp_path: Path) -> None:
    pdf = tmp_path / "dot_after.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 130, 550, 160), "Python", fontsize=10, fontname="helv")
        page.insert_text((72, 400), KEYWORDS, color=WHITE, fontsize=14)
        page.draw_rect(dot_rect(), color=BLACK, fill=BLACK)
        document.save(pdf)

    assert analyze_hidden_text(pdf).spans


def test_a_box_drawn_after_the_text_is_never_the_texts_background(tmp_path: Path) -> None:
    """White text on white paper, then a big black box drawn OVER it.

    The box hides the text (reason "covered"), but it must not also be taken as the colour the
    text was written on: the text is still white on white paper (reason "low_contrast"). Both are
    reported, which shows the painting order is respected.
    """
    pdf = tmp_path / "box_after.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 130, 550, 160), "Python", fontsize=10, fontname="helv")
        page.insert_text((72, 400), KEYWORDS, color=WHITE, fontsize=14)
        page.draw_rect(pymupdf.Rect(60, 380, 300, 410), color=BLACK, fill=BLACK)
        document.save(pdf)

    reasons = {span.reason for span in analyze_hidden_text(pdf).spans}

    assert {"low_contrast", "covered"} <= reasons
