"""TF-IDF baseline and the rule-based qualification checks."""

import json
import re

import pandas as pd
import pytest

from ai_engine.matching.deterministic import (
    check_degree, check_keywords, check_language, check_years, date_ranges, merged_months,
)
from ai_engine.matching.lexical import TOKEN_PATTERN, TfidfModel, TfidfScorer, fit_from_training_split, fit_tfidf
from ai_engine.matching.schemas import BlockRef, DeterministicCheck, EvidenceUnit, TrustedCandidate

from conftest import AS_OF, TRAINING_CORPUS


def units(*items):
    """Each item is a text, or (section, text)."""
    result = []
    for number, item in enumerate(items):
        section, text = item if isinstance(item, tuple) else (None, item)
        ref = BlockRef(page_number=1, block_id=f"p1-b{number}", source="digital")
        result.append(EvidenceUnit(unit_id=f"u{number}", text=text, section=section, source_blocks=(ref,)))
    return tuple(result)


# ---- TF-IDF ---------------------------------------------------------------------------
def test_technical_terms_stay_whole() -> None:
    text = "c++, c#, f#, .net, asp.net, node.js, scikit-learn and java."

    assert re.findall(TOKEN_PATTERN, text) == ["c++", "c#", "f#", ".net", "asp.net", "node.js", "scikit-learn", "and", "java"]


def test_c_plus_plus_c_sharp_and_c_are_different_terms() -> None:
    model = fit_tfidf(["c++ developer", "c# developer", "c developer"], min_df=1)
    scores = TfidfScorer(model).similarity(["c++"], ["c++ developer", "c# developer", "c developer"])[0]

    assert scores[0] > 0 and scores[1] == 0 and scores[2] == 0


def test_idf_is_learned_from_the_training_texts_only(scorer) -> None:
    model = fit_tfidf(["python sql", "python excel"], min_df=1)

    assert "kubernetes" not in model.vocabulary and model.training_documents == 2
    # A word seen only at scoring time adds nothing and is never learned.
    assert TfidfScorer(model).similarity(["kubernetes"], ["kubernetes"])[0][0] == 0
    assert "kubernetes" not in model.vocabulary


def test_common_words_weigh_less_than_rare_words() -> None:
    model = fit_tfidf(["team python", "team excel", "team nursing"], min_df=1)

    assert model.idf[model.vocabulary["team"]] < model.idf[model.vocabulary["python"]]


def test_repeating_a_word_barely_raises_the_score(scorer) -> None:
    once, many = scorer.similarity(["python django"], ["python accountant ledger", "python " * 50 + "accountant ledger"])[0]

    assert many < once * 1.8


def test_similarity_range_and_explanation(scorer) -> None:
    same, unrelated = scorer.similarity(["accounts payable reconciliations"], ["accounts payable reconciliations", "chef kitchen menu"])[0]

    assert same == pytest.approx(1.0) and unrelated == 0
    assert "accounts payable" in scorer.shared_terms("accounts payable", "handled accounts payable")


def test_model_file_is_plain_json_and_round_trips(tmp_path, scorer) -> None:
    path = tmp_path / "idf.json"
    scorer.model.save(path)

    reloaded = TfidfScorer(TfidfModel.load(path))

    assert json.loads(path.read_text(encoding="utf-8"))["training_documents"] == len(TRAINING_CORPUS)
    assert reloaded.similarity(["python sql"], ["sql python developer"])[0][0] == pytest.approx(
        scorer.similarity(["python sql"], ["sql python developer"])[0][0], abs=1e-5
    )


def write_split(folder, name, texts, groups):
    pd.DataFrame({"text": texts, "group_id": groups, "label": "X", "source_id": groups}).to_csv(folder / name, index=False)


def test_fit_refuses_anything_but_the_training_split(tmp_path) -> None:
    write_split(tmp_path, "everything.csv", ["python sql", "python sql"], ["g1", "g2"])

    with pytest.raises(ValueError, match="only be fitted on the training split"):
        fit_from_training_split(tmp_path / "everything.csv")


def test_fit_stops_if_a_resume_group_leaks_into_validation_or_test(tmp_path) -> None:
    write_split(tmp_path, "train.csv", ["python sql", "python sql"], ["g1", "g2"])
    write_split(tmp_path, "test.csv", ["python"], ["g2"])

    with pytest.raises(ValueError, match="leakage"):
        fit_from_training_split(tmp_path / "train.csv")


def test_fit_ignores_validation_and_test_vocabulary(tmp_path) -> None:
    write_split(tmp_path, "train.csv", ["python sql", "python sql"], ["g1", "g2"])
    write_split(tmp_path, "validation.csv", ["zookeeping zookeeping"], ["g3"])
    write_split(tmp_path, "test.csv", ["beekeeping"], ["g4"])

    model = fit_from_training_split(tmp_path / "train.csv")

    assert "zookeeping" not in model.vocabulary and "beekeeping" not in model.vocabulary


# ---- keywords -------------------------------------------------------------------------
def test_mentioned_term_is_met_and_missing_term_is_unknown() -> None:
    assert check_keywords(("Python",), units("Wrote Python tools.")).outcome == "met"
    assert check_keywords(("Django",), units("Wrote Python tools.")).outcome == "unknown"


@pytest.mark.parametrize("text", ["No experience with Python.", "Without any Python knowledge", "I have not used Python"])
def test_negated_mention_does_not_confirm(text) -> None:
    assert check_keywords(("Python",), units(text)).outcome == "unknown"


def test_term_matching_is_whole_word_and_symbol_aware() -> None:
    assert check_keywords(("Java",), units("JavaScript developer")).outcome == "unknown"
    assert check_keywords(("C",), units("C++ and C# developer")).outcome == "unknown"
    assert check_keywords(("C++", "C#"), units("C++ and C# developer")).outcome == "met"


# ---- education ------------------------------------------------------------------------
def test_degree_met_contradicted_and_unknown() -> None:
    assert check_degree("bachelor", units(("education", "BS Computer Science, 2020"))).outcome == "met"
    assert check_degree("bachelor", units(("education", "Diploma in IT, Example Polytechnic"))).outcome == "contradicted"
    assert check_degree("bachelor", units("Wrote Python tools.")).outcome == "unknown"
    # A university is mentioned in a form the rules do not know: do not claim it is missing.
    assert check_degree("bachelor", units(("education", "Diploma. Studied at Example University"))).outcome == "unknown"


@pytest.mark.parametrize("text", ["Scrum Master for two teams", "Expert in MS Office", "Taught at a high school", "Mastered baking"])
def test_ordinary_words_are_not_read_as_qualifications(text) -> None:
    assert check_degree("high_school" if "school" in text else "master", units(text)).outcome == "unknown"


# ---- years of experience ---------------------------------------------------------------
def years(minimum, *terms):
    return DeterministicCheck(type="min_years", min_years=minimum, terms=terms)


def test_overlapping_jobs_are_counted_once() -> None:
    assert merged_months([(0, 24), (12, 36)]) == 36
    result = check_years(years(4), units(("experience", "Clerk 2018 - 2020"), ("experience", "Cashier 2019 - 2021")), AS_OF)

    assert result.outcome == "partial" and "3.0" in result.detail  # 2018-2021, not 4 years


@pytest.mark.parametrize("text, months", [
    ("Jan 2020 - Jan 2022", 24), ("03/2019 to 09/2019", 6), ("2018 – 2020", 24), ("July 2025 - Present", 12), ("2030 - 2031", None),
    ("2022 - 2019", None),
])
def test_date_formats(text, months) -> None:
    found = date_ranges(text, AS_OF)

    assert (found[0][1] - found[0][0] if found else None) == months


def test_education_dates_are_not_counted_as_work() -> None:
    result = check_years(years(2), units(("education", "Bachelor 2014 - 2018")), AS_OF)

    assert result.outcome == "unknown"


def test_only_relevant_entries_count_when_topics_are_given() -> None:
    entries = units(("experience", "Waiter, Cafe 2015 - 2020"), ("experience", "Accountant, Firm 2020 - 2021"))

    assert check_years(years(3, "accountant", "accounting"), entries, AS_OF).outcome == "partial"
    assert check_years(years(3), entries, AS_OF).outcome == "met"


def test_stated_total_below_the_requirement_is_an_explicit_contradiction() -> None:
    result = check_years(years(3), units("Developer with 1 year of experience."), AS_OF)

    assert result.outcome == "contradicted"


@pytest.mark.parametrize("text", [
    "1 year of experience in retail.",  # one topic, not the total
    "Developer who enjoys experience design.",
    "Worked as a clerk.",
])
def test_unclear_statements_never_contradict(text) -> None:
    assert check_years(years(3), units(text), AS_OF).outcome == "unknown"


def test_stated_years_can_meet_the_requirement() -> None:
    assert check_years(years(3), units("5+ years of professional experience."), AS_OF).outcome == "met"


# ---- languages ------------------------------------------------------------------------
def speaker(listed=(), *texts):
    return TrustedCandidate(candidate_ref="c", units=units(*texts) if texts else (), listed_languages=tuple(listed))


def language(level=None):
    return DeterministicCheck(type="language", language="English", min_level=level)


@pytest.mark.parametrize("candidate, level, outcome", [
    (speaker(["English"], "English"), None, "met"),
    (speaker(["English (fluent)"], "English (fluent)"), "fluent", "met"),
    (speaker(["English (basic)"], "English (basic)"), "fluent", "contradicted"),
    (speaker(["English"], "English"), "fluent", "partial"),
    (speaker(["Urdu"], "Urdu"), "fluent", "unknown"),
    (speaker((), "Wrote English documentation."), None, "unknown"),
])
def test_language_rule(candidate, level, outcome) -> None:
    assert check_language(language(level), candidate).outcome == outcome


def test_a_title_line_above_the_dates_belongs_to_that_job_not_the_previous_one() -> None:
    history = units(("experience", "Waiter\nCorner Cafe 2015 - 2020\nServed customers.\nAccountant\nExample Firm 2020 - 2021\nKept the books."))

    assert check_years(years(3, "accountant"), history, AS_OF).detail.count("1.0") == 1
    assert check_years(years(3, "waiter"), history, AS_OF).outcome == "met"


def test_a_degree_in_the_wrong_subject_is_only_partial() -> None:
    commerce = units(("education", "Bachelor of Commerce, Example University"))

    assert check_degree("bachelor", commerce, ("nursing",)).outcome == "partial"
    assert check_degree("bachelor", commerce, ("accounting", "commerce")).outcome == "met"
    assert "subject" in check_degree("bachelor", commerce, ("nursing",)).detail


def test_a_university_mentioned_anywhere_forbids_claiming_a_degree_is_missing() -> None:
    """Found on real resumes: the education section showed only high school, other text a college."""
    history = units(("education", "High School, 2005"), "Studied business at a community college.")

    assert check_degree("bachelor", history).outcome == "unknown"
    assert check_degree("bachelor", units(("education", "High School, 2005"), "Sales Associate")).outcome == "contradicted"
    assert check_degree("diploma", units(("education", "Associate's in Business"))).outcome == "met"
