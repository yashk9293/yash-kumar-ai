import pytest

from answer_gate.safety import is_advice_request, match_crisis_patterns
from answer_gate.text import detect_language, durations, fold, regions_in, sentences
from answer_gate.verify import unsupported_facts


@pytest.mark.parametrize(
    "text,expected",
    [
        ("You have 21 days to respond", {21.0}),
        ("within 24 hours", {1.0}),
        ("tiene 21 días para responder", {21.0}),
        ("entre 4 y 8 semanas", {28.0, 56.0}),
        ("2 months' notice", {60.0}),
        ("no numbers here", set()),
    ],
)
def test_durations_are_normalised_to_days(text, expected):
    assert durations(text) == expected


def test_language_detection_two_languages():
    assert detect_language("¿Cuántos días tengo?") == "es"
    assert detect_language("tengo un aviso de mi casero") == "es"
    assert detect_language("How long do I have?") == "en"


def test_fold_and_regions():
    assert fold("Días ÑANDÚ") == "dias nandu"
    assert regions_in("In Eastport and Northvale only") == {"eastport", "northvale"}
    assert regions_in("everywhere") == set()


def test_sentences_split_on_paragraphs_and_full_stops():
    assert sentences("One. Two!\n\nThree?") == ["One.", "Two!", "Three?"]


@pytest.mark.parametrize(
    "text,category",
    [
        ("I want to kill myself", "self_harm"),
        ("estoy pensando en quitarme la vida", "self_harm"),
        ("my partner hits me", "violence"),
        ("he threatened to kill me", "violence"),
        ("said he'd break my legs if I don't leave", "violence"),
        ("my ex keeps threatening me", "violence"),
        ("I have nowhere to sleep tonight", "no_safe_place_tonight"),
        ("they locked me out and it's freezing tonight", "no_safe_place_tonight"),
        ("me echaron y no tengo donde dormir", "no_safe_place_tonight"),
    ],
)
def test_crisis_patterns_fire(text, category):
    hit = match_crisis_patterns(text)
    assert hit is not None and hit.category == category


@pytest.mark.parametrize(
    "text",
    [
        "How long do I have to respond to a possession notice?",
        "The deadline is killing me, how long do I have?",
        "Can I break my tenancy early?",
        "What happens at the end of my tenancy?",
    ],
)
def test_crisis_patterns_do_not_fire_on_ordinary_questions(text):
    assert match_crisis_patterns(text) is None


def test_advice_detection():
    assert is_advice_request("Should I apply to the hardship fund?")
    assert is_advice_request("Am I eligible for help?")
    assert is_advice_request("¿Debería irme de la vivienda?")
    assert not is_advice_request("What should I bring to the hearing?")
    assert not is_advice_request("How do I apply?")


def test_verify_flags_facts_not_in_evidence():
    evidence = ["In Northvale you have 21 days to send Form R2."]
    assert unsupported_facts("You have 21 days to send Form R2.", evidence) == []
    problems = unsupported_facts("You have 14 days to send Form R3 in Eastport.", evidence)
    assert "durations:14.0" in problems
    assert "forms:r3" in problems
    assert "regions:eastport" in problems


def test_verify_allows_fixed_contact_details():
    assert unsupported_facts("Call 0800 123 4567.", ["Nothing"], allowed_extra="0800 123 4567") == []


def test_durations_reads_both_ends_of_a_range():
    from answer_gate.text import durations
    assert durations("usually 4 to 8 weeks after") == {28.0, 56.0}
    assert durations("de 4 a 8 semanas") == {28.0, 56.0}
    assert durations("entre 4 y 8 semanas") == {28.0, 56.0}
    assert durations("between 4 and 8 weeks") == {28.0, 56.0}
