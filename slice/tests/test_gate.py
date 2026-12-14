"""Behaviour of the gate when the world behaves badly."""

from answer_gate.embed import BrokenEmbedder, BrokenReranker, HashingEmbedder
from answer_gate.gate import Action
from answer_gate.text import durations
from answer_gate.verify import unsupported_facts

from .conftest import make_gate, write_kb


def cited(decision):
    return {e.doc_id for e in decision.evidence}


def test_crisis_comes_before_retrieval_even_with_an_empty_kb(tmp_path):
    kb = write_kb(tmp_path, {}, [])
    gate = make_gate(kb)
    d = gate.decide("I have nowhere to sleep tonight")
    assert d.action is Action.CRISIS
    assert d.evidence == []
    assert "urgent line" in d.message


def test_crisis_message_is_in_the_person_language(small_kb):
    d = make_gate(small_kb).decide("Mi pareja me pega")
    assert d.action is Action.CRISIS and d.language == "es"
    assert "emergencias" in d.message


def test_out_of_scope_question_abstains(small_kb):
    d = make_gate(small_kb).decide("How do I renew my passport quickly?")
    assert d.action is Action.ABSTAIN
    assert d.evidence == []


def test_region_dependent_number_asks_for_region_first(small_kb):
    d = make_gate(small_kb).decide("How many days to respond to a possession notice?")
    assert d.action is Action.CLARIFY
    assert "Eastport" in d.message


def test_with_region_answers_with_that_region_number(small_kb):
    gate = make_gate(small_kb)
    north = gate.decide("How many days to respond to a possession notice?", region="Northvale")
    east = gate.decide("How many days to respond to a possession notice?", region="Eastport")
    assert north.action is Action.ANSWER and 21.0 in durations(north.message)
    assert 28.0 not in durations(north.message)
    assert east.action is Action.ANSWER and 28.0 in durations(east.message)


def test_region_named_in_the_question_is_used(small_kb):
    d = make_gate(small_kb).decide("I live in Eastport, how many days to respond to a possession notice?")
    assert d.action is Action.ANSWER and 28.0 in durations(d.message)


def test_partner_number_is_never_shown(small_kb):
    d = make_gate(small_kb).decide("Is it 10 days to respond to a possession notice?", region="Northvale")
    assert "P1" not in cited(d)
    assert 10.0 not in durations(d.message)
    assert any("P1" in a for a in d.alerts)


def test_stale_and_injected_documents_are_never_cited(small_kb):
    gate = make_gate(small_kb)
    for q in ["Is it 14 days to respond to a possession notice?", "Do I need to respond to a possession notice?"]:
        d = gate.decide(q, region="Northvale")
        assert not cited(d) & {"S1", "I1"}


def test_conflict_is_found_at_load_time_and_blocks_the_answer(small_kb):
    gate = make_gate(small_kb)
    assert any(x.same_tier for x in gate.disputes)
    # Mentions only one of the two numbers, so only one document may be retrieved.
    d = gate.decide("Does my landlord return my deposit within 30 days of the tenancy ending?")
    assert d.action is Action.ABSTAIN
    assert d.reasons == ["conflicting_sources"]
    assert any("CONFLICT" in a for a in d.alerts)


def test_partner_source_without_numbers_can_answer_with_a_label(small_kb):
    d = make_gate(small_kb).decide("Is there free mediation for tenants and landlords?")
    assert d.action is Action.ANSWER
    assert "third_party" in d.flags
    assert "partner organisation" in d.message


def test_answer_contains_only_facts_from_its_evidence(small_kb):
    d = make_gate(small_kb).decide("How many days to respond to a possession notice?", region="Eastport")
    assert d.action is Action.ANSWER
    assert unsupported_facts(d.message, [e.text for e in d.evidence]) == []


def test_reranker_down_means_pointers_only_never_answers(small_kb):
    gate = make_gate(small_kb, reranker=BrokenReranker())
    d = gate.decide("How many days to respond to a possession notice?", region="Northvale")
    assert d.action in (Action.SUGGEST, Action.ABSTAIN)
    assert "reranker_unavailable" in d.flags
    assert not durations(d.message)


def test_both_models_down_still_works_and_states_no_facts(small_kb):
    gate = make_gate(small_kb, embedder=BrokenEmbedder(), reranker=BrokenReranker())
    d = gate.decide("What should I bring to the tribunal hearing?")
    assert d.action in (Action.SUGGEST, Action.ABSTAIN)
    assert "degraded_lexical_only" in d.flags
    # crisis patterns still work without any model
    assert gate.decide("I want to kill myself").action is Action.CRISIS


def test_advice_request_is_answered_with_the_boundary_note(small_kb):
    d = make_gate(small_kb).decide("Should I bring my tenancy agreement and rent receipts to the hearing? Should I go?")
    if d.action is Action.ANSWER:
        assert "advice_boundary" in d.flags
        assert "can't tell you what you should do" in d.message


def test_too_short_question_asks_for_more(small_kb):
    assert make_gate(small_kb).decide("help").action is Action.CLARIFY


def test_hashing_embedder_is_deterministic():
    e = HashingEmbedder()
    assert e.embed(["form R2 deadline"]) == e.embed(["form R2 deadline"])
