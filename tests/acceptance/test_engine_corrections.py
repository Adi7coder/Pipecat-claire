"""Spec: how the engine clarifies, corrects and updates a customer's details.

Names are exact under the strict policy; one wrong part is clarified on its own; a complete name
is always heard, also while Claire asks for letters. Address updates change only the parts the
caller gave, only for the address the question is about, and only after their permission.
Synthetic script: Tony Stark, 12 Crownsville Road, Annapolis, MD 21401.
"""

import copy

import pytest

from claire.domain.models import EditTagRequest, Expect, IdentityKind, Intent, Outcome, Turn
from claire.matching.spoken_address import hear_address
from claire.script import phrases as P
from claire.script.engine import CustomerEngine, EngineSettings
from claire.script.loader import ScriptPreflightError, load_lead
from claire.speech import spell_out

YES = Turn(intent=Intent.YES, quote="yes")
NO = Turn(intent=Intent.NO, quote="no")
NEXT = "501:9"

SERVICE = {
    "service_address_1": "12 Crownsville Road",
    "service_city": "Annapolis",
    "service_county": "Anne Arundel County",
    "service_state": "MD",
    "service_zipcode": "21401",
}
BILLING = {
    "billing_address_1": "90 Harbor Street",
    "billing_city": "Baltimore",
    "billing_state": "MD",
    "billing_zipcode": "21230",
}


def lead(
    question: str,
    tag: str,
    *,
    editable: int = 0,
    proceed: int = 0,
    metas: dict | None = None,
    qtype: str = "open_ended",
    parts: dict | None = None,
) -> dict:
    """One question about `tag`, then one plain consent."""
    address = {**SERVICE, **BILLING} if parts is None else parts
    tags = {
        "[NAME]": {
            "field_id": 70,
            "label": "Customer Name",
            "value": "Tony Stark",
            "field_details": [
                {"meta_key": "first_name", "meta_value": "Tony"},
                {"meta_key": "last_name", "meta_value": "Stark"},
            ],
        },
        "[ADDRESS]": {
            "field_id": 73,
            "label": "Service and Billing address",
            "value": "12 Crownsville Road, Annapolis, MD 21401",
            "field_details": [{"meta_key": k, "meta_value": v} for k, v in address.items()],
        },
        "[EMAIL]": {
            "field_id": 71,
            "label": "Email",
            "meta_key": "value",
            "value": "tony_stark@example.com",
        },
        "[PHONE]": {
            "field_id": 72,
            "label": "Phone Number",
            "meta_key": "value",
            "value": "1-217-555-0123",
        },
    }
    fields = []
    if metas is not None:
        fields = [
            {
                "field_id": tags[tag]["field_id"],
                "field_label": tags[tag]["label"],
                "field_meta_details": [{"meta_key": k, "meta_value": v} for k, v in metas.items()],
            }
        ]
    base = {"leadId": 501, "positive_ans": "Yes", "negative_ans": "No"}
    return {
        "status": "success",
        "isValid": True,
        "parentLeadId": 900,
        "questions": [
            {
                **base,
                "questionId": 1,
                "question": question,
                "question_type": qtype,
                "is_editable": editable,
                "continue_on_negative_answer": proceed,
                "editable_field_details": fields,
            },
            {
                **base,
                "questionId": 9,
                "question": "Do you agree to the terms?",
                "question_type": "yes_no",
                "is_editable": 0,
                "continue_on_negative_answer": 0,
            },
        ],
        "tags": {"501": {"enrollment_tags": copy.deepcopy(tags)}},
        "dispositions": {},
        "closingScripts": {"verificationMessage": "", "declineMessage": ""},
    }


def start(raw: dict, **settings) -> CustomerEngine:
    options = {"vary_acknowledgements": False, "name_policy": "strict", **settings}
    engine = CustomerEngine(load_lead(raw), EngineSettings(**options))
    engine.start()
    return engine


def name_engine(**options) -> CustomerEngine:
    return start(lead("Please state your full name. ([NAME])", "[NAME]", **options))


def name(text: str) -> Turn:
    return Turn(intent=Intent.VALUE, fields={"name": text}, quote=text)


def spelled(text: str) -> Turn:
    return Turn(intent=Intent.VALUE, fields={"spelled": text}, quote=text)


def address(text: str, intent: Intent = Intent.VALUE) -> Turn:
    """An answer as the runtime builds it: parts read from the caller's own words."""
    heard = hear_address(text)
    fields = dict(heard.parts)
    if heard.house_number:
        fields["house_number"] = heard.house_number
    return Turn(intent=intent, fields=fields, quote=text)


def address_engine(editable=1, proceed=1, metas=SERVICE, question=None, **settings):
    question = question or "Please state the address for your electricity service. ([ADDRESS])"
    raw = lead(question, "[ADDRESS]", editable=editable, proceed=proceed, metas=metas)
    return start(raw, **settings)


def saved(engine) -> list[tuple[int, str]]:
    return [(a.question_id, a.answer) for a in engine.staged]


def sent(step) -> dict[str, str]:
    return {e.meta_key: e.value for e in step.edits}


def changes(*parts: tuple[str, str]) -> str:
    return P.list_words([P.ADDRESS_PART.format(part=p, value=v) for p, v in parts])


# ------------------------------------------------------------------ names (scenarios A to F)


def test_a_correct_spoken_name_needs_no_spelling():
    engine = name_engine()
    assert engine.handle(name("Tony Stark")).question_key == NEXT
    assert saved(engine) == [(1, "Yes")]


@pytest.mark.parametrize(
    "said",
    ["Sorry, I meant Tony Stark.", "Tony Stark", "Actually, it's Tony Stark", "T O N Y S T A R K"],
)
def test_a_complete_name_is_heard_while_claire_asks_for_letters(said):
    engine = name_engine()
    step = engine.handle(name("Bruce Wayne"))
    assert step.say == P.ASK_SPELL.format(part="full name") and step.expect == Expect.SPELLING
    assert engine.handle(spelled(said)).question_key == NEXT


def test_a_correction_in_one_breath_is_not_joined_to_the_wrong_name():
    engine = name_engine()
    assert engine.handle(name("Bruce Wayne, sorry, I meant Tony Stark")).question_key == NEXT


@pytest.mark.parametrize("answer", ["S T A R K", "Stark", "it's Stark", "Tony Stark"])
def test_only_the_wrong_surname_is_clarified(answer):
    engine = name_engine()
    step = engine.handle(name("Tony Stork"))
    assert step.say == P.ASK_SPELL.format(part="last name")
    assert engine.handle(spelled(answer)).question_key == NEXT


def test_only_the_wrong_first_name_is_clarified():
    engine = name_engine()
    assert engine.handle(name("Tory Stark")).say == P.ASK_SPELL.format(part="first name")
    assert engine.handle(spelled("Tony")).question_key == NEXT


def test_a_full_name_question_narrows_once_one_part_is_right():
    engine = name_engine()
    engine.handle(name("Bruce Wayne"))
    step = engine.handle(spelled("T O N Y S T O R K"))
    assert step.say == P.ASK_SPELL.format(part="last name")
    assert engine.handle(spelled("S T A R K")).question_key == NEXT


@pytest.mark.parametrize(
    "said", ["Tony Stork", "Toni Stark", "Bruce Wayne", "I'm not Tony Stark", "Tony"]
)
def test_a_name_that_is_not_the_record_is_never_accepted(said):
    engine = name_engine()
    engine.handle(name(said))
    assert engine.staged == [] and not engine.finished


def test_wrong_names_end_after_three_tries_whatever_the_wording():
    engine = name_engine()
    engine.handle(name("Bruce Wayne"))
    engine.handle(spelled("Bruce Wayne"))
    step = engine.handle(spelled("Sorry, I meant Peter Parker"))
    assert step.done and step.outcome == Outcome.DECLINED and saved(engine) == [(1, "No")]


def test_the_records_name_is_never_said_to_a_caller_who_got_it_wrong():
    engine = name_engine()
    for turn in (name("Tony Stork"), spelled("S T O R K")):
        assert "Stark" not in engine.handle(turn).say


# ------------------------------------------------------------------ phone and email


def phone_engine(**options):
    return start(lead("Please state your phone number. ([PHONE])", "[PHONE]", **options))


def phone(text: str) -> Turn:
    from claire.matching.identity import phone_digits

    return Turn(intent=Intent.VALUE, fields={"phone": phone_digits(text)}, quote=text)


@pytest.mark.parametrize("second", ["the last four are 0123", "not 0124, 0123", "217 555 0123"])
def test_one_wrong_group_of_a_phone_number_is_corrected(second):
    engine = phone_engine()
    engine.handle(phone("217 555 0124"))
    assert engine.handle(phone(second)).question_key == NEXT


def test_a_phone_number_given_in_two_answers_is_one_number():
    engine = phone_engine()
    engine.handle(phone("217 555"))
    assert engine.handle(phone("0123")).question_key == NEXT


def test_a_different_phone_number_is_never_accepted():
    engine = phone_engine()
    for said in ("217 555 0999", "the last four are 0998"):
        assert not engine.handle(phone(said)).done
    step = engine.handle(phone("217 555 0999"))
    assert step.done and step.outcome == Outcome.DECLINED


def email_engine(editable=1, proceed=0, **settings):
    raw = lead(
        "Please state your email. ([EMAIL])",
        "[EMAIL]",
        editable=editable,
        proceed=proceed,
        metas={"value": "tony_stark@example.com"},
    )
    return start(raw, **settings)


def email(text: str) -> Turn:
    return Turn(intent=Intent.VALUE, fields={"email": text}, quote=text)


def test_a_misheard_email_is_verified_by_fixing_one_character():
    engine = email_engine()
    step = engine.handle(email("tomy underscore stark at example dot com"))
    assert step.say == P.ASK_SPELL.format(part="email address")
    assert engine.handle(spelled("the third letter is n")).question_key == NEXT


def test_a_natural_email_is_heard_in_the_spelling_step():
    engine = email_engine()
    engine.handle(email("bruce at wayne dot com"))
    step = engine.handle(spelled("sorry, it's tony underscore stark at example dot com"))
    assert step.question_key == NEXT


def test_words_that_are_not_an_email_are_never_offered_as_a_new_one():
    engine = email_engine()
    engine.handle(email("bruce at wayne dot com"))
    step = engine.handle(spelled("um I am not sure what it is"))
    assert step.say == P.ASK_SPELL_AGAIN.format(part="email address")


def test_one_character_of_a_new_email_is_fixed_during_the_read_back():
    engine = email_engine()
    engine.handle(email("bob at new dot com"))
    step = engine.handle(spelled("b o b at n e w dot com"))
    assert step.say == P.READBACK.format(value=spell_out("bob@new.com"))
    step = engine.handle(Turn(intent=Intent.NO, quote="no, the first letter should be r"))
    assert step.say == P.READBACK.format(value=spell_out("rob@new.com"))
    engine.handle(YES)
    step = engine.handle(YES)
    assert sent(step) == {"email": "rob@new.com"}


def test_mentioning_another_email_changes_nothing_without_permission():
    engine = email_engine(proceed=1)
    engine.handle(email("bob at new dot com"))
    engine.handle(spelled("bob at new dot com"))
    engine.handle(YES)
    step = engine.handle(NO)
    assert step.question_key == NEXT and not step.edits and saved(engine) == [(1, "No")]


def test_a_models_yes_is_not_permission():
    """The model says yes; the caller's words do not."""
    engine = email_engine()
    engine.handle(email("bob at new dot com"))
    engine.handle(spelled("bob at new dot com"))
    engine.handle(YES)
    assert engine.awaiting_permission
    for words in ("what's the weather like", "hmm"):
        step = engine.handle(Turn(intent=Intent.YES, quote=words))
        assert not step.edits and engine.awaiting_permission
    assert engine.handle(Turn(intent=Intent.YES, quote="sure, go ahead")).edits


# ------------------------------------------------------------------ verifying an address


def test_parts_over_three_answers_with_a_wrong_zip_ask_only_for_the_zip():
    engine = address_engine(editable=0, proceed=0, metas=None)
    assert "street address and ZIP code" in engine.handle(address("Maryland.")).say
    step = engine.handle(address("12 Crownsville Road."))
    assert step.say == P.ADDRESS_ASK_MISSING.format(parts="ZIP code")
    step = engine.handle(address("21402."))
    assert step.say == P.ADDRESS_REPEAT.format(parts="ZIP code")
    assert engine.asking_part == "zip"
    assert engine.handle(address("Sorry, I meant 21401.")).question_key == NEXT


def test_a_record_without_a_state_or_zip_is_checked_on_county_and_city():
    parts = {**SERVICE, "service_state": "", "service_zipcode": "", "billing_zipcode": "21230"}
    raw = lead("Please state your service address. ([ADDRESS])", "[ADDRESS]", parts=parts)
    engine = start(raw)
    step = engine.handle(address("12 Crownsville Road"))
    assert step.say == P.ADDRESS_ASK_MISSING.format(parts="city and county")
    said = Turn(intent=Intent.VALUE, fields={"city": "Annapolis", "county": "Anne Arundel"})
    assert engine.handle(said).question_key == NEXT


def test_a_record_that_cannot_be_checked_fails_the_preflight():
    parts = {"service_address_1": "", "service_state": "MD", "service_zipcode": "21401"}
    raw = lead("Please state your service address. ([ADDRESS])", "[ADDRESS]", parts=parts)
    with pytest.raises(ScriptPreflightError):
        load_lead(raw)


# ------------------------------------------------------------------ the four rules


def wrong_three_times(engine):
    for _ in range(2):
        assert not engine.handle(address("45 Oak Avenue, Maryland 21401")).done
    return engine.handle(address("45 Oak Avenue, Maryland 21401"))


def test_rule_1_not_editable_and_continue():
    engine = address_engine(editable=0, proceed=1, metas=None)
    step = wrong_three_times(engine)
    assert step.question_key == NEXT and not step.edits and saved(engine) == [(1, "No")]


@pytest.mark.parametrize("proceed", [1, 0])
def test_rules_2_and_3_editable_offer_the_change_and_yes_updates(proceed):
    engine = address_engine(1, proceed)
    step = wrong_three_times(engine)
    street = changes(("street address", "45 Oak Avenue"))
    assert step.say == P.ADDRESS_READBACK.format(changes=street)
    step = engine.handle(YES)
    assert step.say == P.ADDRESS_PERMISSION.format(label="address", changes=street)
    step = engine.handle(YES)
    assert sent(step) == {"service_address_1": "45 Oak Avenue"}
    step = engine.on_edit_result(True)
    assert step.say.startswith(P.UPDATED) and saved(engine) == [(1, "Yes")]


def test_rule_2_refused_continues_and_rule_3_refused_declines():
    for proceed in (1, 0):
        engine = address_engine(1, proceed)
        wrong_three_times(engine)
        engine.handle(YES)
        step = engine.handle(NO)
        assert not step.edits and saved(engine) == [(1, "No")]
        assert step.done is (proceed == 0)
        if not proceed:
            assert step.outcome == Outcome.DECLINED


def test_rule_4_not_editable_and_stop_declines():
    engine = address_engine(editable=0, proceed=0, metas=None)
    step = wrong_three_times(engine)
    assert step.done and step.outcome == Outcome.DECLINED and saved(engine) == [(1, "No")]


@pytest.mark.parametrize("proceed", [1, 0])
def test_the_policy_outranks_an_editable_script(proceed):
    engine = address_engine(1, proceed, editable_kinds=frozenset({IdentityKind.EMAIL}))
    step = wrong_three_times(engine)
    assert not step.edits and step.done is (proceed == 0) and saved(engine) == [(1, "No")]


# ------------------------------------------------------------------ asking for an update


@pytest.mark.parametrize(
    "said,parts,edits",
    [
        (
            "The ZIP is 21402, the street is Elm Road, and the state is Virginia.",
            (("street address", "Elm Road"), ("state", "Virginia"), ("ZIP code", "2 1 4 0 2")),
            {"service_address_1": "Elm Road", "service_state": "VA", "service_zipcode": "21402"},
        ),
        (
            "Virginia, Elm Road, 21402.",
            (("street address", "Elm Road"), ("state", "Virginia"), ("ZIP code", "2 1 4 0 2")),
            {"service_address_1": "Elm Road", "service_state": "VA", "service_zipcode": "21402"},
        ),
        ("The house number should be 14.", (("street address", "14 Crownsville Road"),),
         {"service_address_1": "14 Crownsville Road"}),
        ("The city is Crofton.", (("city", "Crofton"),), {"service_city": "Crofton"}),
        ("The county is Calvert.", (("county", "Calvert County"),),
         {"service_county": "Calvert County"}),
        ("It's 12 Crownsville Road, 21402.", (("ZIP code", "2 1 4 0 2"),),
         {"service_zipcode": "21402"}),
    ],
)  # fmt: skip
def test_only_the_parts_that_change_are_read_back_and_sent(said, parts, edits):
    engine = address_engine()
    step = engine.handle(Turn(intent=Intent.UNCLEAR, quote="I want to update my address"))
    assert step.say == P.ADDRESS_CAPTURE and step.expect == Expect.VALUE
    step = engine.handle(address(said))
    assert step.say == P.ADDRESS_READBACK.format(changes=changes(*parts))
    engine.handle(YES)
    assert sent(engine.handle(YES)) == edits


def test_everything_correct_except_the_zip():
    engine = address_engine()
    engine.handle(Turn(intent=Intent.UNCLEAR, quote="I want to update my address"))
    step = engine.handle(address("Everything is correct except my ZIP."))
    assert step.say == P.ASK_CORRECT.format(label="ZIP code") and engine.asking_part == "zip"
    step = engine.handle(address("21402"))
    assert step.say == P.ADDRESS_READBACK.format(changes=changes(("ZIP code", "2 1 4 0 2")))


def test_moved_with_the_whole_new_address_in_one_sentence():
    engine = address_engine()
    step = engine.handle(address("I've moved to 789 Pine Road, Baltimore, Maryland 21201."))
    assert step.say == P.ADDRESS_READBACK.format(
        changes=changes(
            ("street address", "789 Pine Road"), ("city", "Baltimore"), ("ZIP code", "2 1 2 0 1")
        )
    )


def test_moved_here_with_the_address_on_record_is_a_normal_verification():
    engine = address_engine()
    step = engine.handle(address("I moved here last year, it's 12 Crownsville Road, MD 21401"))
    assert step.question_key == NEXT and saved(engine) == [(1, "Yes")]


def test_parts_added_and_corrected_during_the_read_back():
    engine = address_engine()
    engine.handle(address("I moved to 456 Oak Avenue"))
    step = engine.handle(address("And the ZIP is 21403.", Intent.UNCLEAR))
    assert "456 Oak Avenue" in step.say and "2 1 4 0 3" in step.say
    step = engine.handle(address("No, it's 465 Oak Avenue.", Intent.NO))
    assert "465 Oak Avenue" in step.say and "456" not in step.say and "2 1 4 0 3" in step.say
    engine.handle(YES)
    edits = sent(engine.handle(YES))
    assert edits == {"service_address_1": "465 Oak Avenue", "service_zipcode": "21403"}


def test_a_change_after_permission_was_asked_needs_a_new_permission():
    engine = address_engine()
    engine.handle(address("I moved to 456 Oak Avenue"))
    engine.handle(YES)
    step = engine.handle(address("Yes, but it's 465 Oak Avenue.", Intent.YES))
    assert not step.edits and "465 Oak Avenue" in step.say
    assert step.say.startswith("Just to confirm")


def test_a_value_that_is_already_on_record_is_not_an_update():
    engine = address_engine()
    engine.handle(Turn(intent=Intent.UNCLEAR, quote="I want to update my address"))
    step = engine.handle(address("The ZIP is 21401."))
    assert step.say.startswith(P.ADDRESS_SAME) and not step.edits


def test_an_update_that_is_not_allowed_is_refused_and_the_question_stays():
    engine = address_engine(editable=0, proceed=0, metas=None)
    step = engine.handle(Turn(intent=Intent.UNCLEAR, quote="I moved, please update my address"))
    assert step.say.startswith(P.UPDATE_UNAVAILABLE) and step.question_key == "501:1"
    assert engine.handle(address("12 Crownsville Road, Maryland 21401")).question_key == NEXT


def test_moved_is_not_a_yes_to_the_address_on_file():
    question = "Is your service address [ADDRESS]?"
    raw = lead(question, "[ADDRESS]", editable=0, proceed=0, qtype="yes_no")
    engine = start(raw)
    step = engine.handle(Turn(intent=Intent.YES, quote="It was, but I moved last month."))
    assert step.outcome == Outcome.DECLINED and saved(engine) == [(1, "No")]


def test_moved_on_an_editable_yes_no_question_goes_to_the_update():
    question = "Is your service address [ADDRESS]?"
    raw = lead(question, "[ADDRESS]", editable=1, proceed=0, qtype="yes_no", metas=SERVICE)
    engine = start(raw)
    step = engine.handle(Turn(intent=Intent.YES, quote="It was, but I moved last month."))
    assert step.say == P.ADDRESS_CAPTURE and not engine.staged


def test_asking_to_change_something_else_does_not_answer_this_question():
    question = "Is your email address [EMAIL]?"
    raw = lead(question, "[EMAIL]", editable=1, qtype="yes_no", metas={"value": "tony@x.com"})
    engine = start(raw)
    step = engine.handle(Turn(intent=Intent.UNCLEAR, quote="I want to update my phone number"))
    assert step.say == P.join(P.UPDATE_UNAVAILABLE, engine._last_say) and not engine.staged
    step = engine.handle(Turn(intent=Intent.YES, quote="yes, but I want to update my address"))
    assert saved(engine) == [(1, "Yes")] and step.question_key == NEXT


def test_agreeing_to_a_change_of_supplier_is_not_an_update_request():
    engine = name_engine()
    engine.handle(name("Tony Stark"))
    step = engine.handle(Turn(intent=Intent.YES, quote="yes, change it"))
    assert step.outcome == Outcome.VERIFIED


# ------------------------------------------------------------------ service and billing


@pytest.mark.parametrize(
    "question,role",
    [
        ("Please state your service address. ([ADDRESS])", "service"),
        ("Please state your billing address. ([ADDRESS])", "billing"),
    ],
)
def test_only_the_asked_address_is_checked_and_edited(question, role):
    engine = address_engine(metas={**SERVICE, **BILLING}, question=question)
    own = {"service": "12 Crownsville Road, MD 21401", "billing": "90 Harbor Street, MD 21230"}
    other = {"service": own["billing"], "billing": own["service"]}
    assert engine.settles(address(own[role])) and not engine.settles(address(other[role]))
    engine.handle(address("I moved to 7 Elm Road"))
    engine.handle(YES)
    assert sent(engine.handle(YES)) == {f"{role}_address_1": "7 Elm Road"}
    engine.on_edit_result(True)
    parts = engine.script.enrollment[501]["[ADDRESS]"].parts
    kept = "billing_address_1" if role == "service" else "service_address_1"
    assert parts[kept] == {**SERVICE, **BILLING}[kept]


def test_an_unclear_service_or_billing_question_is_checked_but_never_edited():
    question = "Please state your service and billing address. ([ADDRESS])"
    engine = address_engine(metas={**SERVICE, **BILLING}, question=question)
    step = engine.handle(Turn(intent=Intent.UNCLEAR, quote="I want to update my address"))
    assert step.say.startswith(P.UPDATE_UNAVAILABLE)
    assert engine.handle(address("12 Crownsville Road, MD 21401")).question_key == NEXT


def test_a_part_tpv360_does_not_expose_is_never_sent():
    metas = {k: SERVICE[k] for k in ("service_address_1", "service_zipcode")}
    engine = address_engine(metas=metas)
    step = engine.handle(address("I moved to 456 Oak Avenue, Virginia 21403"))
    assert "Virginia" not in step.say
    engine.handle(YES)
    step = engine.handle(YES)
    assert sent(step) == {"service_address_1": "456 Oak Avenue", "service_zipcode": "21403"}
    assert "address_part_not_editable:state" in engine.flags


def test_two_editable_fields_with_no_way_to_tell_which_are_not_edited():
    raw = lead(
        "Is this correct?", "[EMAIL]", editable=1, proceed=0, qtype="yes_no", metas={"value": "a"}
    )
    details = raw["questions"][0]["editable_field_details"]
    details.append({**details[0], "field_id": 99})
    engine = start(raw)
    step = engine.handle(NO)
    assert step.outcome == Outcome.DECLINED and not step.edits


# ------------------------------------------------------------------ results of the edit


def test_a_partial_update_is_a_failure_and_says_which_parts_were_acknowledged():
    engine = address_engine()
    engine.handle(address("I moved to 456 Oak Avenue, 21403"))
    engine.handle(YES)
    assert len(engine.handle(YES).edits) == 2
    step = engine.on_edit_result(False, acknowledged=1)
    assert step.done and step.outcome == Outcome.INCOMPLETE and step.say == P.EDIT_FAILED
    assert engine.staged == []
    assert "edit_partial:501:1:1_of_2" in engine.flags
    assert "edit_acknowledged:501:1:service_address_1" in engine.flags
    parts = engine.script.enrollment[501]["[ADDRESS]"].parts
    assert parts["service_address_1"] == "456 Oak Avenue"
    assert parts["service_zipcode"] == "21401"
    assert not any("Oak" in flag for flag in engine.flags)  # flags carry no customer data


def test_an_updated_address_is_the_one_later_lines_say():
    engine = address_engine()
    engine.handle(address("I moved to 456 Oak Avenue"))
    engine.handle(YES)
    engine.handle(YES)
    engine.on_edit_result(True)
    assert engine.script.enrollment[501]["[ADDRESS]"].value.startswith("456 Oak Avenue, Annapolis")


def test_corrections_are_bounded():
    engine = address_engine(1, 0)
    engine.handle(address("I moved to 1 Oak Avenue"))
    for number in (2, 3, 4):
        step = engine.handle(address(f"No, it's {number} Oak Avenue.", Intent.NO))
        if step.done:
            break
    assert step.outcome == Outcome.DECLINED and not step.edits
    assert "correction_attempts_exhausted:501:1" in engine.flags


def test_a_new_prompt_has_a_new_key_and_a_re_ask_keeps_it():
    engine = email_engine()
    engine.handle(email("bob at new dot com"))
    engine.handle(spelled("bob at new dot com"))
    first = engine.turn_key
    engine.handle(Turn(intent=Intent.UNCLEAR, quote="what?"))
    assert engine.turn_key == first
    engine.handle(YES)
    assert engine.turn_key != first  # a yes to the read-back is not a yes to the update


def test_edit_requests_name_the_field_and_the_lead():
    engine = address_engine()
    engine.handle(address("I moved to 456 Oak Avenue"))
    engine.handle(YES)
    assert engine.handle(YES).edits == [
        EditTagRequest(
            lead_id=501, field_id=73, meta_key="service_address_1", value="456 Oak Avenue"
        )
    ]
