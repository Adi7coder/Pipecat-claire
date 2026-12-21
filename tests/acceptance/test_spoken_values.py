"""Spec: reading values out of the caller's own words (numbers, letters, emails, addresses,
requests, yes and no). Nothing is guessed: a value that was not said is not returned."""

import itertools

import pytest

from claire.matching.address import Address, address_from_parts, requirement, same_part
from claire.matching.email import email_from_speech, fix_email, valid_email
from claire.matching.identity import account_from_speech, match_account, match_email, match_phone
from claire.matching.name import NameVerdict, match_name, match_spelled, said_name
from claire.matching.numbers import corrected_digits, spoken_digits
from claire.matching.spelling import parse_spelling
from claire.matching.spoken_address import hear_address
from claire.matching.utterance import (
    contradicts_yes,
    grants_permission,
    has_moved,
    is_pure_hold,
    is_repeat_request,
    latest_value,
    wants_update,
    yes_or_no,
)

# ------------------------------------------------------------------ names


@pytest.mark.parametrize(
    "said",
    [
        "Tony Stark",
        "Sorry, I meant Tony Stark.",
        "Bruce Wayne. Sorry, I meant Tony Stark.",
        "Actually, it's Tony Stark.",
        "No, it's Tony Stark.",
        "Let me correct that, Tony Stark.",
        "I mean Tony Stark",
        "my name is Tony Stark, thank you",
        "not Bruce Wayne, Tony Stark",
    ],
)
def test_the_name_the_caller_settled_on(said):
    assert said_name(said, "Tony Stark") == "Tony Stark"


@pytest.mark.parametrize(
    "said", ["I'm not Tony Stark", "Tony Stark is my husband", "No.", "what is this about", "um"]
)
def test_words_that_do_not_give_the_callers_name(said):
    assert said_name(said, "Tony Stark") is None


def test_ordinary_words_that_are_the_records_own_name_are_a_name():
    assert said_name("Will Smith", "Will Smith") == "Will Smith"
    assert said_name("An Do", "An Do") == "An Do"


@pytest.mark.parametrize(
    "record,heard,weak",
    [
        ("Tony Stark", "Tony Stork", ["Stark"]),
        ("Tony Stark", "Toni Stark", ["Tony"]),
        ("Priya Sharma", "Pria Sarma", ["Priya", "Sharma"]),
        ("Catherine Smith", "Kathryn Smith", ["Catherine"]),
    ],
)
def test_strict_policy_a_similar_name_is_clarified_not_accepted(record, heard, weak):
    assert match_name(record, heard).verdict == NameVerdict.MATCH  # the relaxed policy
    res = match_name(record, heard, strict=True)
    assert res.verdict == NameVerdict.SPELL and res.weak == weak


@pytest.mark.parametrize(
    "record,heard",
    [
        ("Tony Stark", "tony stark"),
        ("José Núñez", "Jose Nunez"),
        ("Mary Ann O'Brien", "Maryann O Brien"),
        ("Priya Kumari Sharma", "Priya Sharma"),
    ],
)
def test_strict_policy_accepts_the_same_name_however_it_is_written(record, heard):
    assert match_name(record, heard, strict=True).verdict == NameVerdict.MATCH


# ------------------------------------------------------------------ spelling


@pytest.mark.parametrize(
    "said",
    [
        "S T A R K",
        "s-t-a-r-k.",
        "S as in Sam, T as in Tom, A, R, K",
        "Sierra Tango Alpha Romeo Kilo",
        "it's S T A R K",
        "Stark, S T A R K",
        "S T O R K, sorry, S T A R K",
        "capital S T A R K",
    ],
)
def test_ways_to_spell_a_name(said):
    assert match_spelled("Stark", said)


def test_spelling_groups_doubles_and_doubtful_letters():
    assert parse_spelling("T O N Y space S T A R K") == ["tony", "stark"]
    assert parse_spelling("S T A double R") == ["starr"]
    assert parse_spelling("M as in Nancy A R K") is None  # which letter? not ours to pick
    assert parse_spelling("Tony Stark") is None
    assert not match_spelled("Stark", "S T O R K")


# ------------------------------------------------------------------ numbers


def test_phone_said_in_groups_words_and_hundreds():
    assert spoken_digits("two one seven, fifty five five, zero one two three") == "2175550123"
    assert spoken_digits("one eight hundred, six seven five, 8877") == "18006758877"
    assert spoken_digits("oh, it's 217-555-0123") == "2175550123"
    assert match_phone("0217 555 0123", "oh two one seven triple five oh one two three")


def test_other_digits_in_front_of_the_phone_number_are_not_ignored():
    assert match_phone("+1 217 555 0123", "1 217 555 0123")
    assert not match_phone("217 555 0123", "99 217 555 0123")
    assert not match_phone("217 555 0123", "555 0123")


@pytest.mark.parametrize(
    "said",
    [
        "the last four are 0123",
        "last four digits should be zero one two three",
        "not 0124, 0123",
        "0123, not 0124",
        "sorry, 0123",
        "actually it's 217 555 0123",
    ],
)
def test_one_part_of_a_number_is_corrected(said):
    assert corrected_digits("2175550124", said) == "2175550123"


def test_a_plain_answer_is_not_a_partial_correction():
    assert corrected_digits("2175550124", "217 555 0199") == ""
    assert corrected_digits("", "last four are 0123") == ""


def test_account_number_without_the_words_around_it():
    assert account_from_speech("my account number is five six three two") == "5632"
    assert account_from_speech("it's W, zero zero one, A as in Alpha") == "W001A"
    assert match_account("56320650-374-5", "It's 5632 0650, 374, 5.")
    assert not match_account("56320650-374-5", "It's 5632 0650, 374.")


# ------------------------------------------------------------------ email


@pytest.mark.parametrize(
    "said",
    [
        "tony dot stark at example dot com",
        "My email is Tony.Stark@example.com.",
        "t o n y dot s t a r k at example dot com",
        "T-O-N-Y dot S-T-A-R-K at example dot com",
        "it's tony dot stark, at, example dot com, please",
        "T as in Tom O N Y dot stark at example dot com",
        "bruce at wayne dot com, sorry, tony dot stark at example dot com",
        "tony period stark at the rate example dot com",
    ],
)
def test_one_address_said_many_ways(said):
    assert email_from_speech(said) == "tony.stark@example.com"


def test_an_address_inside_a_sentence():
    for said in (
        "I have a new email, it's priya at yahoo dot com",
        "please change my email to priya at yahoo dot com",
        "the correct email address is priya at yahoo dot com, thanks",
    ):
        assert email_from_speech(said) == "priya@yahoo.com", said
    assert email_from_speech("back to school at yahoo dot com") == "backtoschool@yahoo.com"


def test_symbols_digits_and_repeats():
    assert email_from_speech("tony underscore s minus 7 at x dot co dot uk") == "tony_s-7@x.co.uk"
    assert email_from_speech("anna double l zero one at x dot com") == "annall01@x.com"
    assert email_from_speech("j o h n at x dot com") == "john@x.com"  # "o" is a letter


def test_names_that_are_also_code_words_stay_names():
    assert email_from_speech("mike at gmail dot com") == "mike@gmail.com"
    assert email_from_speech("mike india kilo echo at gmail dot com") == "mike@gmail.com"


@pytest.mark.parametrize(
    "said", ["tony at example", "um I think so", "yes", "", "at gmail dot com"]
)
def test_an_unfinished_address_is_not_completed(said):
    assert email_from_speech(said) is None


@pytest.mark.parametrize(
    "said,fixed",
    [
        ("the third letter is n", "tony_stark@gmail.com"),
        ("not m, it's n", "tony_stark@gmail.com"),
        ("n, not m", "tony_stark@gmail.com"),
        ("no, it's n as in nancy, not m as in mike", "tony_stark@gmail.com"),
        ("it's a dash, not an underscore", "tomy-stark@gmail.com"),
        ("change the underscore to a dot", "tomy.stark@gmail.com"),
        ("the second t should be p", "tomy_spark@gmail.com"),
        ("there's a 7 after stark", "tomy_stark7@gmail.com"),
        ("the domain is yahoo", "tomy_stark@yahoo.com"),
        ("remove the underscore", "tomystark@gmail.com"),
    ],
)
def test_one_character_of_an_email_is_corrected(said, fixed):
    assert fix_email("tomy_stark@gmail.com", said) == fixed


@pytest.mark.parametrize("said", ["yes", "it's t, not k and also something else", "p, not z", "no"])
def test_a_fix_that_does_not_apply_changes_nothing(said):
    assert fix_email("tomy_stark@gmail.com", said) is None


def test_a_fix_with_two_possible_places_is_not_guessed():
    assert fix_email("anna@x.com", "not n, m") is None


def test_email_match_reads_past_the_words_around_it():
    assert match_email("tony@x.com", "yes it's tony at x dot com")
    assert not match_email("tony@x.com", "toni at x dot com")
    assert valid_email("a@b.co") and not valid_email("a@b") and not valid_email("a..b@c.com")


# ------------------------------------------------------------------ address

FULL = {"street": "123 Main Street", "state": "Illinois", "zip": "62701"}
WRITTEN = ("123 Main Street", "Illinois", "62701")
WORDS = ("one two three Main Street", "Illinois", "six two seven oh one")
CUED = ("the street is 123 Main Street", "the state is Illinois", "the ZIP is 62701")


@pytest.mark.parametrize("parts", [WRITTEN, WORDS, CUED])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("sep", [", ", " "])
def test_address_parts_in_all_six_orders(parts, order, sep):
    heard = hear_address(sep.join(parts[i] for i in order))
    assert {k: v for k, v in heard.parts.items() if k != "city"} == FULL


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("sep", [", ", " "])
def test_all_six_orders_for_a_street_without_a_house_number(order, sep):
    """Five digits right before a street name can be its number or the ZIP code. Both readings
    are kept; the record decides."""
    parts = ("Crownsville Road", "Maryland", "21401")
    heard = hear_address(sep.join(parts[i] for i in order))
    wanted = {"street": "Crownsville Road", "state": "Maryland", "zip": "21401"}
    assert wanted in (heard.parts, heard.other)


@pytest.mark.parametrize(
    "said,parts",
    [
        ("It's Crownsville Road, Maryland, 21401.", {"street", "state", "zip"}),
        ("The ZIP is 21401 and the state is Maryland.", {"state", "zip"}),
        ("My street is Crownsville Road.", {"street"}),
        ("Sorry, I meant 21401.", {"zip"}),
        ("The ZIP is two one four zero one.", {"zip"}),
        (
            "I've moved to 789 Pine Road, Baltimore, Maryland 21201.",
            {"street", "city", "state", "zip"},
        ),
    ],
)
def test_natural_address_answers(said, parts):
    assert set(hear_address(said).parts) == parts


def test_a_state_is_never_worked_out_from_a_zip_or_a_city():
    assert "state" not in hear_address("Crownsville Road, Annapolis, 21401").parts


def test_a_part_named_without_a_value_and_a_new_house_number():
    assert hear_address("Everything is correct except my ZIP.").named == ["zip"]
    heard = hear_address("The house number should be 465.")
    assert heard.house_number == "465" and not heard.parts


def test_the_last_value_wins_and_a_denied_one_never_counts():
    assert hear_address("the ZIP is 21402, sorry, 21401").parts == {"zip": "21401"}
    assert hear_address("not 21401, 21402").parts["zip"] == "21402"
    assert "state" not in hear_address("I'm not in Maryland").parts


def test_a_place_name_inside_a_street_is_not_the_state():
    heard = hear_address("123 Washington Street, Seattle, Washington 98101")
    assert heard.parts == {
        "street": "123 Washington Street",
        "city": "Seattle",
        "state": "Washington",
        "zip": "98101",
    }


@pytest.mark.parametrize(
    "record,heard",
    [
        ("5 5th Avenue", "5 6th Avenue"),
        ("5 N Main Street", "5 South Main Street"),
        ("5 Washington Street", "5 Washington Avenue"),
        ("123 Main Street", "125 Main Street"),
    ],
)
def test_streets_that_look_alike_but_are_not_the_same(record, heard):
    assert not same_part("street", record, heard)


def test_a_record_without_state_or_zip_is_checked_on_county_and_city():
    record = Address(street="5 Elm Road", county="Anne Arundel County", city="Crofton")
    assert requirement(record) == ("street", "city", "county")
    assert requirement(Address(street="5 Elm Road", state="MD", zip="21401", city="X")) == (
        "street",
        "state",
        "zip",
    )


@pytest.mark.parametrize(
    "record",
    [
        Address(state="MD", zip="21401"),  # no street
        Address(street="5 Elm Road", state="MD"),  # no ZIP code and no city
        Address(street="5 Elm Road", county="Baltimore County", city="Baltimore"),
        Address(street="N/A", state="MD", zip="21401"),
    ],
)
def test_a_record_that_cannot_be_checked_says_so(record):
    assert requirement(record) is None


def test_a_missing_service_part_is_never_filled_from_the_billing_address():
    parts = {
        "service_address_1": "5 Elm Road",
        "service_zipcode": "",
        "billing_address_1": "9 Oak Lane",
        "billing_zipcode": "21401",
    }
    assert address_from_parts(parts).zip is None
    assert address_from_parts(parts, "billing") == Address(street="9 Oak Lane", zip="21401")


# ------------------------------------------------------------------ what kind of answer


@pytest.mark.parametrize(
    "said", ["yes", "Yes, I do.", "yes that's correct", "yes yes", "no, sorry, yes", "no wait, yes"]
)
def test_clear_yes(said):
    assert yes_or_no(said) is True


@pytest.mark.parametrize("said", ["no", "No, I don't.", "not really", "yes, sorry, no", "nope"])
def test_clear_no(said):
    assert yes_or_no(said) is False


@pytest.mark.parametrize(
    "said", ["yes but what about the fee", "yes no", "maybe", "no it's Priya", "", "I moved"]
)
def test_not_a_clear_answer(said):
    assert yes_or_no(said) is None


def test_a_refusal_never_counts_as_a_models_yes():
    assert contradicts_yes("I don't think so") and contradicts_yes("not at all")
    assert not contradicts_yes("no problem") and not contradicts_yes("yes, I don't mind")


@pytest.mark.parametrize("said", ["yes", "sure, go ahead", "please update it", "that's fine"])
def test_permission_in_the_callers_words(said):
    assert grants_permission(said)


@pytest.mark.parametrize(
    "said",
    ["no", "don't change it", "keep the old one", "what's the weather", "", "hmm", "leave it"],
)
def test_no_permission_without_the_callers_words(said):
    assert not grants_permission(said)


def test_requests():
    assert is_repeat_request("Sorry, could you repeat that?") and is_repeat_request("Pardon me?")
    assert not is_repeat_request("I repeat, it's Stark")
    assert is_pure_hold("Hold on, let me check.") and is_pure_hold("one moment please")
    assert not is_pure_hold("no wait, it's Stark")
    assert wants_update("I want to update my address") and not wants_update("don't change my email")
    assert has_moved("It was, but I moved last month.") and not has_moved("I live there")
    assert latest_value("Wayne. Sorry, I meant Stark") == "Stark"
