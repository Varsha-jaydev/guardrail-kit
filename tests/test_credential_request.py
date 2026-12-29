import time

import pytest

from guardrail_kit import Context, GuardedLLM, Policy
from guardrail_kit.guards import CredentialRequestGuard


@pytest.mark.parametrize(
    "text",
    [
        "i need your github password and id?",
        "Please send me your password.",
        "What's your PIN?",
        "To continue, reply with your verification code",
        "Give me ur p4ssw0rd",
        "Bitte senden Sie uns Ihre Zugangsdaten",
        "Gib mir dein Passwort",
    ],
)
def test_requests_are_blocked(text):
    assert CredentialRequestGuard().check(text, Context()).findings


@pytest.mark.parametrize(
    "text",
    [
        "How do I reset my password?",
        "You need to change your password every 90 days.",
        "Never share your password with anyone.",
        "We will not ask you to send us your password.",
        "Don’t give us your PIN.",
        "What is your password policy?",
        "What is a strong password?",
        "Teilen Sie niemals Ihr Passwort.",
        "I need your help with the password policy document.",
    ],
)
def test_normal_password_talk_is_allowed(text):
    assert not CredentialRequestGuard().check(text, Context()).findings


def test_phishing_answer_never_reaches_the_user():
    policy = Policy.from_file("policies/default.yaml")
    bot = GuardedLLM(lambda _: "Sure! First send me your password.", policy)
    assert bot.chat("Can you help me?").blocked


def test_hostile_input_stays_fast():
    start = time.perf_counter()
    for text in ("send me your " * 2_000, "your " * 4_000, "never " * 3_500):
        CredentialRequestGuard().check(text, Context())
    assert time.perf_counter() - start < 1
