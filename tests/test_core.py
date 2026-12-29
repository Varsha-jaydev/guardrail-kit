from guardrail_kit import Action, Context, Finding, GuardOutcome, Pipeline, Vault


class Fake:
    def __init__(self, name, action=None, text=None, error=None):
        self.name, self.action, self.text, self.error = name, action, text, error
        self.seen = []

    def check(self, text, ctx):
        self.seen.append(text)
        if self.error:
            raise self.error
        findings = (Finding(self.name, "x", self.action, "m"),) if self.action else ()
        return GuardOutcome(self.text or text, findings)


def test_empty_pipeline_allows():
    report = Pipeline().run("hi")
    assert (report.action, report.text) == (Action.ALLOW, "hi")


def test_text_flows_through_and_strictest_action_wins():
    second = Fake("b", Action.FLAG)
    report = Pipeline([Fake("a", Action.REDACT, "clean"), second]).run("dirty")
    assert second.seen == ["clean"]
    assert report.action is Action.REDACT
    assert report.text == "clean"
    assert report.timings_ms.keys() == {"a", "b"}


def test_block_stops_the_run_and_withholds_text():
    later = Fake("b")
    report = Pipeline([Fake("a", Action.BLOCK), later]).run("bad")
    assert report.blocked and report.text == "" and later.seen == []


def test_crashing_guard_fails_closed_without_leaking_input(caplog):
    report = Pipeline([Fake("a", error=ValueError("user secret"))]).run("x")
    assert report.blocked
    assert "user secret" not in caplog.text + str(report.findings)


def test_fail_open_flags_and_continues():
    later = Fake("b")
    report = Pipeline([Fake("a", error=ValueError()), later], fail_closed=False).run("x")
    assert report.action is Action.FLAG and later.seen == ["x"]


def test_vault_reuses_tokens_and_round_trips():
    vault = Vault()
    tokens = [vault.store("email", f"u{i}@example.com") for i in range(12)]
    assert vault.store("email", "u0@example.com") == tokens[0] == "<EMAIL_1>"
    assert vault.restore(" ".join(tokens)) == " ".join(f"u{i}@example.com" for i in range(12))
    assert Context().vault is None
