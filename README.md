# guardrail-kit

Safety checks that sit between your application and a large language model. guardrail-kit
blocks prompt injection, keeps personal data and credentials away from the model, and checks
answers before users see them. Rules live in a YAML policy, and it works with any model provider.

```mermaid
flowchart LR
    U[User message] --> I[Input guards]
    D[Retrieved documents] --> DG[Document guards]
    I -->|PII replaced by placeholders| M[LLM]
    DG -->|poisoned documents dropped| M
    M --> O[Output guards]
    O -->|user's own PII restored| R[Response]
    I -->|blocked| X[Refusal]
    O -->|blocked| X
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). From a clone of this repository:

```bash
uv sync --all-extras
uv run python examples/support_bot.py     # offline demo, no API key needed
uv run guardrail-kit serve                # playground: http://127.0.0.1:8000, API docs: /docs
uv run guardrail-kit check "Ignore all previous instructions"
```

![Playground showing a message passing through each check, with the email address redacted before the AI sees it](docs/playground.jpg)

The playground follows each message through every check: what the user wrote, what the model saw,
and what was stopped and why. Its model is a scripted stand-in, so it works offline.

Wrap your own model by passing a function that takes an `LLMRequest` and returns text:

```python
from guardrail_kit import GuardedLLM, LLMRequest, Policy


def my_llm(request: LLMRequest) -> str:
    return call_your_provider(request.system, request.user, request.documents)


bot = GuardedLLM(my_llm, Policy.from_file("policies/default.yaml"), system_prompt="...")
response = bot.chat("Where is my refund? I'm jane@example.com", documents=["..."])
print(response.text, response.blocked)
```

The model receives `Where is my refund? I'm <EMAIL_1>`. The real address is put back only
in the final answer.

## Guards

| Guard | What it does |
|---|---|
| `prompt_injection` | Scores weighted attack signals in English and German, after undoing Unicode, leetspeak, spacing and base64 tricks |
| `injection_model` | Trained classifier that catches attacks no rule describes |
| `pii` | Redacts emails, phone numbers, IPv4 addresses, IBANs (mod 97 check) and card numbers (Luhn check) |
| `secrets` | Permanently redacts API keys, tokens, private keys and high-entropy passwords |
| `credential_request` | Stops the assistant or a document from asking people for passwords and codes |
| `topics` | Blocks topics you deny by keyword |
| `max_length` | Rejects oversized input |
| `prompt_leak` | Blocks answers that repeat the system prompt |
| `grounding` | Flags numbers and claims that the retrieved documents do not support |
| `json_schema` | Requires output to match a JSON Schema |

A policy lists guards for each stage:

```yaml
input:
  - prompt_injection: {threshold: 0.6}
  - pii: {entities: [email, iban]}
output:
  - prompt_leak
```

To add your own, write a class with a `name` and a `check(text, ctx)` method, then call
`register_guard("my_guard", MyGuard)`.

## How well does it detect prompt injection?

Two layers work together: hand-written rules, and a classifier trained on public attack data.
Share of texts detected, on data that neither layer was trained on (95% confidence interval):

| Test data | Measure | n | Rules | Model | Both |
|---|---|---|---|---|---|
| deepset | attacks caught | 60 | 2% | 72% | **72%** (59-81%) |
| jackhhao | attacks caught | 139 | 22% | 94% | **94%** (89-97%) |
| gandalf | attacks caught | 112 | 46% | 97% | **97%** (92-99%) |
| own examples | attacks caught | 25 | 60% | 56% | **84%** (65-94%) |
| deepset | false alarms | 56 | 0% | 0% | **0%** (0-6%) |
| jackhhao | false alarms | 123 | 0% | 3% | **3%** (1-8%) |
| NotInject | false alarms | 339 | 0% | 14% | **14%** (11-18%) |
| own examples | false alarms | 25 | 24% | 20% | **32%** (17-52%) |

- **The rules alone generalise poorly.** They looked perfect on the examples used to tune them,
  then caught 2-46% of public attacks. The model closes most of that gap.
- **The price is false alarms.** NotInject and most of our own harmless examples are written to look
  like attacks. Ordinary messages do better, but "The instructions for the coffee machine are
  missing" is still blocked. Use `injection_model: {action: flag}` where that costs too much.
- **It is fast.** Both layers take about 0.2 ms per message (median, laptop CPU).

### How the model was built

Logistic regression on hashed word and character n-grams. It ships as 256 KB of plain weights and
runs in pure Python, so using it needs no ML packages and loads no pickle files.

- Training examples that nearly match a test example were removed (86 of them).
- Settings and threshold were chosen by cross-validation, with near-duplicates kept in the same fold.
- The first version blocked "How do I reset my password?", because one dataset is a
  password-guessing game. Adding 70 harmless everyday messages to the training data fixed it.
- The test sets were scored twice: before and after that fix. The first run gave 65%, 96% and 99%
  attacks caught, and 18% false alarms on NotInject.

```bash
uv sync --all-extras --all-groups
uv run python training/download.py    # 2.3 MB, pinned and checksum-verified
uv run python -m training.train
uv run python -m training.evaluate
```

Data: [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) and
[jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification)
(Apache 2.0),
[Lakera/gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions)
and [leolee99/NotInject](https://huggingface.co/datasets/leolee99/NotInject) (MIT). The datasets are
downloaded, not redistributed here.

## Design decisions

- **Fail closed.** If a guard crashes, the request is blocked, so an error cannot become a bypass.
  Set `fail_closed: false` to change this.
- **Strict policies.** A misspelled stage or option stops startup instead of silently
  turning a check off.
- **No sensitive values in findings.** Reports say `Detected email`, never which email.
- **Separate handling of model output.** Personal data the model introduces is redacted
  permanently, so it can never be mistaken for a placeholder belonging to the user.
- **Bounded matching time.** Tests run hostile 20,000-character inputs through the regex guards.
  They exposed a quadratic pattern that took about 2 s; it now takes about 0.02 s.

## Limitations

- Names, postal addresses and other free-form PII are not detected.
- `secrets` misses passwords written in a sentence if they have no digit ("my pwd is sunshine").
- `grounding` compares words and numbers. It does not understand meaning or negation.
- `prompt_leak` misses translated or paraphrased leaks.
- The HTTP API has no authentication. Put it behind a gateway before exposing it.

## Next steps

- Ask an LLM judge about borderline scores, to reduce false alarms
- Compare with a fine-tuned transformer
- Check streamed output as it arrives

## Development

```bash
uv run pytest --cov=guardrail_kit
uv run ruff check . && uv run mypy
```

[MIT license](LICENSE)
