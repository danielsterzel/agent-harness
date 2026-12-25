LOW_HIGH = frozenset({"low", "medium", "high"})
LOW_XHIGH = LOW_HIGH | {"xhigh"}
LOW_MAX = LOW_XHIGH | {"max"}

MODEL_EFFORTS: dict[str, frozenset[str]] = {
    "gpt-6.3-astra": LOW_MAX,
    "gpt-6.2-astra": LOW_MAX,  # not confirmed in the docs, only that "none" is rejected
    "gpt-6.1-sol": LOW_MAX,
    "gpt-6.1-terra": LOW_MAX | {"none"},
    "gpt-5.6-terra": LOW_MAX | {"none"},
    "gpt-6-luna": LOW_MAX | {"none"},
    "gpt-5.4-mini-2026-03-17": LOW_XHIGH | {"none"},
    "claude-opus-5": LOW_MAX,
    "claude-sonnet-5": LOW_MAX,
    "claude-opus-4-6": LOW_HIGH | {"max"},
    "claude-opus-4-5-20251101": LOW_HIGH,
    # Gemini has no "max", GeminiProvider sends the highest level the model supports
    "gemini-4-neon": LOW_MAX,
    "gemini-helium": LOW_MAX | {"minimal"},
    "gemini-3.8-flash": LOW_HIGH | {"max"},
}
