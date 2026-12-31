"""Per-call USD cost from the API's usage block.

Prices are USD per 1M tokens: (input, output, cache_read, cache_write_5m).
Source: Anthropic price list as of Nov 2026. Cache writes are billed at 1.25x input (5-minute TTL).
ASSUMPTION to verify after the pilot: the Haiku 5.5 cache-read price (0.1x input).
Compare `results/<exp>/runs.jsonl` total against the Console usage page after the pilot.
"""

PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
# Haiku 5.5 charges more once a single prompt exceeds 100K tokens.
HAIKU_LONG = (0.50, 2.50, 0.05, 0.625)


def call_cost(model: str, usage) -> float:
    inp = usage.input_tokens or 0
    out = usage.output_tokens or 0
    cr = getattr(usage, "cache_read_input_tokens", 0) or 0
    cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
    p_in, p_out, p_cr, p_cw = PRICES[model]
    if model == "claude-haiku-5-5" and inp + cr + cw > 100_000:
        p_in, p_out, p_cr, p_cw = HAIKU_LONG
    return (inp * p_in + out * p_out + cr * p_cr + cw * p_cw) / 1_000_000
