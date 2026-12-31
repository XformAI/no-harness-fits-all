"""Sanity check: credentials work and each model answers. Costs well under one cent."""
import anthropic

from mas.pricing import PRICES, call_cost

client = anthropic.Anthropic()
total = 0.0
for model in PRICES:
    try:
        r = client.messages.create(model=model, max_tokens=2000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": "Reply with the single word OK."}])
        c = call_cost(model, r.usage)
        total += c
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        print(f"{model:<20} {r.stop_reason:<10} '{text}'  in={r.usage.input_tokens} out={r.usage.output_tokens} ${c:.5f}")
    except anthropic.AuthenticationError:
        raise SystemExit("Authentication failed: set ANTHROPIC_API_KEY (see README).")
    except anthropic.APIStatusError as e:
        print(f"{model:<20} ERROR {e.status_code}: {e.message}")
print(f"total ${total:.5f}")
