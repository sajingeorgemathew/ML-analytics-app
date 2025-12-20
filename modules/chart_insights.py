from typing import Any, Dict, List
import json
import os

try:
    import streamlit as st
except Exception:
    st = None

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _safe_get(d: Dict[str, Any], key: str, default: Any) -> Any:
    return d.get(key, default) if isinstance(d, dict) else default


def _bullet(lines: List[str]) -> str:
    return "\n".join([f"- {line}" for line in lines if line])


def generate_chart_interpretation(
    chart_spec: Dict[str, Any],
    data_profile: Dict[str, Any],
    sample_rows: Any,
    tone: str = "business",
    use_ai: bool = False,
) -> str:
    """
    Rule-based interpretation using chart_spec + data_profile.
    Returns a markdown string with three sections.
    """
    chart_type = _safe_get(chart_spec, "chart_type", "chart")
    x = _safe_get(chart_spec, "x", None)
    y = _safe_get(chart_spec, "y", None)
    value_col = _safe_get(chart_spec, "value_col", None)
    category_col = _safe_get(chart_spec, "category_col", None)
    agg = _safe_get(chart_spec, "agg", None)
    top_n = _safe_get(chart_spec, "top_n", None)

    n_rows = _safe_get(data_profile, "n_rows", None)
    n_cols = _safe_get(data_profile, "n_cols", None)
    missing = _safe_get(data_profile, "missingness", {})
    stats = _safe_get(data_profile, "numeric_stats", {})
    counts = _safe_get(data_profile, "value_counts", {})

    # Optional AI path (safe fallback)
    api_key = None
    if use_ai:
        if st is not None:
            api_key = st.secrets.get("OPENAI_API_KEY", None)
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")

    if use_ai and api_key and OpenAI is not None:
        try:
            client = OpenAI(api_key=api_key)
            sample_payload = sample_rows
            if hasattr(sample_rows, "to_dict"):
                sample_payload = sample_rows.head(20).to_dict(orient="records")

            prompt = {
                "chart_spec": chart_spec,
                "data_profile": data_profile,
                "sample_rows": sample_payload,
                "tone": tone,
                "output_format": {
                    "sections": [
                        "What this chart shows",
                        "Key takeaways (2-4 bullets)",
                        "What to check next (1-2 bullets)",
                    ]
                },
            }

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a data analyst. Keep it concise and business-friendly.",
                    },
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                temperature=0.2,
            )
            ai_text = response.choices[0].message.content
            if ai_text:
                return ai_text
        except Exception:
            pass

    # What this chart shows (rule-based)
    show_bits = [f"This {chart_type} visual summarizes"]
    if x and y:
        show_bits.append(f"the relationship between `{x}` and `{y}`.")
    elif category_col and value_col:
        show_bits.append(f"`{value_col}` aggregated by `{category_col}`.")
    elif category_col:
        show_bits.append(f"the distribution of `{category_col}`.")
    elif value_col:
        show_bits.append(f"the distribution of `{value_col}`.")
    else:
        show_bits.append("the selected data columns.")

    if agg:
        show_bits.append(f"Aggregation: `{agg}`.")
    if top_n:
        show_bits.append(f"Top N: {top_n}.")

    what_this_shows = " ".join(show_bits)

    # Key takeaways
    takeaways: List[str] = []

    # Missingness for involved columns
    involved_cols = [c for c in [x, y, value_col, category_col] if c]
    for col in involved_cols:
        miss = _safe_get(missing, col, None)
        if miss is not None:
            takeaways.append(f"`{col}` missingness is {_fmt_pct(miss)}.")

    # Numeric stats
    for col in involved_cols:
        if col in stats:
            s = stats[col]
            if isinstance(s, dict):
                mean = s.get("mean")
                median = s.get("median")
                std = s.get("std")
                if mean is not None and median is not None:
                    takeaways.append(
                        f"`{col}` mean {mean:.3f}, median {median:.3f}, std {std:.3f}."
                    )

    # Top categories
    if category_col and category_col in counts:
        top_items = counts[category_col][:3]
        if top_items:
            top_str = ", ".join([f"{k} ({v})" for k, v in top_items])
            takeaways.append(f"Top categories: {top_str}.")

    # Sample size
    if n_rows is not None and n_cols is not None:
        takeaways.append(f"Profiled on {n_rows} rows and {n_cols} columns.")

    if not takeaways:
        takeaways.append("No strong signals detected from the current profile.")

    # What to check next
    next_steps: List[str] = []
    if category_col and value_col and agg in ("sum", "mean"):
        next_steps.append("Check category outliers driving the aggregate.")
    if value_col and value_col in stats:
        next_steps.append("Review skew or long-tail behavior for this metric.")
    if category_col and category_col in counts:
        next_steps.append("Validate whether low-frequency categories are meaningful.")
    if not next_steps:
        next_steps.append("Try a different column or aggregation for contrast.")

    intro = "What this chart shows"
    key = "Key takeaways"
    nxt = "What to check next"
    if tone and tone != "business":
        intro = "What you are seeing"
        key = "Key observations"
        nxt = "Next checks"

    return (
        f"**{intro}**\n"
        f"{what_this_shows}\n\n"
        f"**{key}**\n"
        f"{_bullet(takeaways)}\n\n"
        f"**{nxt}**\n"
        f"{_bullet(next_steps)}"
    )
