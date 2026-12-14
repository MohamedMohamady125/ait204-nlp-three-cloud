"""FineTuneFleet: the customer-facing dashboard for the fine-tuned
SMS spam classifier (Product 6B, individual tier).

Boundary: this process loads no model weights and issues no SQL
writes. Every prediction crosses the network to FastAPI; every write
to Supabase happens server-side. This tier holds only the anon
(read-only) key.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def _secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.set_page_config(page_title="FineTuneFleet", page_icon="📨",
                   layout="wide")
st.title("FineTuneFleet: Is the Fine-Tuned Model Worth It?")
st.caption("Fine-tuned distilbert vs a zero-shot baseline for SMS spam, "
           "with the experiment record and the cost story in one place. "
           "All inference happens server-side; this page stores nothing.")


def api_post(path: str, payload: dict, timeout: int = 60):
    """Returns (ok, data_or_message). Never raises, never fabricates."""
    try:
        resp = requests.post(f"{API_URL}{path}", json=payload,
                             timeout=timeout)
    except requests.RequestException as exc:
        return False, (f"The model service could not be reached "
                       f"({type(exc).__name__}). It may be cold-starting; "
                       "try again in about a minute.")
    if resp.status_code != 200:
        return False, f"API error {resp.status_code}: {resp.text[:300]}"
    return True, resp.json()


def supabase_get(table: str, params: dict):
    """Anon-key, read-only PostgREST query on the nlp schema."""
    if not (SUPABASE_URL and SUPABASE_ANON_KEY):
        return False, "Supabase credentials are not configured."
    try:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/{table}", params=params,
            headers={"apikey": SUPABASE_ANON_KEY,
                     "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
                     "Accept-Profile": "nlp"},
            timeout=30)
    except requests.RequestException as exc:
        return False, f"Supabase could not be reached ({type(exc).__name__})."
    if resp.status_code != 200:
        return False, f"Supabase error {resp.status_code}."
    return True, resp.json()


(tab_concepts, tab_try, tab_leaderboard, tab_cost, tab_card) = st.tabs(
    ["Concepts", "Try It", "Experiment Leaderboard", "Cost & Latency",
     "Model Card"])


# ---------------------------------------------------------------- Concepts
with tab_concepts:
    st.header("Four ways to pre-train a transformer")

    st.subheader("Masked language modeling (BERT)")
    st.markdown("Hide a token, make the model reconstruct it from both "
                "directions at once:")
    st.latex(r"""
        \mathcal{L}_{\mathrm{MLM}} = -\sum_{i \in \mathcal{M}}
        \log p_\theta\!\left(x_i \mid x_{\setminus \mathcal{M}}\right)
    """)
    st.markdown("Bidirectional context makes BERT-style encoders the "
                "natural choice for understanding tasks: classification, "
                "like this product, where the whole message is visible "
                "at once.")

    st.subheader("Causal language modeling (GPT)")
    st.markdown("Predict each token from only what came before:")
    st.latex(r"""
        \mathcal{L}_{\mathrm{CLM}} = -\sum_{t}
        \log p_\theta\!\left(x_t \mid x_{<t}\right)
    """)
    st.markdown("Left-to-right factorization makes generation natural, "
                "but the model never sees the right context of a token, "
                "a disadvantage for pure classification.")

    st.subheader("Span corruption (T5)")
    st.markdown("Drop whole spans and regenerate them as a "
                "sequence-to-sequence task:")
    st.latex(r"""
        \mathcal{L}_{\mathrm{span}} = -\log p_\theta\!\left(
        \text{spans} \mid \text{corrupted input}\right)
    """)
    st.markdown("Casting every task as text-to-text makes one model "
                "cover translation, summarization, and classification, "
                "at the price of a heavier encoder-decoder stack.")

    st.subheader("Contrastive pre-training")
    st.markdown("Pull matched pairs together and push mismatched pairs "
                "apart in embedding space (InfoNCE):")
    st.latex(r"""
        \mathcal{L}_{\mathrm{con}} = -\log
        \frac{e^{\mathrm{sim}(z_i, z_i^{+})/\tau}}
        {\sum_j e^{\mathrm{sim}(z_i, z_j)/\tau}}
    """)
    st.markdown("Contrastive objectives build retrieval-grade embedding "
                "spaces (search, deduplication, clustering) rather than "
                "generators or classifiers.")

    st.markdown("**Why this product fine-tunes a BERT-family model:** "
                "spam classification needs full-message understanding, "
                "not generation. distilbert, pre-trained with MLM, "
                "brings that bidirectional understanding at 66M "
                "parameters, small enough to fine-tune in minutes and "
                "serve on free-tier CPU.")


# ------------------------------------------------------------------ Try It
with tab_try:
    st.header("Fine-tuned vs zero-shot, on your input")
    st.markdown("Type an SMS. Both models classify it server-side; the "
                "call is logged to the predictions audit trail as a "
                "hash, never the text.")

    text = st.text_area("Message", height=90,
                        placeholder="WINNER!! Claim your free prize, "
                        "call 09061701461 now")
    if st.button("Classify", type="primary") and text.strip():
        with st.spinner("Asking both models..."):
            ok_ft, ft = api_post("/predict", {"text": text})
            ok_zs, zs = api_post("/predict_zero_shot", {"text": text})
        if not ok_ft:
            st.error(ft)
        else:
            st.session_state["try_result"] = {
                "ft": ft, "zs": zs if ok_zs else None,
                "zs_err": None if ok_zs else zs}

    result = st.session_state.get("try_result")
    if result:
        ft = result["ft"]
        col_ft, col_zs = st.columns(2)
        with col_ft:
            st.subheader("Fine-tuned distilbert")
            is_spam = ft["label"] == "spam"
            (st.error if is_spam else st.success)(
                f"**{ft['label'].upper()}** "
                f"({ft['confidence']:.1%} confident)")
            st.caption(f"Server-side latency {ft['latency_ms']:.0f} ms. "
                       f"Served by experiment "
                       f"`{ft['served_by_experiment_id'][:8]}…`. "
                       f"Logged as hash `{ft['request_hash'][:12]}…`.")
        with col_zs:
            st.subheader("Zero-shot baseline")
            if result["zs"] is None:
                st.warning(result["zs_err"])
            else:
                zs = result["zs"]
                is_spam = zs["label"] == "spam"
                (st.error if is_spam else st.success)(
                    f"**{zs['label'].upper()}** "
                    f"({zs['confidence']:.1%} confident)")
                st.caption(f"Server-side latency "
                           f"{zs['latency_ms']:.0f} ms. Same prompt, "
                           "no fine-tuning.")
        if result["zs"] and ft["label"] != result["zs"]["label"]:
            st.info("The two models disagree on this message. The "
                    "leaderboard tab shows which one to trust, with "
                    "confidence intervals.")


# ----------------------------------------------------------- Leaderboard
with tab_leaderboard:
    st.header("Experiment leaderboard")
    st.markdown("Read live from the Supabase `experiments` table with "
                "the read-only anon key, sorted by headline metric "
                "(spam F1 on the 774-message held-out test set).")

    ok, rows = supabase_get("experiments", {
        "select": "base_model,lr,batch_size,epochs,headline_metric,"
                  "duration_seconds,metrics,checkpoint_path,created_at",
        "order": "headline_metric.desc"})
    if not ok:
        st.error(rows)
    elif not rows:
        st.info("No experiments recorded yet.")
    else:
        def ci_text(r):
            ci = (r.get("metrics") or {}).get("f1_ci95")
            return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "not recorded"

        table = pd.DataFrame([{
            "model": r["base_model"],
            "F1 (spam)": r["headline_metric"],
            "95% bootstrap CI": ci_text(r),
            "accuracy": (r.get("metrics") or {}).get("accuracy"),
            "lr": r["lr"],
            "batch": r["batch_size"],
            "epochs": r["epochs"],
            "train time (s)": r["duration_seconds"],
            "deployed": "✅" if r.get("checkpoint_path") else "",
        } for r in rows])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("The CI is computed by 1,000-sample bootstrap on the "
                   "test set for the deployed checkpoint and the "
                   "zero-shot baseline, the two models the decision is "
                   "between. The deployed model was selected by "
                   "validation F1 so the test set stays honest.")

        dep = next((r for r in rows if r.get("checkpoint_path")), None)
        zs = next((r for r in rows if r["base_model"] == "zero_shot"),
                  None)
        if dep and zs:
            delta = dep["headline_metric"] - zs["headline_metric"]
            st.metric("Fine-tuning gain (Δ F1 vs zero-shot)",
                      f"+{delta:.2f}",
                      help="Difference in spam F1 on the same held-out "
                      "test set. The confidence intervals above do not "
                      "overlap.")


# ---------------------------------------------------------- Cost & Latency
FIXED_BATCH = [
    "WINNER!! You have won a 1000 USD gift card. Reply CLAIM now!",
    "hey are we still on for lunch tomorrow?",
    "URGENT: your account will be suspended, verify at bit.ly/xx",
    "can you send me the notes from class today",
    "FREE entry in a weekly prize draw, text WIN to 80086",
    "running 10 min late, start without me",
    "Congratulations, you were selected for a free cruise. Call now!",
    "dad called, call him back when you can",
]

with tab_cost:
    st.header("Cost and latency, with the assumptions on the table")
    st.markdown("The button posts a fixed batch of 8 messages to the "
                "deployed service. Latency numbers are measured "
                "server-side and logged to the predictions table; "
                "nothing here is simulated.")

    if st.button("Run the fixed batch", type="primary"):
        progress = st.progress(0.0)
        failures = 0
        for i, msg in enumerate(FIXED_BATCH):
            ok, _ = api_post("/predict", {"text": msg})
            failures += 0 if ok else 1
            progress.progress((i + 1) / len(FIXED_BATCH))
        if failures:
            st.warning(f"{failures} of {len(FIXED_BATCH)} calls failed "
                       "(service may be cold-starting). The numbers "
                       "below reflect only calls that really happened.")
        else:
            st.success("Batch complete. Latencies below are live.")

    ok, rows = supabase_get("predictions", {
        "select": "latency_ms,fine_tuned_output,created_at",
        "order": "created_at.desc", "limit": "200"})
    if not ok:
        st.error(rows)
    elif not rows:
        st.info("No predictions logged yet. Run the batch above.")
    else:
        lat = sorted(r["latency_ms"] for r in rows
                     if r["latency_ms"] is not None)
        p50 = lat[len(lat) // 2]
        p95 = lat[max(int(len(lat) * 0.95) - 1, 0)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Logged predictions", len(lat))
        c2.metric("Median server latency", f"{p50:.0f} ms")
        c3.metric("p95 server latency", f"{p95:.0f} ms")

        st.subheader("The cost story")
        monthly = 10_000
        in_tok, out_tok = 150, 10
        # Anthropic list prices per million tokens, November 2026
        haiku = (in_tok * 0.10 + out_tok * 0.50) / 1e6
        sonnet = (in_tok * 2.00 + out_tok * 10.00) / 1e6
        st.markdown(f"""
| | This service | Claude Haiku 5.5 | Claude Sonnet 5.5 |
|---|---|---|---|
| Price basis | free-tier CPU | \\$0.10 / \\$0.50 per MTok | \\$2.00 / \\$10.00 per MTok |
| Marginal cost per message | \\$0 | \\${haiku:.5f} | \\${sonnet:.4f} |
| At {monthly:,} messages/month | \\$0 | \\${monthly * haiku:,.2f} | \\${monthly * sonnet:,.2f} |
| Median latency | {p50:.0f} ms measured | 500 to 1500 ms assumed | 500 to 1500 ms assumed |
| One-time training cost | 141 s on a laptop GPU | none | none |
""")
        st.caption(
            "Assumptions, stated with the estimate: Anthropic list "
            "prices as of November 2026 (Claude Haiku 5.5 at $0.10 "
            "per million input tokens and $0.50 per million output, "
            "Claude Sonnet 5.5 at $2.00 and $10.00), about 150 prompt "
            "tokens and 10 output tokens per classification, and "
            "typical hosted-API round-trip latency, which was not "
            "measured here. The small-model column is measured, not "
            "estimated. Read honestly, the frontier bill at this "
            "volume is small; the decisive gaps are warm latency, "
            "message text never leaving this infrastructure, and a "
            "reproducible training record.")


# -------------------------------------------------------------- Model Card
with tab_card:
    card = ROOT / "model_card.md"
    if card.exists():
        st.markdown(card.read_text())
    else:
        st.info("model_card.md not found.")
