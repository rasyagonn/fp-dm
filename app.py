"""ToxiGuard, a Streamlit interface for the frozen Jigsaw models."""

from csv import DictReader
from pathlib import Path

import streamlit as st

from s8_runtime import MAX_CHARS, MODELS, analyze_comment, frozen_registry, new_model_pool


ROOT = Path(__file__).resolve().parent
DISPLAY = {"C6": "LinearSVC", "S5.3-A": "DistilBERT", "E7": "Hybrid Ensemble E7"}
MODEL_DETAILS = {
    "C6": "Calibrated C6 · Word and character TF-IDF",
    "S5.3-A": "S5.3-A · 128 tokens · Recommended on validation",
    "E7": "C6 + S5.3-C · Equal soft voting · 128-token DL input",
}
LABELS = {
    "toxic": "Toxic",
    "severe_toxic": "Severe toxic",
    "obscene": "Obscene",
    "threat": "Threat",
    "insult": "Insult",
    "identity_hate": "Identity hate",
}
EXAMPLES = {
    "Neutral": "Thanks for revising the article and adding a source.",
    "Insult": "You're an idiot. Stop wasting everyone's time.",
    "Threat": "I will hurt you if you come back here.",
}
COLORS = ["#7c9bb2", "#45c8a4", "#b3a0d5"]
METRICS = {
    "macro_f1": "Macro-F1",
    "micro_f1": "Micro-F1",
    "macro_ap": "Macro-AP",
    "macro_roc_auc": "Macro ROC-AUC",
    "minority_macro_f1": "Minority Macro-F1",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
}

st.set_page_config(page_title="ToxiGuard", layout="wide", initial_sidebar_state="auto")
st.html("""
<style>
.block-container { max-width: 80rem; padding-top: 3rem; padding-bottom: 3rem; }
.tg-title { margin-bottom: .35rem; }
.tg-subtitle { color: #76d9c0; font-size: 1.1rem; margin: 0 0 .48rem; font-weight: 600; }
.tg-detail { color: #aebdc1; margin-bottom: 1.15rem; max-width: 49rem; }
.tg-frozen { color: #aebdc1; font-size: .88rem; margin-bottom: .65rem; }
.tg-model { border-left: 3px solid #45c8a4; padding: .65rem .8rem;
    background: #192624; margin: .1rem 0 .8rem; border-radius: 0 .45rem .45rem 0; }
.tg-model strong { color: #e4f7f1; font-size: 1.02rem; }
.tg-model span { color: #a9c3be; font-size: .86rem; }
.tg-status { border-radius: .45rem; padding: .75rem .9rem; line-height: 1.35;
    background: #162923; color: #a0ead4; border: 1px solid #31584c; margin: .25rem 0 .6rem; }
.tg-status.tg-alert { color: #efb4ae; background: #2e2325; border-color: #684047; }
.tg-score-row { display: flex; align-items: baseline; justify-content: space-between; gap: .5rem;
    line-height: 1.35; }
.tg-score-row span:last-child { font-variant-numeric: tabular-nums; }
.tg-cutoff { color: #aebdc1; font-size: .8rem; margin: 0 0 .45rem; }
.tg-detected { color: #efb4ae; font-weight: 600; }
.tg-threshold { padding: .66rem 0; border-top: 1px solid #303a40;
    color: #c4cfce; font-size: .92rem; }
.tg-threshold span { color: #aebdc1; }
@media (max-width: 640px) {
  .block-container { padding: 3rem 1rem 2rem; }
}
</style>
""")


@st.cache_data(show_spinner=False)
def research_data():
    registry, manifest_hash = frozen_registry(ROOT)
    with (ROOT / "outputs/s7/metrics.csv").open(encoding="utf-8", newline="") as source:
        rows = {row["model"]: row for row in DictReader(source)}
    if any(rows[model]["manifest_sha256"] != manifest_hash for model in MODELS):
        raise ValueError("The test metrics do not match the frozen S7 manifest.")
    metrics = {model: {metric: float(rows[model][metric]) for metric in METRICS} for model in MODELS}
    return registry, metrics


@st.cache_data(show_spinner=False)
def performance_data():
    import pandas as pd

    s7 = ROOT / "outputs/s7"
    layers = pd.read_csv(s7 / "per_label_metrics.csv")
    validation = pd.read_csv(s7 / "validation_test_comparison.csv")
    intervals = pd.read_csv(s7 / "bootstrap_comparison.csv")
    benchmark = pd.read_csv(ROOT / "outputs/s6/refinement/inference_benchmark.csv")
    benchmark = benchmark.assign(model=benchmark["model"].replace({"ML": "C6"}))
    benchmark = benchmark.set_index("model").loc[list(MODELS)].reset_index()
    return layers, validation, intervals, benchmark


@st.cache_resource(show_spinner=False)
def shared_models():
    return new_model_pool()


def reset_result():
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_error", None)


def set_comment(text=""):
    st.session_state["comment"] = text
    reset_result()


def show_result_column(model, config):
    st.subheader("Analysis result")
    result = st.session_state.get("analysis")
    if result is None:
        st.markdown(
            '<p class="tg-frozen">Run an analysis to compare each score with its frozen threshold.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("**Decision thresholds**")
        for label, value in zip(config["labels"], config["deployment_thresholds"], strict=True):
            st.html(
                f'<div class="tg-score-row tg-threshold">{LABELS[label]}'
                f'<span>{value:.2%}</span></div>'
            )
        return

    detections = sum(entry["prediction"] for entry in result["labels"].values())
    status = "Potentially toxic content" if detections else "No toxicity detected"
    risk = "tg-alert" if detections else ""
    st.html(f'<div class="tg-status {risk}"><strong>{status}</strong><br>'
            f'{detections} of {len(result["labels"])} labels detected</div>')
    loading = f'{result["loading_ms"]:.1f} ms' if result["loading_ms"] else "Cached"
    st.caption(f'{DISPLAY[model]} · Inference {result["inference_ms"]:.1f} ms · Model loading {loading}')
    tokens, limit = result["token_count"], result["token_limit"]
    if tokens is not None and tokens > limit:
        suffix = " The LinearSVC component used the full comment." if model == "E7" else ""
        st.warning(f"The comment contains {tokens:,} tokens. DistilBERT processed up to {limit} "
                   f"tokens, including special tokens.{suffix}")
    for label, entry in result["labels"].items():
        score, detected, cutoff = entry["probability"], entry["prediction"], result["thresholds"][label]
        condition = '<span class="tg-detected">Detected</span>' if detected else "Not detected"
        st.html(f'<div class="tg-score-row"><strong>{LABELS[label]}</strong><span>{score:.1%}</span></div>')
        st.progress(float(score))
        st.html(f'<p class="tg-cutoff">Threshold {cutoff:.2%} · {condition}</p>')


def analyzer(registry, metrics):
    st.markdown('<h1 class="tg-title">ToxiGuard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="tg-subtitle">Intelligent Content Moderation</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="tg-detail">Analyze a comment across six toxicity labels. The models were developed primarily for English.</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Analyze a comment")
            model = st.selectbox("Model", MODELS, index=1, format_func=DISPLAY.get,
                                 key="model", on_change=reset_result)
            f1 = metrics[model]["macro_f1"]
            st.html(f'<div class="tg-model"><strong>Test Macro-F1 {f1:.4f}</strong><br>'
                    f'<span>{MODEL_DETAILS[model]}</span></div>')
            with st.form("comment_form", border=False):
                comment = st.text_area(
                    "Comment", key="comment", height=175, max_chars=MAX_CHARS,
                    placeholder="Paste or write a comment…",
                    help="The model was developed primarily for English comments.",
                )
                submit, clear = st.columns([3, 1])
                with submit:
                    submitted = st.form_submit_button("Analyze Comment", type="primary", width="stretch")
                with clear:
                    st.form_submit_button("Clear", on_click=set_comment, width="stretch")
            if submitted:
                reset_result()
                try:
                    with st.spinner("Analyzing comment…"):
                        st.session_state["analysis"] = analyze_comment(
                            comment, registry[model], ROOT, shared_models(),
                        )
                except (ValueError, TypeError) as error:
                    st.session_state["analysis_error"] = str(error)
                except (OSError, RuntimeError, ImportError, EOFError, KeyError) as error:
                    st.session_state["analysis_error"] = (
                        f"Analysis unavailable. Check the installed dependencies and model files. {error}"
                    )
            if st.session_state.get("analysis_error"):
                st.error(st.session_state["analysis_error"])
            st.caption("Try an example")
            for column, (name, text) in zip(st.columns(3), EXAMPLES.items(), strict=True):
                column.button(name, key=f"example_{name}", on_click=set_comment, args=(text,), width="stretch")
    with right:
        with st.container(border=True):
            show_result_column(model, registry[model])


def horizontal_bars(frame, item, series, value, order, colors, *, height, title):
    import altair as alt

    return (
        alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")),
            y=alt.Y(f"{item}:N", sort=order, title=None),
            yOffset=alt.YOffset(f"{series}:N", sort=list(colors)),
            color=alt.Color(f"{series}:N", sort=list(colors), title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=list(colors), range=list(colors.values()))),
            tooltip=[alt.Tooltip(f"{item}:N"), alt.Tooltip(f"{series}:N"),
                     alt.Tooltip(f"{value}:Q", format=".4f")],
        ).properties(height=height)
    )


def performance(metrics, layers, validation, intervals, benchmark):
    import altair as alt
    import pandas as pd

    metrics = pd.DataFrame.from_dict(metrics, orient="index")
    st.title("Model Performance")
    st.markdown('<p class="tg-detail">Frozen S7 evaluation on the internal Jigsaw test split.</p>',
                unsafe_allow_html=True)
    for column, key in zip(st.columns(3), MODELS, strict=True):
        column.metric(DISPLAY[key], f'{metrics.at[key, "macro_f1"]:.4f}',
                      help="Macro-F1 on the held-out test split.", border=True)

    metric_frame = (
        metrics.rename(index=DISPLAY).rename(columns=METRICS)[list(METRICS.values())]
        .rename_axis("Model").reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    )
    palette = dict(zip(DISPLAY.values(), COLORS, strict=True))
    st.subheader("Test metrics")
    st.altair_chart(horizontal_bars(metric_frame, "Metric", "Model", "Score", list(METRICS.values()), palette,
                                    height=300, title="Score"), width="stretch")

    label_chart, split_chart = st.columns([1, 1], gap="large")
    with label_chart:
        st.subheader("F1 by label")
        label_data = layers.assign(Model=layers["model"].map(DISPLAY), Label=layers["label"].map(LABELS))
        st.altair_chart(horizontal_bars(label_data, "Label", "Model", "f1", list(LABELS.values()), palette,
                                        height=275, title="Test F1"), width="stretch")
    with split_chart:
        st.subheader("Validation and test")
        splits = {"validation_cross_fitted_macro_f1": "Validation cross-fitted",
                  "validation_full_tuned_macro_f1": "Validation full-tuned", "test_macro_f1": "Held-out test"}
        short_names = {**DISPLAY, "E7": "E7"}
        values = validation.assign(Model=validation["model"].map(short_names)).rename(columns=splits)
        values = values.melt(id_vars="Model", value_vars=list(splits.values()), var_name="Split", value_name="Score")
        split_palette = dict(zip(splits.values(), ["#7c9bb2", "#b3a0d5", "#45c8a4"], strict=True))
        st.altair_chart(horizontal_bars(values, "Model", "Split", "Score", list(short_names.values()), split_palette,
                                        height=220, title="Macro-F1"), width="stretch")
        st.caption("Validation folds use their own thresholds. Test uses the frozen full-validation thresholds.")

    st.subheader("Paired bootstrap intervals")
    deltas = intervals.loc[intervals["metric"].eq("macro_f1")].copy()
    deltas["Comparison"] = deltas["candidate"].map(short_names) + " vs " + deltas["reference"].map(short_names)
    deltas[["low", "high", "difference"]] = 100 * deltas[["ci95_low", "ci95_high", "absolute_difference"]].to_numpy()
    y = alt.Y("Comparison:N", sort=deltas["Comparison"].tolist(), title=None, axis=alt.Axis(labelLimit=170))
    intervals_chart = alt.Chart(deltas).mark_rule(strokeWidth=2, color="#71c8b4").encode(
        x=alt.X("low:Q", title="Macro-F1 difference (percentage points)", axis=alt.Axis(tickCount=6)),
        x2="high:Q", y=y,
    )
    points = alt.Chart(deltas).mark_point(filled=True, size=65, color="#71c8b4").encode(
        x="difference:Q", y=y, tooltip=["Comparison", alt.Tooltip("difference:Q", format=".2f"),
                                      alt.Tooltip("low:Q", format=".2f"), alt.Tooltip("high:Q", format=".2f")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(strokeDash=[4, 4], color="#829194").encode(x="zero:Q")
    st.altair_chart((zero + intervals_chart + points).properties(height=155), width="stretch")
    primary = deltas.loc[deltas["comparison_primary"]].iloc[0]
    st.caption(
        f'E7 led on test Macro-F1. Its advantage over DistilBERT was {primary["difference"]:+.2f} percentage points '
        f'(95% interval {primary["low"]:+.2f} to {primary["high"]:+.2f}). '
        "The interval includes zero. DistilBERT remains the validation-selected default."
    )

    st.subheader("Local CPU benchmark")
    columns = {"model": "Model", "median_ms": "Warm median (ms)", "p95_ms": "Warm P95 (ms)",
               "cold_start_total_ms": "Cold start (ms)", "artifact_mib": "Model size (MiB)"}
    timing = benchmark.rename(columns=columns)[list(columns.values())].copy()
    timing["Model"] = timing["Model"].map(DISPLAY)
    st.dataframe(timing, hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(name, format="%.1f")
                                for name in timing.columns if name != "Model"})
    st.caption("Stored benchmark from 160 comments, 2 CPU threads and batch size 1. "
               "The Analyzer measures each live request separately.")


def about():
    st.title("About ToxiGuard")
    st.markdown('<p class="tg-detail">A research interface for the Jigsaw Toxic Comment Classification project.</p>',
                unsafe_allow_html=True)
    overview, method = st.columns([1, 1], gap="large")
    with overview:
        st.subheader("Dataset and task")
        st.write("Jigsaw contains labeled Wikipedia comments. Each comment can have zero, one or several positive labels. "
                 "The Analyzer applies one frozen decision threshold per label.")
        st.subheader("Labels")
        definitions = {
            "Toxic": "Rude, hostile or disruptive language.",
            "Severe toxic": "Especially abusive or hostile language.",
            "Obscene": "Vulgar or explicitly offensive language.",
            "Threat": "An expression of intent to harm.",
            "Insult": "A personal attack or belittling remark.",
            "Identity hate": "Hostility aimed at someone’s group identity.",
        }
        for label, definition in definitions.items():
            st.markdown(f"**{label}** · {definition}")
    with method:
        st.subheader("Models")
        st.write("LinearSVC uses word and character TF-IDF with one classifier per label and sigmoid calibration. "
                 "DistilBERT predicts six scores from up to 128 tokens.")
        st.write("Hybrid Ensemble E7 averages C6 and S5.3-C scores with equal weights.")
        st.latex(r"p_i = 0.5p_{mathrm{ML},i} + 0.5p_{mathrm{DL},i}")
        st.write("E7 compares each blended score to that label’s frozen threshold.")
        st.subheader("Evaluation")
        st.write("S1–S4 studied baselines, imbalance, text features and thresholds. S5 compared DistilBERT configurations. "
                 "S6 tested ensembles and selected decision rules on validation. S7 evaluated the frozen models on 15,928 held-out comments.")
    st.divider()
    st.subheader("Limitations")
    st.write("The models were developed primarily for English comments. Sarcasm, cultural context and other languages "
             "can reduce reliability. Both false positives and false negatives are possible. "
             "Use the scores to support human moderation decisions.")


with st.sidebar:
    st.markdown("### ToxiGuard")
    page = st.radio("Navigation", ("Analyzer", "Model Performance", "About"), key="page", label_visibility="collapsed")
    st.divider()
    st.caption("Jigsaw toxicity classification")

if page == "About":
    about()
else:
    try:
        registry, metrics = research_data()
        if page == "Model Performance":
            details = performance_data()
    except (ValueError, TypeError, OSError, KeyError) as error:
        st.error(f"Frozen research files are unavailable or invalid. {error}")
        st.stop()

    if page == "Analyzer":
        analyzer(registry, metrics)
    else:
        performance(metrics, *details)
