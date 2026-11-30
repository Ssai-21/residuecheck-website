"""ResidueCheck — which food samples should go to the lab first?

Gradio app for Hugging Face Spaces. It loads the pipeline exported by the course notebook
(model/residuecheck_model.joblib) and the scores in model/model_info.json.
Nothing the user enters is saved: there is no flagging, no database and no logging of inputs.
"""
import json
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(HERE, "model", "residuecheck_model.joblib"))
with open(os.path.join(HERE, "model", "model_info.json")) as f:
    INFO = json.load(f)

CH = INFO["choices"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
NOT_RECORDED = "Not recorded"
YEARS = [2022, 2023, 2024, 2025, 2026]
LOW, HIGH = 0.30, 0.70          # risk bands, same cut-offs as the notebook's error analysis
BANDS = INFO.get("risk_bands_test", {})
T = INFO["test"]


def band_stats(name):
    for k, v in BANDS.items():
        if k.lower().startswith(name):
            return v
    return None


# ------------------------------------------------------------------ explanation
# Why did the model give this percentage? A random forest averages 200 decision trees. In each tree the sample
# follows a path of yes/no questions from the root to a leaf, and every question moves the tree's estimate up
# or down. We credit each move to the input the question was about, then average over the trees. The result
# adds up exactly:  starting point + sum of all input contributions = the predicted percentage.
PRE, FOREST = MODEL[:-1], MODEL[-1]
POS = list(FOREST.classes_).index(1)                      # column of the "residue" class
_out_names = PRE.get_feature_names_out()
# map every model column (e.g. "cat__commodity_Peaches", "num__month") back to the form input it came from;
# longest name first so "commodity_type_..." is not mistaken for "commodity"
_by_len = sorted(INFO["features"], key=len, reverse=True)
COL_TO_INPUT = np.array([next(f for f in _by_len if n.split("__", 1)[1].startswith(f)) for n in _out_names])
# each tree's class shares per node (normalised, so they are probabilities like predict_proba uses)
_TREE_P = [t.tree_.value[:, 0, :] / t.tree_.value[:, 0, :].sum(axis=1, keepdims=True) for t in FOREST.estimators_]

INPUT_LABELS = {"commodity": "Commodity", "commodity_type": "Product type", "claim": "Label claim",
                "origin": "Origin", "country": "Country", "state": "State", "facility_type": "Collected at",
                "month": "Month", "year": "Year"}


def explain(row):
    """Return (starting point, {input name: contribution}) for one sample; both are probabilities."""
    X = PRE.transform(row)
    base, by_col = 0.0, np.zeros(X.shape[1])
    for tree, p in zip(FOREST.estimators_, _TREE_P):
        path = tree.decision_path(X).indices                    # node ids from the root to the leaf
        base += p[path[0], POS]
        for parent, child in zip(path[:-1], path[1:]):
            by_col[tree.tree_.feature[parent]] += p[child, POS] - p[parent, POS]
    n = len(FOREST.estimators_)
    contrib = {f: float(by_col[COL_TO_INPUT == f].sum() / n) for f in INFO["features"]}
    return base / n, contrib


def explain_html(row, shown, p):
    base, contrib = explain(row)
    items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    biggest = max(abs(v) for _, v in items) or 1
    lines = []
    for f, v in items:
        pts = v * 100
        if abs(pts) < 0.5:
            continue
        direction = "up" if v > 0 else "down"
        width = abs(v) / biggest * 100
        lines.append(
            f"<li class='why-row {direction}'><span class='why-name'>{INPUT_LABELS[f]}: <b>{shown[f]}</b></span>"
            f"<span class='why-bar'><span style='width:{width:.0f}%'></span></span>"
            f"<span class='why-val'>{'+' if v > 0 else '−'}{abs(pts):.0f} pts</span></li>")
    small = sum(1 for _, v in items if abs(v * 100) < 0.5)

    top_f, top_v = items[0]
    com = shown["commodity"]
    com_rate = INFO["commodity_rates"].get(com)
    facts = []
    if com_rate is not None:
        facts.append(f"In the 2022–24 USDA data, <b>{com_rate:.0%}</b> of {com} samples had detectable residue "
                     f"(all foods: {INFO['overall_residue_rate']:.0%}).")
    summary = (f"The input that moved this estimate most is <b>{INPUT_LABELS[top_f].lower()}</b> "
               f"({shown[top_f]}), which pushed it {'up' if top_v > 0 else 'down'} by "
               f"{abs(top_v) * 100:.0f} percentage points.")
    return f"""
    <div class='why'>
      <div class='why-title'>Why {p:.0%}?</div>
      <p class='why-lead'>{summary} {' '.join(facts)}</p>
      <ol class='why-list'>
        <li class='why-row start'><span class='why-name'>Starting point (before looking at any input)</span>
            <span class='why-bar'></span><span class='why-val'>{base:.0%}</span></li>
        {''.join(lines)}
        <li class='why-row total'><span class='why-name'>Estimate for this sample</span>
            <span class='why-bar'></span><span class='why-val'>{p:.0%}</span></li>
      </ol>
      <p class='why-note'>How to read this: the model is 200 decision trees. Each tree asks yes/no questions about
      the inputs; we add up how much each input's questions raised (+) or lowered (−) the estimate.
      {f'{small} input(s) changed it by less than 1 point and are not listed. ' if small else ''}Each row is
      rounded, so the rows may not add up to the total exactly. The starting point
      is 50% because the model was trained to give both outcomes equal weight. These are the model's reasons,
      not proof of cause: they show which patterns in past USDA samples this estimate is based on.</p>
    </div>"""


# ------------------------------------------------------------------ prediction
def predict(commodity, commodity_type, claim, origin, country, state, facility, month_name, year):
    missing = [lbl for lbl, v in [("commodity", commodity), ("product type", commodity_type), ("label claim", claim),
                                  ("origin", origin), ("state", state), ("facility type", facility),
                                  ("month", month_name), ("year", year)] if v in (None, "")]
    if missing:
        msg = "<div class='card warn'><b>Please fill in:</b> " + ", ".join(missing) + "</div>"
        return msg, "", None, ""

    notes = []
    year = int(year)
    # domestic samples are always USA in the data; fix contradictory input instead of crashing
    if origin == "Domestic":
        if country not in (None, "", "USA", NOT_RECORDED):
            notes.append(f"Origin is <i>Domestic</i>, so country was set to USA (you chose {country}).")
        country_val = "USA"
    else:
        if country == "USA":
            notes.append("Country USA with a non-domestic origin is unusual; treated as <i>not recorded</i>.")
            country_val = np.nan
        else:
            country_val = np.nan if country in (None, "", NOT_RECORDED) else country

    if commodity_type not in INFO["commodity_types_seen"].get(commodity, []):
        seen = ", ".join(INFO["commodity_types_seen"].get(commodity, []))
        notes.append(f"<b>{commodity}</b> was never sampled as <i>{commodity_type}</i> in 2022–24 (seen: {seen}). "
                     "Treat the result with extra care.")
    n_com = INFO["commodity_counts"].get(commodity, 0)
    if n_com < 100:
        notes.append(f"Only {n_com} training samples of {commodity}; the estimate is less reliable.")
    if year > max(INFO["years_trained"]):
        notes.append(f"The model was trained on {INFO['years_trained'][0]}–{INFO['years_trained'][-1]}; "
                     f"{year} is treated like the latest year.")

    row = pd.DataFrame([{
        "commodity": commodity, "commodity_type": commodity_type, "claim": claim, "origin": origin,
        "country": country_val, "state": state, "facility_type": facility,
        "month": MONTHS.index(month_name) + 1, "year": year,
    }])[INFO["features"]]
    p = float(MODEL.predict_proba(row)[0, 1])

    if p >= HIGH:
        band, cls, action = "High", "high", "Send to the lab first"
    elif p >= LOW:
        band, cls, action = "Medium", "medium", "Test if lab capacity allows — the model is unsure"
    else:
        band, cls, action = "Low", "low", "Lower priority — keep in routine random sampling"
    bs = band_stats(band.lower())
    hist = (f"In our held-out test data, <b>{bs['actual_residue_rate']:.0%}</b> of samples in the {band.lower()} band "
            f"actually had residue ({bs['rows']:,} samples).") if bs else ""

    card = f"""
    <div class='card {cls}'>
      <div class='band'>{band} risk</div>
      <div class='prob'>{p:.0%}</div>
      <div class='sub'>estimated chance that this sample has detectable pesticide residue</div>
      <div class='action'>➜ {action}</div>
      <div class='hist'>{hist}</div>
    </div>"""
    note_html = ("<div class='card warn'><b>Check your inputs</b><ul>" + "".join(f"<li>{n}</li>" for n in notes)
                 + "</ul></div>") if notes else ""
    # values as the user should read them in the explanation
    shown = {"commodity": commodity, "commodity_type": commodity_type, "claim": claim, "origin": origin,
             "country": NOT_RECORDED if pd.isna(country_val) else country_val, "state": state,
             "facility_type": facility, "month": month_name, "year": year}
    return card, explain_html(row, shown, p), chart(p, commodity), note_html


def chart(p, commodity):
    com_rate = INFO["commodity_rates"].get(commodity, np.nan)
    overall = INFO["overall_residue_rate"]
    labels = ["This sample\n(model)", f"All {commodity}\n(2022–24 average)", "All samples\n(2022–24 average)"]
    vals = [p, com_rate, overall]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=110, facecolor="white")
    ax.set_facecolor("white")
    ax.tick_params(colors="#1c2a3a")
    ax.axvspan(0, LOW, color="#e8f5e9"); ax.axvspan(LOW, HIGH, color="#fff8e1"); ax.axvspan(HIGH, 1, color="#fdecea")
    for x, t in [(LOW / 2, "low"), ((LOW + HIGH) / 2, "medium"), ((HIGH + 1) / 2, "high")]:
        ax.text(x, 2.62, t, ha="center", va="bottom", fontsize=8, color="#4a5868")
    colors = ["#1f3b5c", "#7a9cc6", "#b9c7d8"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(min(v + 0.02, 0.9), b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=10,
                fontweight="bold", color="#1c2a3a")
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 2.9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("chance of detectable residue", color="#1c2a3a")
    ax.set_title("How this sample compares", fontsize=11, loc="left", color="#1c2a3a")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def update_types(commodity, current):
    types = INFO["commodity_types_seen"].get(commodity, CH["commodity_type"])
    keep = current if current in types else (types[0] if types else None)
    return gr.update(choices=types, value=keep)


def update_country(origin, current):
    if origin == "Domestic":
        return gr.update(value="USA", interactive=True)
    keep = current if current not in (None, "", "USA") else NOT_RECORDED
    return gr.update(value=keep, interactive=True)


# ------------------------------------------------------------------ text blocks
about_md = f"""
### About the model
* **Model:** {INFO['model']} inside a scikit-learn Pipeline (imputation + one-hot encoding), tuned with GridSearchCV (5-fold).
  Best settings: `{INFO['best_params']}`.
* **Trained on** {INFO['train_rows']:,} USDA samples (2022–2024); **tested once** on {INFO['test_rows']:,} held-out samples.

| Test-set score | Value |
|---|---|
| **Macro-F1 (main metric)** | **{T['macro_f1']:.3f}** |
| Dummy baseline macro-F1 | {T['dummy_macro_f1']:.3f} |
| Improvement over baseline | {T['vs_dummy']:+.0%} |
| Accuracy | {T['accuracy']:.3f} |
| Residue samples caught (recall) | {T['recall_residue']:.1%} |
| Clean samples correctly cleared | {T['recall_clean']:.1%} |

**Success criterion** ({INFO['success_criterion']}): **{'met' if INFO['criterion_met'] else 'not met'}**.

**Fairness:** false-positive rate on clean samples — domestic {INFO['fairness_test']['domestic_fpr']:.3f},
imported {INFO['fairness_test']['imported_fpr']:.3f} (gap {INFO['fairness_test']['gap']:.3f}, target ≤ 0.05).

**What drives the prediction most:** {', '.join(f.replace('_', ' ') for f in INFO['top_features'])}.
"""

limits_md = f"""
### Data source and limits
* **Data:** {INFO['data_source']} — <{INFO['data_url']}>. Each row is one food sample; no personal data.
* **Target:** *any* pesticide detected above 0 — **not** a legal violation. Most detections are below the legal limits.
* **Do not trust the model for:** products USDA did not sample in 2022–24 (in a 2024 check, accuracy fell to macro-F1 ≈ 0.65
  for new commodities); products whose residue rate is close to 50 % (e.g. watermelon, some baby foods); and any *medium*
  result, where about 1 in 3 predictions is wrong.
* The tool helps decide **which samples to test first**. It does not replace the lab test.
* **Privacy:** this site does not save anything you type — no accounts, no logging, no database.
"""

# The app is designed for a light surface. Gradio otherwise follows the OS dark-mode setting, which turned
# the text of the pale result cards near-white (unreadable). Every card below sets its own ink colour too,
# so it stays legible even if dark mode ever slips through.
CSS = """
:root, body, .gradio-container { color-scheme: light; }
.gradio-container { width: 100% !important; max-width: 1180px !important; margin: 0 auto; }

#title h1 { margin-bottom: 4px; color: #14263b; letter-spacing: -0.01em; }
#title p { color: #3b4a5c; max-width: 70ch; }

.card { border-radius: 12px; padding: 18px 20px; margin: 4px 0; border: 1px solid #cfd8e3;
        background: #f6f8fb; color: #1c2a3a; line-height: 1.5; }
.card * { color: inherit; }
.card.high   { background: #fdecea; border-color: #e0a19c; color: #5c1410; }
.card.medium { background: #fff5d6; border-color: #e3bf5a; color: #4a3500; }
.card.low    { background: #e7f4e8; border-color: #8cc690; color: #123b17; }
.card.warn   { background: #fff9e0; border-color: #e0c85a; color: #443700; font-size: .92em; }
.card.warn ul { margin: 6px 0 0; padding-left: 1.2em; }
.card.warn li + li { margin-top: 4px; }

.band { font-size: .95em; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.prob { font-size: 3.2em; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em; margin-top: 2px; }
.sub  { opacity: .82; }
.action { margin-top: 12px; font-size: 1.15em; font-weight: 700; }
.hist { margin-top: 8px; font-size: .92em; opacity: .85; }

.card.high, .card.medium, .card.low { animation: card-in 200ms cubic-bezier(.22, 1, .36, 1); }
@keyframes card-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .card.high, .card.medium, .card.low { animation: none; } }

#footer { color: #5a6878; }

.why { border: 1px solid #cfd8e3; border-radius: 12px; padding: 16px 20px; background: #ffffff; color: #1c2a3a; }
.why * { color: inherit; }
.why-title { font-weight: 700; font-size: 1.1em; margin-bottom: 4px; }
.why-lead { margin: 0 0 12px; line-height: 1.5; max-width: 70ch; }
.why-list { list-style: none; margin: 0; padding: 0; }
.why-row { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(60px, 1fr) 4.5em; gap: 10px;
           align-items: center; padding: 6px 0; border-top: 1px solid #e6ebf1; }
.why-row.start, .why-row.total { font-weight: 700; }
.why-row.total { border-top: 2px solid #1c2a3a; }
.why-name { overflow-wrap: anywhere; }
.why-bar span { display: block; height: 10px; border-radius: 5px; }
.why-row.up .why-bar span   { background: #c0392b; }
.why-row.down .why-bar span { background: #2e7d32; }
.why-row.up .why-val   { color: #9b2c20; }
.why-row.down .why-val { color: #1f6b25; }
.why-val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.why-note { margin: 12px 0 0; font-size: .86em; color: #4a5868; line-height: 1.5; max-width: 75ch; }
@media (max-width: 520px) { .why-row { grid-template-columns: 1fr 4.5em; } .why-bar { display: none; } }
"""

# Strip Gradio's `dark` class (added when the OS/browser prefers dark) and keep it off if Gradio re-adds it.
FORCE_LIGHT_JS = """
() => {
  const strip = () => {
    for (const el of [document.documentElement, document.body, document.querySelector('gradio-app')]) {
      if (el && el.classList.contains('dark')) el.classList.remove('dark');
    }
  };
  strip();
  for (const el of [document.documentElement, document.body, document.querySelector('gradio-app')]) {
    if (el) new MutationObserver(strip).observe(el, { attributes: true, attributeFilter: ['class'] });
  }
}
"""

INK = "#1f3b5c"  # same navy as the "This sample" bar in the chart
THEME = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    font=["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
).set(
    body_background_fill="#ffffff",
    body_text_color="#1c2a3a",
    button_primary_background_fill=INK,
    button_primary_background_fill_hover="#2c5280",
    button_primary_text_color="#ffffff",
)

# ------------------------------------------------------------------ layout
with gr.Blocks(title="ResidueCheck") as demo:
    gr.Markdown("# 🧪 ResidueCheck\n**Which food samples should go to the lab first?** "
                "Enter what you know about a sample *before* testing; the model estimates the chance of pesticide residue.",
                elem_id="title")
    with gr.Row():
        with gr.Column(scale=5):
            commodity = gr.Dropdown(CH["commodity"], label="Commodity", value=None)
            # allow_custom_value: when the commodity changes, the old product type (e.g. "Fresh") is briefly not
            # in the new list (e.g. ["Puree"]); without this Gradio rejects it before update_types can replace it.
            commodity_type = gr.Dropdown(CH["commodity_type"], label="Product type", value=None,
                                         allow_custom_value=True)
            claim = gr.Radio(CH["claim"], label="Label claim", value="No claim")
            origin = gr.Radio(["Domestic", "Imported", "Unknown"], label="Origin", value="Domestic")
            country = gr.Dropdown([NOT_RECORDED] + [c for c in CH["country"] if c != "USA"] + ["USA"],
                                  label="Country of origin", value="USA", interactive=True)
            with gr.Row():
                state = gr.Dropdown(CH["state"], label="State where collected (code)", value="CA")
                facility = gr.Dropdown(CH["facility_type"], label="Collected at", value="Distribution center")
            with gr.Row():
                month = gr.Dropdown(MONTHS, label="Month collected", value="March")
                year = gr.Dropdown(YEARS, label="Year", value=2024)
            btn = gr.Button("Check residue risk", variant="primary")
        with gr.Column(scale=6):
            result = gr.HTML("<div class='card'>Fill in the sample details and press <b>Check residue risk</b>.</div>")
            why = gr.HTML()
            plot = gr.Plot(label="Comparison", show_label=False)
            notes = gr.HTML()

    gr.Examples(
        label="Try an example sample",
        examples=[
            ["Peaches", "Fresh", "No claim", "Domestic", "USA", "CA", "Distribution center", "July", 2022],
            ["Watermelon", "Fresh", "No claim", "Imported", "Mexico", "TX", "Distribution center", "April", 2023],
            ["Avocado", "Fresh", "Organic", "Imported", "Mexico", "CA", "Distribution center", "May", 2024],
        ],
        inputs=[commodity, commodity_type, claim, origin, country, state, facility, month, year],
    )
    with gr.Accordion("About the model (test scores)", open=False):
        gr.Markdown(about_md)
    with gr.Accordion("Data source and limits", open=False):
        gr.Markdown(limits_md)
    gr.Markdown("<small>ICT336 Machine Learning · Rangsit International College · Group Cloud · "
                "This site does not store what you type.</small>", elem_id="footer")

    commodity.change(update_types, [commodity, commodity_type], commodity_type)
    origin.input(update_country, [origin, country], country)
    btn.click(predict, [commodity, commodity_type, claim, origin, country, state, facility, month, year],
              [result, why, plot, notes])

if __name__ == "__main__":
    # Render (and Hugging Face) tell the app which port to use through $PORT; 0.0.0.0 makes it reachable from
    # outside the container. Locally this still opens on http://localhost:7860.
    demo.launch(css=CSS, theme=THEME, js=FORCE_LIGHT_JS,
                server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
