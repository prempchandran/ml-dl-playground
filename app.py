"""
ML & Deep Learning Playground: every Streamlit input widget, used as a real control
on a machine-learning or deep-learning algorithm.

Run with:   streamlit run app.py
Built for:  Streamlit 1.67+, scikit-learn, matplotlib, scipy.

Turn on "Guide mode" in the sidebar to see, under each widget, what the widget does,
what it controls in the algorithm, an everyday analogy, and the code.
"""

import datetime as dt
import io
import json
import zlib

import altair as alt
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from PIL import Image
from scipy import signal
from scipy.io import wavfile
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_sample_image, make_blobs, make_circles, make_classification, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
st.set_page_config(page_title="ML & DL Playground", page_icon="🧠", layout="wide")

P = {"persist_state": "page"}  # keep widget values while a chapter is hidden

CHAPTERS = [
    ("🧠", "Welcome"),
    ("📈", "Linear regression"),
    ("🌳", "k-NN, trees & forests"),
    ("⚔️", "Support vector machines"),
    ("🫧", "Clustering"),
    ("🕸️", "Neural networks"),
    ("🖼️", "Convolution (CNNs)"),
    ("🎙️", "Audio & spectrograms"),
    ("⏱️", "Time-series forecasting"),
    ("🔦", "Attention (Transformers)"),
    ("🧪", "Experiment log"),
]

WIDGET_MAP = {
    "Sidebar (every chapter)": "st.toggle, st.selectbox, st.number_input, st.slider, st.button",
    "Welcome": "st.pagination, st.page_link",
    "Linear regression": "st.multiselect, st.radio, st.select_slider, st.checkbox",
    "k-NN, trees & forests": "st.segmented_control, st.number_input, st.color_picker, st.dataframe (selectable)",
    "Support vector machines": "st.selectbox, st.select_slider (C and gamma)",
    "Clustering": "st.radio, st.slider, st.altair_chart (selectable)",
    "Neural networks": "st.data_editor (layer builder), st.select_slider, st.button + progress",
    "Convolution (CNNs)": "st.file_uploader, st.camera_input, st.pills, st.data_editor (kernel)",
    "Audio & spectrograms": "st.audio_input, st.select_slider",
    "Time-series forecasting": "st.date_input, st.time_input, st.datetime_input",
    "Attention (Transformers)": "st.chat_input, st.text_input (live), st.slider",
    "Experiment log": "st.form + st.form_submit_button, st.text_area, st.feedback, st.download_button, st.menu_button, st.link_button",
}

# --------------------------------------------------------------------------------------
# The walkthrough: one entry per widget, explained in its ML context
# --------------------------------------------------------------------------------------
GUIDES = {
    "st.toggle": dict(
        what="An on/off switch. Returns True or False.",
        ml="Turns these guide panels on and off for the whole app.",
        analogy="A light switch: it's a setting, not a choice you submit.",
        code='st.toggle("Guide mode", value=True, key="guide_on")',
    ),
    "st.selectbox": dict(
        what="A drop-down where you pick exactly one option.",
        ml="Picks the dataset shape. Each shape tests models differently: a straight line can split 'Linear' data but not 'Circles'.",
        analogy="Choosing which obstacle course your athletes will run.",
        code='ds = st.selectbox("Dataset", ["Moons", "Circles", "Linear", "XOR"], key="dataset")',
    ),
    "st.number_input": dict(
        what="A number box with + and − buttons, with optional min, max and step.",
        ml="Sets the number of training samples. More data usually means smoother, more reliable decision boundaries.",
        analogy="The quantity stepper in a shopping cart.",
        code='n = st.number_input("Samples", 50, 2000, 300, step=50, key="n_samples")',
    ),
    "st.slider": dict(
        what="Drag a handle to choose a number in a range.",
        ml="Sets the noise level. Noisy data is where overfitting shows up: a model that bends to every noisy point won't generalise.",
        analogy="Turning up the static on a radio and seeing whether you can still hear the song.",
        code='noise = st.slider("Noise", 0.0, 0.5, 0.2, 0.05, key="noise")',
    ),
    "st.button": dict(
        what="A clickable button. Returns True only on the one rerun the click causes.",
        ml="Draws a fresh random sample of the data (a new random seed). If a model's score changes a lot between samples, it has high variance.",
        analogy="Re-shuffling a deck of cards and dealing again.",
        code='if st.button("🎲 New random sample"):\n    st.session_state.seed += 1',
    ),
    "st.pagination": dict(
        what="Numbered page buttons that return the current page (starting at 1).",
        ml="Moves between algorithm chapters. The page is kept in the URL, so you can share a link to a chapter.",
        analogy="The chapter tabs in a textbook.",
        code='chapter = st.pagination(11, key="chapter", bind="query-params")',
    ),
    "st.page_link": dict(
        what="A link to another page of your app, or to an external URL.",
        ml="Links to the scikit-learn user guide for further reading.",
        analogy="A 'further reading' note at the end of a chapter.",
        code='st.page_link("https://scikit-learn.org/stable/user_guide.html", label="scikit-learn guide")',
    ),
    "st.multiselect": dict(
        what="A searchable drop-down where you can pick several options. Returns a list.",
        ml="Chooses the basis functions (features) the linear model can use. Linear regression is only 'linear' in its weights: adding x², sin(x) and so on lets it fit curves.",
        analogy="Picking which tools go into your toolbox before a job.",
        code='feats = st.multiselect("Features", ["x", "x²", "x³", "sin(x)", "cos(x)"], default=["x"], key="basis")',
    ),
    "st.radio": dict(
        what="All options visible; exactly one is selected.",
        ml="Chooses the regularisation: none, Ridge (L2: shrinks all weights) or Lasso (L1: pushes some weights to exactly zero).",
        analogy="A car's gear selector: one mode at a time.",
        code='reg = st.radio("Regularisation", ["None", "Ridge (L2)", "Lasso (L1)"], horizontal=True, key="reg")',
    ),
    "st.select_slider": dict(
        what="A slider over a list of labelled options rather than a continuous range.",
        ml="Picks hyperparameters that live on a log scale (0.001, 0.01, 0.1, 1, 10…). A normal slider would bunch all the small values together.",
        analogy="The f-stop ring on a camera lens: each click doubles or halves the light.",
        code='alpha = st.select_slider("Strength α", [0.001, 0.01, 0.1, 1, 10, 100], value=1, key="alpha")',
    ),
    "st.checkbox": dict(
        what="A single tick box. Returns True or False.",
        ml="Shows the residuals: the vertical gaps between each point and the fitted curve, which are what least squares minimises.",
        analogy="Ticking 'show working' on a maths test.",
        code='show_res = st.checkbox("Show residuals", key="show_res")',
    ),
    "st.segmented_control": dict(
        what="A row of joined buttons; single or multi select.",
        ml="Switches between three classifiers that all learn from the same data in very different ways.",
        analogy="The Map / Satellite / Terrain switcher in a maps app.",
        code='algo = st.segmented_control("Algorithm", ["k-NN", "Decision tree", "Random forest"], default="k-NN", key="clf_algo")',
    ),
    "st.color_picker": dict(
        what="A colour swatch that returns a hex string.",
        ml="Sets the class colours in the decision-boundary plot, which makes the boundary easy to see.",
        analogy="Choosing highlighter colours before marking up a map.",
        code='c0 = st.color_picker("Class 0", "#4C78A8", key="c0")',
    ),
    "st.dataframe (selectable)": dict(
        what="With on_select='rerun', clicking rows in a dataframe becomes an input.",
        ml="Click a test point to see which neighbours or which tree path decided its class. You're asking the model to explain one prediction.",
        analogy="Clicking a transaction on a bank statement to see its details.",
        code='ev = st.dataframe(df, on_select="rerun", selection_mode="single-row", key="pt_pick")',
    ),
    "st.altair_chart (selectable)": dict(
        what="With a selection parameter and on_select='rerun', dragging a box on a chart returns the selected range.",
        ml="Drag a box around a group of points to inspect what the clustering algorithm decided for them.",
        analogy="Lassoing a group of icons on your desktop.",
        code='brush = alt.selection_interval(name="brush", encodings=["x", "y"])\nev = st.altair_chart(chart.add_params(brush), on_select="rerun", key="clus_sel")',
    ),
    "st.data_editor": dict(
        what="An editable spreadsheet-style table that returns the edited DataFrame.",
        ml="Here it's a network architect's sketchpad: each row is a hidden layer (neurons, activation). Add or delete rows to change depth.",
        analogy="Stacking Lego bricks: each row is one more layer on the tower.",
        code='layers = st.data_editor(df, num_rows="dynamic", column_config={"Activation": st.column_config.SelectboxColumn(...)})',
    ),
    "st.data_editor (kernel)": dict(
        what="The same editable table, used here as a 3×3 grid of numbers.",
        ml="This is a convolution kernel, the thing a CNN learns. Edit the numbers and watch which patterns light up in the feature map.",
        analogy="A stencil you slide across a picture: wherever the picture matches the stencil, the output glows.",
        code='kernel = st.data_editor(pd.DataFrame(K), key="kernel").to_numpy()',
    ),
    "st.file_uploader": dict(
        what="Drag-and-drop or browse to upload a file. Returns an UploadedFile.",
        ml="Supplies your own image as the CNN's input.",
        analogy="Handing a photo to the photo lab.",
        code='up = st.file_uploader("Image", type=["png", "jpg", "jpeg"])',
    ),
    "st.camera_input": dict(
        what="Takes a webcam photo and returns it like an uploaded image.",
        ml="Lets you convolve your own face. Edge kernels outline your features, which is roughly what the first layer of a face-recognition CNN learns.",
        analogy="A photo booth that feeds straight into the model.",
        code='snap = st.camera_input("Take a photo")',
    ),
    "st.pills": dict(
        what="Rounded tag buttons; single or multi select.",
        ml="Loads classic hand-designed kernels (edges, blur, sharpen). Before deep learning, computer vision used kernels like these; CNNs learn their own.",
        analogy="Instagram filters, which are themselves convolutions.",
        code='preset = st.pills("Preset kernel", list(KERNELS), default="Edge (Laplacian)", key="preset")',
    ),
    "st.audio_input": dict(
        what="Records from the microphone and returns a WAV file.",
        ml="Your voice becomes a spectrogram: an image of frequency over time. Speech models (CNNs, RNNs, Transformers) read this image rather than the raw waveform.",
        analogy="Turning a song into sheet music so a reader can see it.",
        code='rec = st.audio_input("Say something")\nsr, wav = wavfile.read(rec)',
    ),
    "st.date_input": dict(
        what="A calendar picker. Pass a (start, end) tuple to get a date range.",
        ml="Chooses the training window. Train on too little history and the model never sees a full weekly cycle; train on stale history and it learns patterns that no longer hold.",
        analogy="Choosing which past seasons' results a coach studies before the next game.",
        code='train = st.date_input("Training window", (start, end), key="ts_window")',
    ),
    "st.time_input": dict(
        what="Picks a time of day and returns a datetime.time.",
        ml="Sets the hour of daily peak demand in the simulated data. The model has to discover it from the lag features.",
        analogy="Setting rush hour on a city simulator.",
        code='peak = st.time_input("Daily peak", dt.time(18, 0), step=3600, key="ts_peak")',
    ),
    "st.datetime_input": dict(
        what="Picks a date and a time together and returns a datetime.datetime.",
        ml="Sets how far ahead to forecast. The further out, the more the errors compound: each forecast is fed back in as the next input.",
        analogy="Booking the exact moment you want the weather forecast for.",
        code='until = st.datetime_input("Forecast until", default, key="ts_until")',
    ),
    "st.chat_input": dict(
        what="A chat message box. Returns the message once, on the rerun after sending.",
        ml="Each sentence you send is tokenised and passed through a toy self-attention layer, the core block of a Transformer.",
        analogy="Typing a question into a chatbot.",
        code='if msg := st.chat_input("Type a sentence"):\n    st.session_state.sentences.append(msg)',
    ),
    "st.text_input": dict(
        what="A single-line text box. live=True commits shortly after you stop typing.",
        ml="Type a word from the sentence to see where that token's attention goes.",
        analogy="Using a highlighter on one word and drawing arrows to the words it relates to.",
        code='q = st.text_input("Inspect token", key="att_q", live=True)',
    ),
    "st.form + st.form_submit_button": dict(
        what="A form batches several widgets so the app reruns only once, on submit.",
        ml="Adds a tag and a note to a logged run, like an experiment tracker such as MLflow or Weights & Biases.",
        analogy="Filling in a lab notebook entry and signing it at the end.",
        code='with st.form("note"):\n    run = st.selectbox("Run", runs)\n    note = st.text_area("Note")\n    st.form_submit_button("Save note")',
    ),
    "st.text_area": dict(
        what="A multi-line text box.",
        ml="Records what you tried and why. Notes on failed runs are often the most valuable ones.",
        analogy="The margin of a lab notebook.",
        code='note = st.text_area("What did you learn?")',
    ),
    "st.feedback": dict(
        what="A thumbs, faces or stars rating. Returns an index or None.",
        ml="Rates a run. This is human feedback, the same idea behind RLHF, where people's ratings steer what a model learns.",
        analogy="Giving a recipe stars after cooking it.",
        code='stars = st.feedback("stars", key="run_rating")',
    ),
    "st.download_button": dict(
        what="A button that downloads data as a file.",
        ml="Exports your experiment log as a CSV to analyse elsewhere.",
        analogy="Printing your lab results.",
        code='st.download_button("Download CSV", runs.to_csv(index=False), "experiments.csv")',
    ),
    "st.menu_button": dict(
        what="A button with a drop-down list of actions. Returns the chosen action once, then None.",
        ml="Exports the best run in different formats: a ready-to-paste scikit-learn snippet, JSON or Markdown.",
        analogy="A 'Share ▾' menu.",
        code='fmt = st.menu_button("Export best run", ["Python snippet", "JSON", "Markdown"])',
    ),
    "st.link_button": dict(
        what="A button that opens a URL in a new tab.",
        ml="Opens the scikit-learn documentation for the best model you found.",
        analogy="The 'Get directions' button on a restaurant site.",
        code='st.link_button("Open docs", url)',
    ),
    "st.button + progress": dict(
        what="A button plus st.progress, which shows a bar that you update in a loop.",
        ml="Trains the network one epoch at a time, so you can watch the loss fall as gradient descent works.",
        analogy="A download bar, except it's filling up with learning.",
        code='if st.button("Train"):\n    bar = st.progress(0)\n    for e in range(epochs):\n        net.partial_fit(X, y, classes)\n        bar.progress((e + 1) / epochs)',
    ),
}

NUTSHELL = {
    "Linear regression": "Draws the best-fitting line (or curve) through points by minimising the squared vertical gaps. **Analogy:** a stretched rubber band pulled toward every point at once, which settles where the total pull is smallest.",
    "k-NN, trees & forests": "**k-NN** asks your k nearest neighbours to vote. A **decision tree** plays twenty questions ('is x > 0.3?'). A **random forest** asks many slightly different trees and takes the majority. **Analogy:** asking neighbours versus following a flowchart versus polling a committee.",
    "Support vector machines": "Finds the widest 'street' that separates the classes. Kernels let it bend that street by quietly lifting the data into a higher dimension. **Analogy:** marbles mixed on a table can't be split by a ruler, but if you flick the inner ones into the air, a flat sheet can slide between them.",
    "Clustering": "Finds groups without being told any labels. **K-Means** places k centres and moves each to the middle of its group. **DBSCAN** grows clusters from crowded areas and calls lonely points noise. **Analogy:** guests at a party forming conversation circles on their own.",
    "Neural networks": "Layers of simple units, each computing a weighted sum followed by a squashing function (the activation). Stacking layers lets the network bend space until the classes become separable, and backpropagation tunes the weights. **Analogy:** a team of judges, where each layer passes its opinions to a more experienced panel.",
    "Convolution (CNNs)": "A small kernel slides across the image and computes a weighted sum at each position, producing a feature map that lights up where the pattern appears. CNNs learn the kernels themselves, stacking edges into textures, then parts, then objects. **Analogy:** a stencil slid across a page.",
    "Audio & spectrograms": "A short-time Fourier transform splits sound into short windows and measures how much of each frequency is in each window. The result is an image that CNNs and Transformers can 'see'. **Analogy:** turning music into sheet music.",
    "Time-series forecasting": "Predicts the next value from recent past values (lags). That sliding-window idea is what RNNs and LSTMs learn in a more flexible way. **Analogy:** guessing tomorrow's commute from the same day last week and from this morning.",
    "Attention (Transformers)": "Every token asks every other token 'how relevant are you to me?' (query · key) and builds a new representation as a weighted mix of their values. **Analogy:** in a meeting, each person listens most closely to the colleagues most relevant to their own question.",
}

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def guide(name: str):
    if not st.session_state.get("guide_on", True):
        return
    g = GUIDES[name]
    with st.expander(f"📖 Guide · `{name}`"):
        st.markdown(f"**What it does:** {g['what']}")
        st.markdown(f"**What it controls here:** {g['ml']}")
        st.markdown(f"**Think of it like:** {g['analogy']}")
        st.code(g["code"], language="python")


def nutshell(title: str):
    st.info(f"**In a nutshell:** {NUTSHELL[title]}", icon="💡")


def S(key, default=None):
    return st.session_state.get(key, default)


def go_to(page: int):
    st.session_state.chapter = page


def nav_buttons(ch: int):
    st.divider()
    left, _, right = st.columns([1, 4, 1])
    if ch > 1:
        left.button("← Back", on_click=go_to, args=(ch - 1,), width="stretch", key=f"back_{ch}")
    if ch < len(CHAPTERS):
        right.button("Next →", type="primary", on_click=go_to, args=(ch + 1,), width="stretch", key=f"next_{ch}")


def log_run(algorithm: str, params: dict, metric: str, value: float):
    st.session_state.runs.append({
        "run": f"run-{len(st.session_state.runs) + 1}",
        "time": dt.datetime.now().strftime("%H:%M:%S"),
        "algorithm": algorithm,
        "params": json.dumps(params),
        "metric": metric,
        "value": round(float(value), 4),
        "tag": "",
        "note": "",
    })
    st.toast(f"Logged {algorithm}: {metric} = {value:.3f}", icon="📌")


def log_button(algorithm: str, params: dict, metric: str, value: float, key: str):
    st.button("📌 Log this run", key=key, on_click=log_run, args=(algorithm, params, metric, value))


@st.cache_data
def make_dataset(name: str, n: int, noise: float, seed: int):
    if name == "Moons":
        X, y = make_moons(n, noise=noise, random_state=seed)
    elif name == "Circles":
        X, y = make_circles(n, noise=noise * 0.5, factor=0.5, random_state=seed)
    elif name == "Linear":
        X, y = make_classification(n, n_features=2, n_redundant=0, n_informative=2,
                                   n_clusters_per_class=1, class_sep=1.5, flip_y=noise / 2, random_state=seed)
    else:  # XOR
        rng = np.random.default_rng(seed)
        X = rng.uniform(-1, 1, (n, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
        X += rng.normal(0, noise * 0.5, X.shape)
    X = StandardScaler().fit_transform(X)
    return X, y


def boundary_plot(model, X_tr, y_tr, X_te, y_te, colors, title, highlight=None):
    x_min, x_max = X_tr[:, 0].min() - 0.6, X_tr[:, 0].max() + 0.6
    y_min, y_max = X_tr[:, 1].min() - 0.6, X_tr[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    if hasattr(model, "predict_proba"):
        zz = model.predict_proba(grid)[:, 1]
    else:
        zz = model.decision_function(grid)
        zz = 1 / (1 + np.exp(-zz))
    cmap = ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    from matplotlib.colors import LinearSegmentedColormap
    smooth = LinearSegmentedColormap.from_list("b", [colors[0], "#ffffff", colors[1]])
    ax.contourf(xx, yy, zz.reshape(xx.shape), levels=20, cmap=smooth, alpha=0.55)
    ax.contour(xx, yy, zz.reshape(xx.shape), levels=[0.5], colors="k", linewidths=1.2)
    ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap=cmap, edgecolors="white", s=22, label="train")
    ax.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap=cmap, edgecolors="black", marker="s", s=26, label="test")
    if highlight is not None:
        ax.scatter([highlight[0]], [highlight[1]], s=260, facecolors="none", edgecolors="gold", linewidths=3)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


# Session defaults
for k, v in {"seed": 0, "runs": [], "sentences": ["the cat sat on the mat because it was warm"],
             "visited": set()}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --------------------------------------------------------------------------------------
# Chapter navigation
# --------------------------------------------------------------------------------------
st.markdown("### 🧠 ML & Deep Learning Playground")
chapter = st.pagination(len(CHAPTERS), key="chapter", bind="query-params", width="stretch", **P)
guide("st.pagination")
st.session_state.visited.add(chapter)
icon, title = CHAPTERS[chapter - 1]
st.header(f"{icon} {chapter} · {title}")

# Shared dataset (controlled from the sidebar, drawn at the end)
DS_NAME = S("dataset", "Moons")
X, y = make_dataset(DS_NAME, int(S("n_samples", 300)), float(S("noise", 0.2)), int(S("seed", 0)))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=S("seed", 0), stratify=y)

# --------------------------------------------------------------------------------------
# 1 · Welcome
# --------------------------------------------------------------------------------------
if chapter == 1:
    st.markdown(
        """
This playground teaches **machine-learning and deep-learning algorithms** and **every Streamlit
input widget** at the same time. Each widget is a real control on a real algorithm: sliders
set hyperparameters, a table becomes a CNN kernel, your microphone becomes a spectrogram.

**How to use it**
- Pick a dataset in the **sidebar**. Chapters 2–6 all train on it, so you can compare models on the same data.
- Turn on **Guide mode** to see a 📖 panel under every widget. It explains the widget, what it
  controls in the algorithm, an analogy, and the code.
- Press **📌 Log this run** in any chapter, then compare everything in the **🧪 Experiment log**.
        """
    )
    st.subheader("Where each widget lives")
    st.dataframe(pd.DataFrame(list(WIDGET_MAP.items()), columns=["Chapter", "Widgets"]),
                 hide_index=True, width="stretch")
    st.page_link("https://scikit-learn.org/stable/user_guide.html", label="scikit-learn user guide", icon="📚")
    guide("st.page_link")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 2 · Linear regression
# --------------------------------------------------------------------------------------
elif chapter == 2:
    nutshell("Linear regression")
    rng = np.random.default_rng(S("seed", 0))
    n = int(S("n_samples", 300)) // 3
    xr = np.sort(rng.uniform(-3, 3, n))
    true_f = lambda x: 0.5 * x + np.sin(1.5 * x)
    yr = true_f(xr) + rng.normal(0, S("noise", 0.2) * 2, n)

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        basis = st.multiselect("Features (basis functions)", ["x", "x²", "x³", "x⁴", "x⁵", "sin(x)", "cos(x)"],
                               default=["x"], key="basis", **P)
        guide("st.multiselect")
        reg = st.radio("Regularisation", ["None", "Ridge (L2)", "Lasso (L1)"], horizontal=True, key="reg", **P)
        guide("st.radio")
        alpha = st.select_slider("Regularisation strength α", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                                 value=1.0, key="alpha", disabled=reg == "None", **P)
        guide("st.select_slider")
        show_res = st.checkbox("Show residuals", key="show_res", **P)
        guide("st.checkbox")

    funcs = {"x": lambda x: x, "x²": lambda x: x**2, "x³": lambda x: x**3, "x⁴": lambda x: x**4,
             "x⁵": lambda x: x**5, "sin(x)": np.sin, "cos(x)": np.cos}
    use = basis or ["x"]
    feat = lambda x: np.column_stack([funcs[b](x) for b in use])
    model = {"None": LinearRegression(), "Ridge (L2)": Ridge(alpha=alpha),
             "Lasso (L1)": Lasso(alpha=alpha / 10, max_iter=20000)}[reg]
    tr = rng.random(n) < 0.7
    model.fit(feat(xr[tr]), yr[tr])
    mse_tr = mean_squared_error(yr[tr], model.predict(feat(xr[tr])))
    mse_te = mean_squared_error(yr[~tr], model.predict(feat(xr[~tr])))

    with right:
        grid = np.linspace(-3.2, 3.2, 300)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.scatter(xr[tr], yr[tr], s=18, label="train", color="#4C78A8")
        ax.scatter(xr[~tr], yr[~tr], s=22, marker="s", label="test", color="#F58518")
        ax.plot(grid, true_f(grid), "--", color="gray", label="true function")
        ax.plot(grid, model.predict(feat(grid)), color="crimson", lw=2.2, label="model")
        if show_res:
            pred = model.predict(feat(xr))
            ax.vlines(xr, pred, yr, color="crimson", alpha=0.35, lw=1)
        ax.legend(fontsize=8); ax.set_ylim(-4, 4)
        st.pyplot(fig)
        c1, c2 = st.columns(2)
        c1.metric("Train MSE", f"{mse_tr:.3f}")
        c2.metric("Test MSE", f"{mse_te:.3f}", delta=f"{mse_te - mse_tr:+.3f} gap", delta_color="inverse")
        coef = pd.DataFrame({"feature": use, "weight": np.round(model.coef_, 3)})
        st.caption("Learned weights. Lasso sets unhelpful ones to exactly 0.")
        st.dataframe(coef, hide_index=True, width="stretch")
        log_button("Linear regression", {"features": use, "reg": reg, "alpha": alpha}, "test MSE", mse_te, "log_lr")
    st.caption("Try adding x², x³, x⁴, x⁵ with no regularisation and high noise: the curve wiggles (overfitting) "
               "and test MSE rises. Then switch on Ridge.")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 3 · k-NN, trees & forests
# --------------------------------------------------------------------------------------
elif chapter == 3:
    nutshell("k-NN, trees & forests")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        algo = st.segmented_control("Algorithm", ["k-NN", "Decision tree", "Random forest"],
                                    default="k-NN", required=True, key="clf_algo", **P)
        guide("st.segmented_control")
        if algo == "k-NN":
            k = st.number_input("k (neighbours)", 1, 75, 5, key="knn_k", **P)
            model = KNeighborsClassifier(n_neighbors=int(k))
            params = {"k": int(k)}
            st.caption("Small k: jagged boundary that follows noise. Large k: smooth but may underfit.")
        else:
            depth = st.number_input("Max depth", 1, 20, 4, key="tree_depth", **P)
            if algo == "Decision tree":
                model = DecisionTreeClassifier(max_depth=int(depth), random_state=0)
                params = {"max_depth": int(depth)}
            else:
                trees = st.number_input("Number of trees", 1, 300, 50, step=10, key="rf_trees", **P)
                model = RandomForestClassifier(n_estimators=int(trees), max_depth=int(depth), random_state=0)
                params = {"max_depth": int(depth), "trees": int(trees)}
            st.caption("Trees cut space into rectangles. Deep trees overfit; forests average the overfitting away.")
        guide("st.number_input")
        cc1, cc2 = st.columns(2)
        c0 = cc1.color_picker("Class 0 colour", "#4C78A8", key="c0", **P)
        c1 = cc2.color_picker("Class 1 colour", "#E45756", key="c1", **P)
        guide("st.color_picker")

    model.fit(X_tr, y_tr)
    acc_tr, acc_te = model.score(X_tr, y_tr), model.score(X_te, y_te)

    st.subheader("Explain one prediction")
    test_df = pd.DataFrame({"x₁": X_te[:, 0].round(2), "x₂": X_te[:, 1].round(2), "true class": y_te,
                            "predicted": model.predict(X_te),
                            "P(class 1)": model.predict_proba(X_te)[:, 1].round(2)})
    test_df["correct"] = np.where(test_df["true class"] == test_df["predicted"], "✅", "❌")
    ev = st.dataframe(test_df, on_select="rerun", selection_mode="single-row", hide_index=True,
                      height=220, width="stretch", key="pt_pick")
    hl = None
    if ev.selection.rows:
        i = ev.selection.rows[0]
        hl = X_te[i]
        if algo == "k-NN":
            dist, idx = model.kneighbors([X_te[i]])
            votes = np.bincount(y_tr[idx[0]], minlength=2)
            st.success(f"Point {i}: its {int(k)} nearest neighbours voted {votes[0]} × class 0 and {votes[1]} × class 1.")
        elif algo == "Decision tree":
            path = model.decision_path([X_te[i]]).indices
            t = model.tree_
            steps = [f"x{t.feature[n] + 1} {'≤' if X_te[i, t.feature[n]] <= t.threshold[n] else '>'} {t.threshold[n]:.2f}"
                     for n in path if t.feature[n] >= 0]
            st.success(f"Point {i} followed the questions: " + " → ".join(steps) + f" → class {model.predict([X_te[i]])[0]}")
        else:
            votes = np.array([est.predict([X_te[i]])[0] for est in model.estimators_]).astype(int)
            st.success(f"Point {i}: {np.sum(votes == 0)} trees voted class 0 and {np.sum(votes == 1)} voted class 1.")
    guide("st.dataframe (selectable)")

    with right:
        st.pyplot(boundary_plot(model, X_tr, y_tr, X_te, y_te, [c0, c1], f"{algo} on {DS_NAME}", hl))
        m1, m2 = st.columns(2)
        m1.metric("Train accuracy", f"{acc_tr:.1%}")
        m2.metric("Test accuracy", f"{acc_te:.1%}", delta=f"{acc_te - acc_tr:+.1%} gap")
        log_button(algo, {**params, "dataset": DS_NAME}, "test accuracy", acc_te, "log_clf")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 4 · SVM
# --------------------------------------------------------------------------------------
elif chapter == 4:
    nutshell("Support vector machines")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        kernel = st.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid"], index=2, key="svm_kernel",
                              format_func=lambda k: {"linear": "Linear (flat street)", "poly": "Polynomial",
                                                     "rbf": "RBF (Gaussian bumps)", "sigmoid": "Sigmoid"}[k], **P)
        st.caption("This is the second selectbox in the app. The first one, in the sidebar, picks the dataset.")
        C = st.select_slider("C: how much to punish mistakes", [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
                             value=1.0, key="svm_C", **P)
        gamma = st.select_slider("γ: how far each point's influence reaches (RBF/poly)",
                                 [0.01, 0.1, 0.5, 1.0, 5.0, 20.0], value=1.0, key="svm_gamma",
                                 disabled=kernel == "linear", **P)
        st.markdown("- **Low C** gives a wide street that tolerates mistakes.\n"
                    "- **High C** gives a narrow street that tries to classify every point.\n"
                    "- **High γ** makes each point an island, which leads to overfitting.")
    model = SVC(kernel=kernel, C=C, gamma=gamma, degree=3).fit(X_tr, y_tr)
    acc = model.score(X_te, y_te)
    with right:
        fig = boundary_plot(model, X_tr, y_tr, X_te, y_te, [S("c0", "#4C78A8"), S("c1", "#E45756")],
                            f"SVM ({kernel}) on {DS_NAME}")
        sv = model.support_vectors_
        fig.axes[0].scatter(sv[:, 0], sv[:, 1], s=70, facecolors="none", edgecolors="black", linewidths=0.8)
        st.pyplot(fig)
        m1, m2 = st.columns(2)
        m1.metric("Test accuracy", f"{acc:.1%}")
        m2.metric("Support vectors", len(sv), help="Points on or inside the street. Only these define the boundary.")
        log_button("SVM", {"kernel": kernel, "C": C, "gamma": gamma, "dataset": DS_NAME}, "test accuracy", acc, "log_svm")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 5 · Clustering
# --------------------------------------------------------------------------------------
elif chapter == 5:
    nutshell("Clustering")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        method = st.radio("Method", ["K-Means", "DBSCAN"], horizontal=True, key="clu_method", **P)
        true_k = st.slider("True number of blobs in the data", 2, 8, 4, key="clu_true_k", **P)
        if method == "K-Means":
            k = st.slider("k (clusters to find)", 1, 10, 4, key="clu_k", **P)
            params = {"k": k}
        else:
            eps = st.slider("ε (neighbourhood radius)", 0.05, 1.5, 0.35, 0.05, key="clu_eps", **P)
            min_s = st.slider("Min samples", 2, 30, 8, key="clu_min", **P)
            params = {"eps": eps, "min_samples": min_s}
        guide("st.slider")
    Xb, _ = make_blobs(int(S("n_samples", 300)), centers=true_k, cluster_std=0.6 + S("noise", 0.2) * 2,
                       random_state=S("seed", 0))
    Xb = StandardScaler().fit_transform(Xb)
    if method == "K-Means":
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xb)
        labels, centers = km.labels_, km.cluster_centers_
    else:
        labels, centers = DBSCAN(eps=eps, min_samples=min_s).fit_predict(Xb), None
    n_found = len(set(labels) - {-1})
    sil = silhouette_score(Xb, labels) if 1 < n_found < len(Xb) else float("nan")
    df = pd.DataFrame({"x": Xb[:, 0], "y": Xb[:, 1],
                       "cluster": np.where(labels == -1, "noise", "C" + labels.astype(str))})
    brush = alt.selection_interval(name="brush", encodings=["x", "y"])
    chart = (alt.Chart(df).mark_circle(size=45)
             .encode(x="x:Q", y="y:Q", color=alt.condition(brush, "cluster:N", alt.value("lightgray")),
                     tooltip=["cluster"])
             .add_params(brush).properties(height=380))
    if centers is not None:
        cdf = pd.DataFrame({"x": centers[:, 0], "y": centers[:, 1]})
        chart = chart + alt.Chart(cdf).mark_point(shape="cross", size=300, color="black", strokeWidth=3).encode(x="x:Q", y="y:Q")
    with right:
        ev = st.altair_chart(chart, on_select="rerun", key="clus_sel", width="stretch")
        sel = (ev.get("selection", {}) if isinstance(ev, dict) else ev.selection).get("brush", {})
        if sel and "x" in sel and "y" in sel:
            (x0, x1), (y0, y1) = sel["x"], sel["y"]
            inside = df[(df.x.between(x0, x1)) & (df.y.between(y0, y1))]
            st.success(f"Selected {len(inside)} points: " +
                       ", ".join(f"{c} × {n}" for c, n in inside.cluster.value_counts().items()))
        else:
            st.caption("Drag a box on the chart to inspect a group of points.")
        guide("st.altair_chart (selectable)")
        m1, m2 = st.columns(2)
        m1.metric("Clusters found", n_found, delta=n_found - true_k, delta_color="off")
        m2.metric("Silhouette score", f"{sil:.2f}", help="−1 to 1. Higher means tight, well-separated clusters.")
        log_button(method, {**params, "true_k": true_k}, "silhouette", np.nan_to_num(sil), "log_clu")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 6 · Neural networks
# --------------------------------------------------------------------------------------
elif chapter == 6:
    nutshell("Neural networks")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.markdown("**Build your network.** Each row is a hidden layer. Add or remove rows to change depth.")
        if "layers_df" not in st.session_state:
            st.session_state.layers_df = pd.DataFrame({"Neurons": [16, 8], "Activation": ["relu", "relu"]})
        layers = st.data_editor(
            st.session_state.layers_df, num_rows="dynamic", hide_index=True, key="layers_ed", width="stretch",
            column_config={
                "Neurons": st.column_config.NumberColumn("Neurons", min_value=1, max_value=128, step=1, required=True),
                "Activation": st.column_config.SelectboxColumn("Activation", options=["relu", "tanh", "logistic", "identity"], required=True),
            })
        layers = layers.dropna()
        guide("st.data_editor")
        lr = st.select_slider("Learning rate", [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3], value=0.01, key="nn_lr", **P)
        epochs = st.number_input("Epochs", 10, 500, 150, step=10, key="nn_epochs", **P)
        l2 = st.select_slider("L2 penalty (weight decay)", [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0], value=0.0001, key="nn_l2", **P)
        sizes = tuple(int(v) for v in layers["Neurons"]) or (8,)
        act = layers["Activation"].iloc[0] if len(layers) else "relu"
        if layers["Activation"].nunique() > 1:
            st.caption(f"scikit-learn uses one activation for all layers, so **{act}** (row 1) is used.")
        train = st.button("🏋️ Train network", type="primary", key="nn_train")
        guide("st.button + progress")

    with right:
        if train:
            net = MLPClassifier(hidden_layer_sizes=sizes, activation=act, learning_rate_init=lr,
                                alpha=l2, random_state=S("seed", 0), max_iter=1)
            bar, losses, chart_slot = st.progress(0.0, text="Training…"), [], st.empty()
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for e in range(int(epochs)):
                    net.partial_fit(X_tr, y_tr, classes=[0, 1])
                    losses.append(net.loss_)
                    if e % max(1, int(epochs) // 25) == 0 or e == epochs - 1:
                        bar.progress((e + 1) / epochs, text=f"Epoch {e + 1}/{epochs} · loss {net.loss_:.3f}")
                        chart_slot.line_chart(pd.DataFrame({"training loss": losses}), height=160)
            st.session_state.nn_result = dict(net=net, losses=losses, sizes=sizes, act=act, lr=lr, l2=l2,
                                              acc=net.score(X_te, y_te), ds=DS_NAME)
        res = S("nn_result")
        if res and res["ds"] == DS_NAME:
            if not train:
                st.line_chart(pd.DataFrame({"training loss": res["losses"]}), height=160)
            st.pyplot(boundary_plot(res["net"], X_tr, y_tr, X_te, y_te, [S("c0", "#4C78A8"), S("c1", "#E45756")],
                                    f"MLP {list(res['sizes'])} ({res['act']}) on {DS_NAME}"))
            n_params = sum(w.size for w in res["net"].coefs_) + sum(b.size for b in res["net"].intercepts_)
            m1, m2 = st.columns(2)
            m1.metric("Test accuracy", f"{res['acc']:.1%}")
            m2.metric("Trainable parameters", f"{n_params:,}")
            log_button("Neural network", {"layers": list(res["sizes"]), "activation": res["act"], "lr": res["lr"],
                                          "l2": res["l2"], "dataset": DS_NAME}, "test accuracy", res["acc"], "log_nn")
        else:
            st.info("Design your layers, then press **Train network**. Try 'identity' activation on Circles: "
                    "with no non-linearity, any depth can only draw a straight line.")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 7 · Convolution
# --------------------------------------------------------------------------------------
elif chapter == 7:
    nutshell("Convolution (CNNs)")
    KERNELS = {
        "Edge (Laplacian)": [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        "Vertical edges (Sobel)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        "Horizontal edges (Sobel)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        "Blur": [[1 / 9] * 3] * 3,
        "Sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
        "Emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
    }
    src_col, ctl_col = st.columns([1, 1], gap="large")
    with src_col:
        st.markdown("**1 · Input image** (uses a sample photo unless you upload one or take a photo)")
        up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key="img_up")
        guide("st.file_uploader")
        with st.expander("📷 Or use your camera"):
            snap = st.camera_input("Take a photo", key="img_cam")
        guide("st.camera_input")
    src = snap or up
    img = Image.open(src) if src else Image.fromarray(load_sample_image("china.jpg"))
    img = img.convert("L")
    img.thumbnail((260, 260))
    arr = np.asarray(img, dtype=float) / 255.0

    with ctl_col:
        st.markdown("**2 · Kernel**: pick a preset, then edit any number")
        preset = st.pills("Preset kernel", list(KERNELS), default="Edge (Laplacian)", key="preset", wrap=True, **P)
        guide("st.pills")
        K = pd.DataFrame(np.round(KERNELS[preset or "Edge (Laplacian)"], 3), columns=["c1", "c2", "c3"])
        kernel = st.data_editor(K, key=f"kernel_{preset}", hide_index=True, width="stretch").to_numpy(dtype=float)
        guide("st.data_editor (kernel)")
        c1, c2, c3 = st.columns(3)
        stride = c1.select_slider("Stride", [1, 2, 3, 4], value=1, key="cnn_stride", **P)
        relu = c2.checkbox("ReLU", value=True, key="cnn_relu", **P)
        pool = c3.checkbox("2×2 max-pool", key="cnn_pool", **P)

    fmap = signal.correlate2d(arr, kernel, mode="valid")[::stride, ::stride]
    if relu:
        fmap = np.maximum(fmap, 0)
    if pool and min(fmap.shape) >= 2:
        h, w = fmap.shape[0] // 2 * 2, fmap.shape[1] // 2 * 2
        fmap = fmap[:h, :w].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))
    a, b = st.columns(2)
    a.image(arr, caption=f"Input {arr.shape[1]}×{arr.shape[0]}", clamp=True, width="stretch")
    norm = (fmap - fmap.min()) / (np.ptp(fmap) + 1e-9)
    b.image(norm, caption=f"Feature map {fmap.shape[1]}×{fmap.shape[0]}", clamp=True, width="stretch")
    st.caption("Stride skips positions, so the map shrinks. ReLU keeps only positive responses. Pooling keeps the "
               "strongest response in each 2×2 block. A CNN stacks dozens of these, with kernels it learns itself.")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 8 · Audio & spectrograms
# --------------------------------------------------------------------------------------
elif chapter == 8:
    nutshell("Audio & spectrograms")
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        rec = st.audio_input("Record a few seconds of speech, a whistle or a hum", key="mic")
        guide("st.audio_input")
        win = st.select_slider("Window size (samples)", [128, 256, 512, 1024, 2048], value=512, key="spec_win", **P)
        log_scale = st.checkbox("Decibel (log) scale", value=True, key="spec_log", **P)
        st.caption("Short windows give sharp timing but blurry pitch; long windows give sharp pitch but blurry timing. "
                   "That trade-off is the uncertainty principle of the Fourier transform.")
    if rec:
        sr, wav = wavfile.read(io.BytesIO(rec.getvalue()))
        wav = wav.astype(float)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        src_label = "your recording"
    else:
        sr = 16000
        t = np.linspace(0, 2, 2 * sr, endpoint=False)
        wav = np.sin(2 * np.pi * (300 + 700 * t) * t) + 0.5 * np.sin(2 * np.pi * 1800 * t) * (t > 1)
        src_label = "a demo chirp (record something to replace it)"
    f, tt, Sxx = signal.spectrogram(wav, fs=sr, nperseg=win, noverlap=win // 2)
    Z = 10 * np.log10(Sxx + 1e-10) if log_scale else Sxx
    with right:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.8), gridspec_kw={"height_ratios": [1, 2]})
        ax1.plot(np.arange(len(wav)) / sr, wav, lw=0.5); ax1.set_title(f"Waveform of {src_label}"); ax1.set_yticks([])
        ax2.pcolormesh(tt, f, Z, shading="auto", cmap="magma"); ax2.set_ylabel("Hz"); ax2.set_xlabel("seconds")
        ax2.set_ylim(0, min(sr / 2, 5000)); ax2.set_title("Spectrogram: the 'image' a speech model reads")
        fig.tight_layout(); st.pyplot(fig)
        if rec:
            st.audio(rec)
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 9 · Time-series forecasting
# --------------------------------------------------------------------------------------
elif chapter == 9:
    nutshell("Time-series forecasting")
    end = dt.datetime.combine(dt.date.today(), dt.time(0))
    start = end - dt.timedelta(days=60)
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        peak = st.time_input("Daily demand peak (in the simulated data)", dt.time(18, 0), step=3600, key="ts_peak", **P)
        guide("st.time_input")
        window = st.date_input("Training window", (start.date() + dt.timedelta(days=32), end.date() - dt.timedelta(days=1)),
                               min_value=start.date(), max_value=end.date() - dt.timedelta(days=1), key="ts_window", **P)
        guide("st.date_input")
        until = st.datetime_input("Forecast until", end + dt.timedelta(days=3),
                                  min_value=end + dt.timedelta(hours=1), max_value=end + dt.timedelta(days=10),
                                  key="ts_until", step=3600, **P)
        guide("st.datetime_input")
        lags = st.multiselect("Lag features the model sees", ["1 hour ago", "2 hours ago", "24 hours ago", "1 week ago"],
                              default=["1 hour ago", "24 hours ago", "1 week ago"], key="ts_lags", **P)

    rng = np.random.default_rng(S("seed", 0))
    idx = pd.date_range(start, end, freq="h", inclusive="left")
    hours = idx.hour + idx.minute / 60
    gap = np.minimum((hours - peak.hour) % 24, (peak.hour - hours) % 24)  # circular distance to the peak hour
    daily = np.exp(-gap ** 2 / 8)
    weekly = np.where(idx.dayofweek >= 5, -0.4, 0.0)
    series = pd.Series(5 + 0.01 * np.arange(len(idx)) / 24 + 2 * daily + weekly
                       + rng.normal(0, 0.15 + S("noise", 0.2), len(idx)), index=idx)
    lag_h = {"1 hour ago": 1, "2 hours ago": 2, "24 hours ago": 24, "1 week ago": 168}
    use = [lag_h[l] for l in (lags or ["1 hour ago"])]
    feat = pd.concat({f"lag{h}": series.shift(h) for h in use}, axis=1).dropna()
    if isinstance(window, (tuple, list)) and len(window) == 2:
        w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1]) + pd.Timedelta(hours=23)
    else:
        w0, w1 = feat.index[0], feat.index[-1]
    tr = feat.loc[max(w0, feat.index[0]):w1]
    if len(tr) < 48:
        st.warning("Pick a training window of at least two days (after the first week, if you use the 1-week lag).")
    else:
        model = Ridge(alpha=1.0).fit(tr.to_numpy(), series.loc[tr.index].to_numpy())
        horizon = int((pd.Timestamp(until) - pd.Timestamp(end)).total_seconds() // 3600)
        hist = series.copy()
        for h in range(horizon):
            t_next = end + dt.timedelta(hours=h)
            x = np.array([[hist.loc[t_next - dt.timedelta(hours=L)] for L in use]])
            hist.loc[t_next] = model.predict(x)[0]
        fc = hist.loc[end:]
        plot_df = pd.concat([series.loc[end - dt.timedelta(days=10):].rename("actual (history)"),
                             fc.rename("forecast")], axis=1).reset_index(names="time")
        plot_df = plot_df.melt("time", var_name="series", value_name="demand").dropna()
        with right:
            ch = alt.Chart(plot_df).mark_line().encode(x="time:T", y=alt.Y("demand:Q", scale=alt.Scale(zero=False)),
                                                       color="series:N").properties(height=330)
            st.altair_chart(ch, width="stretch")
            in_mse = mean_squared_error(series.loc[tr.index], model.predict(tr.to_numpy()))
            m1, m2, m3 = st.columns(3)
            m1.metric("Training hours", len(tr)); m2.metric("Forecast hours", horizon); m3.metric("In-sample MSE", f"{in_mse:.3f}")
            st.caption("Drop the '24 hours ago' lag and the daily wave disappears from the forecast. The model can only "
                       "learn patterns that its inputs can see, which is why RNNs and LSTMs learn their own memory.")
            log_button("Autoregressive forecast", {"lags": use, "train_hours": len(tr)}, "in-sample MSE", in_mse, "log_ts")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 10 · Attention
# --------------------------------------------------------------------------------------
elif chapter == 10:
    nutshell("Attention (Transformers)")
    d = 16

    def embed(tok: str) -> np.ndarray:
        r = np.random.default_rng(zlib.crc32(tok.encode()))
        return r.normal(0, 1, d)

    def pos_enc(n: int) -> np.ndarray:
        pos = np.arange(n)[:, None]; i = np.arange(d)[None, :]
        ang = pos / np.power(10000, (2 * (i // 2)) / d)
        return np.where(i % 2 == 0, np.sin(ang), np.cos(ang))

    rw = np.random.default_rng(42)
    Wq, Wk = rw.normal(0, 1 / np.sqrt(d), (d, d)), rw.normal(0, 1 / np.sqrt(d), (d, d))

    hist_col, viz_col = st.columns([1, 1.5], gap="large")
    with hist_col:
        st.markdown("**Sentences**: send a new one below")
        box = st.container(height=200, border=True)
        with box:
            for s in st.session_state.sentences:
                with st.chat_message("user"):
                    st.write(s)
        msg = st.chat_input("Type a sentence to run through self-attention")
        if msg:
            st.session_state.sentences.append(msg.strip())
            st.rerun()
        guide("st.chat_input")
        temp = st.slider("Softmax temperature", 0.1, 3.0, 1.0, 0.1, key="att_temp", **P)
        pos_w = st.slider("Weight of position encoding", 0.0, 2.0, 0.5, 0.1, key="att_pos", **P)
        st.caption("Low temperature makes attention sharp (each token stares at one other token); "
                   "high temperature spreads it evenly.")

    sentence = st.session_state.sentences[-1]
    toks = sentence.lower().replace(",", " ,").replace(".", " .").split()[:24]
    E = np.stack([embed(t) for t in toks]) + pos_w * pos_enc(len(toks))
    Q, Kmat = E @ Wq, E @ Wk
    scores = Q @ Kmat.T / np.sqrt(d) / temp
    A = np.exp(scores - scores.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    with viz_col:
        q = st.text_input("Inspect one token (type a word from the sentence)", key="att_q", live=True,
                          placeholder=toks[0] if toks else "")
        guide("st.text_input")
        fig, ax = plt.subplots(figsize=(6, 4.8))
        ax.imshow(A, cmap="viridis")
        ax.set_xticks(range(len(toks)), toks, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(toks)), toks, fontsize=8)
        ax.set_xlabel("attends to (key)"); ax.set_ylabel("token (query)")
        ax.set_title(f"Attention weights for: “{sentence[:50]}”")
        if q and q.lower() in toks:
            r = toks.index(q.lower())
            ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(toks), 1, fill=False, ec="red", lw=2))
        fig.tight_layout(); st.pyplot(fig)
        if q and q.lower() in toks:
            r = toks.index(q.lower())
            top = np.argsort(A[r])[::-1][:3]
            st.success(f"“{q}” attends most to: " + ", ".join(f"{toks[j]} ({A[r, j]:.0%})" for j in top))
        elif q:
            st.warning(f"“{q}” isn't in the sentence.")
        st.caption("These weights come from random, untrained projections, so the patterns aren't meaningful yet. Repeated "
                   "words still attend to each other because their embeddings are identical. Training is what turns "
                   "this machinery into grammar.")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# 11 · Experiment log
# --------------------------------------------------------------------------------------
elif chapter == 11:
    runs = pd.DataFrame(st.session_state.runs)
    if runs.empty:
        st.info("No runs yet. Press **📌 Log this run** in any chapter, then come back here.")
        if st.button("Add three example runs", key="demo_runs"):
            log_run("k-NN", {"k": 5, "dataset": "Moons"}, "test accuracy", 0.94)
            log_run("Decision tree", {"max_depth": 12, "dataset": "Moons"}, "test accuracy", 0.86)
            log_run("SVM", {"kernel": "rbf", "C": 1.0, "gamma": 1.0, "dataset": "Moons"}, "test accuracy", 0.97)
            st.rerun()
    else:
        st.dataframe(runs, hide_index=True, width="stretch")
        metric = st.selectbox("Compare runs on metric", sorted(runs.metric.unique()), key="cmp_metric")
        sub = runs[runs.metric == metric]
        st.bar_chart(sub.set_index("run")["value"], height=220)

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Annotate a run")
            with st.form("note_form"):
                run_id = st.selectbox("Run", runs.run.tolist())
                tag = st.text_input("Tag", placeholder="e.g. baseline, overfit, best")
                note = st.text_area("What did you learn?", placeholder="Raising max_depth past 6 made test accuracy drop…")
                saved = st.form_submit_button("Save note", type="primary")
            if saved:
                for r in st.session_state.runs:
                    if r["run"] == run_id:
                        r["tag"], r["note"] = tag, note
                st.success(f"Saved note on {run_id}.")
                st.rerun()
            guide("st.form + st.form_submit_button")
            guide("st.text_area")
            st.write("Rate today's experiments")
            stars = st.feedback("stars", key="run_rating", **P)
            if stars is not None:
                st.caption(f"{stars + 1}/5. In RLHF, ratings like this become the reward signal that trains a model.")
            guide("st.feedback")

        with right:
            st.subheader("Export")
            st.download_button("⬇️ Download experiment log (CSV)", runs.to_csv(index=False),
                               file_name="experiments.csv", mime="text/csv")
            guide("st.download_button")
            higher_better = "accuracy" in metric or "silhouette" in metric
            best = sub.loc[sub.value.idxmax() if higher_better else sub.value.idxmin()]
            st.caption(f"Best run on {metric}: **{best.run}** ({best.algorithm}, {best.value})")
            fmt = st.menu_button("Export best run as…", ["Python snippet", "JSON", "Markdown"],
                                 icon=":material/ios_share:")
            if fmt == "Python snippet":
                st.code(f"# {best.algorithm} · {metric} = {best.value}\nparams = {best.params}", language="python")
            elif fmt == "JSON":
                st.json(best.to_dict())
            elif fmt == "Markdown":
                st.code(f"| run | algorithm | {metric} |\n|---|---|---|\n| {best.run} | {best.algorithm} | {best.value} |",
                        language="markdown")
            guide("st.menu_button")
            docs = {"k-NN": "neighbors.html", "Decision tree": "tree.html", "Random forest": "ensemble.html#forest",
                    "SVM": "svm.html", "K-Means": "clustering.html#k-means", "DBSCAN": "clustering.html#dbscan",
                    "Neural network": "neural_networks_supervised.html", "Linear regression": "linear_model.html"}
            url = "https://scikit-learn.org/stable/modules/" + docs.get(best.algorithm, "")
            st.link_button(f"📘 Read the docs for {best.algorithm}", url)
            guide("st.link_button")
    if len(st.session_state.visited) == len(CHAPTERS):
        st.success("🎉 You've visited every chapter and used every Streamlit input widget along the way!")
    nav_buttons(chapter)

# --------------------------------------------------------------------------------------
# Sidebar: shared dataset controls (drawn last so progress reflects this run)
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 ML Playground")
    st.toggle("Guide mode", value=True, key="guide_on", help="Show a walkthrough panel under each widget.")
    guide("st.toggle")
    st.divider()
    st.subheader("Shared dataset")
    st.caption("Used by chapters 2–6.")
    st.selectbox("Dataset", ["Moons", "Circles", "Linear", "XOR"], key="dataset", **P)
    guide("st.selectbox")
    st.number_input("Samples", 50, 2000, 300, step=50, key="n_samples", **P)
    guide("st.number_input")
    st.slider("Noise", 0.0, 0.5, 0.2, 0.05, key="noise", **P)
    guide("st.slider")
    if st.button("🎲 New random sample", key="reseed", width="stretch"):
        st.session_state.seed += 1
        st.rerun()
    guide("st.button")
    fig, ax = plt.subplots(figsize=(3, 2.4))
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap([S("c0", "#4C78A8"), S("c1", "#E45756")]), s=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{DS_NAME} · seed {S('seed', 0)}", fontsize=9)
    fig.tight_layout(); st.pyplot(fig)

    st.divider()
    visited = st.session_state.visited
    st.progress(len(visited) / len(CHAPTERS), text=f"{len(visited)} of {len(CHAPTERS)} chapters visited")
    for i, (ic, t) in enumerate(CHAPTERS, start=1):
        st.button(f"{'✅' if i in visited else '▫️'} {ic} {t}", key=f"side_{i}", on_click=go_to, args=(i,), type="tertiary")
    st.caption(f"📌 {len(st.session_state.runs)} runs logged")
