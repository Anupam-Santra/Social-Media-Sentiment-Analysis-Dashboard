# ============================================================
# app/dashboard.py
# Social Media Sentiment Analysis — Dash by Plotly Dashboard
#
# What this dashboard shows:
#   Tab 1 — Overview    : live sentiment prediction + distribution
#   Tab 2 — Analytics   : confusion matrix, F1 scores, metrics
#   Tab 3 — Explorer    : browse all test predictions in a table
#   Tab 4 — Live Demo   : type any text and get real-time prediction
#
# Run: python app/dashboard.py
# Then open: http://127.0.0.1:8050 in your browser
# ============================================================

import os
import sys
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    PREDICTIONS_DIR, METRICS_DIR, PLOTS_DIR, ID2LABEL
)

# ============================================================
# HELPERS — Load saved outputs
# ============================================================

def load_predictions():
    path = os.path.join(PREDICTIONS_DIR, "test_predictions.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def load_metrics():
    path = os.path.join(METRICS_DIR, "eval_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_confusion_matrix():
    path = os.path.join(METRICS_DIR, "confusion_matrix.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ============================================================
# COLORS & THEME
# ============================================================
SENTIMENT_COLORS = {
    "negative": "#E74C3C",
    "neutral":  "#F39C12",
    "positive": "#2ECC71"
}

CARD_STYLE = {
    "borderRadius": "12px",
    "boxShadow": "0 4px 16px rgba(0,0,0,0.10)",
    "marginBottom": "20px"
}

BG = "#F4F6FB"
DARK = "#1C2333"
ACCENT = "#4A6CF7"

# ============================================================
# FIGURE BUILDERS
# ============================================================

def fig_sentiment_donut(df: pd.DataFrame, col: str, title: str):
    if df.empty:
        return go.Figure()
    counts = df[col].value_counts().reindex(["negative", "neutral", "positive"]).fillna(0)
    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        hole=0.55,
        marker=dict(colors=[SENTIMENT_COLORS[l] for l in counts.index]),
        textinfo="label+percent",
        textfont=dict(size=13),
        pull=[0.03, 0.03, 0.03]
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=DARK)),
        showlegend=True,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(t=50, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    return fig


def fig_confusion_matrix(cm_data: dict):
    if not cm_data:
        return go.Figure()
    matrix = np.array(cm_data["matrix"])
    labels = cm_data["labels"]
    # Normalize for color, show raw counts as text
    norm   = matrix.astype(float) / matrix.sum(axis=1, keepdims=True)
    text   = [[f"{matrix[i][j]:,}" for j in range(3)] for i in range(3)]

    fig = go.Figure(go.Heatmap(
        z=norm,
        x=[f"Pred: {l}" for l in labels],
        y=[f"True: {l}" for l in labels],
        text=text,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True,
        textfont=dict(size=14, color="black")
    ))
    fig.update_layout(
        title=dict(text="Confusion Matrix", font=dict(size=16, color=DARK)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(t=50, b=20, l=80, r=20),
        xaxis=dict(side="bottom"),
    )
    return fig


def fig_f1_scores(metrics: dict):
    if not metrics or "per_class" not in metrics:
        return go.Figure()
    classes = ["negative", "neutral", "positive"]
    f1s     = [metrics["per_class"].get(c, {}).get("f1-score", 0) for c in classes]
    prec    = [metrics["per_class"].get(c, {}).get("precision", 0) for c in classes]
    rec     = [metrics["per_class"].get(c, {}).get("recall", 0) for c in classes]

    fig = go.Figure()
    for values, name, opacity in [
        (f1s,  "F1 Score",  1.0),
        (prec, "Precision", 0.7),
        (rec,  "Recall",    0.5)
    ]:
        fig.add_trace(go.Bar(
            name=name,
            x=classes,
            y=values,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            marker_color=[SENTIMENT_COLORS[c] for c in classes],
            opacity=opacity
        ))

    fig.update_layout(
        barmode="group",
        title=dict(text="Per-Class Metrics", font=dict(size=16, color=DARK)),
        yaxis=dict(range=[0, 1.1], title="Score"),
        xaxis=dict(title="Sentiment Class"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", y=1.1),
        margin=dict(t=60, b=40)
    )
    return fig


def fig_confidence_histogram(df: pd.DataFrame):
    if df.empty or "predicted_sentiment" not in df.columns:
        return go.Figure()

    # Re-derive confidence from label if not saved
    # (dashboard works even without confidence column)
    fig = px.histogram(
        df,
        x="predicted_sentiment",
        color="predicted_sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        barmode="overlay",
        title="Prediction Count by Sentiment",
        labels={"predicted_sentiment": "Sentiment", "count": "Count"},
        template="plotly_white"
    )
    fig.update_layout(
        title=dict(font=dict(size=16, color=DARK)),
        paper_bgcolor="white",
        showlegend=False
    )
    return fig


# ============================================================
# LIVE PREDICTION (calls predict.py)
# ============================================================

def get_live_prediction(text: str) -> dict:
    """Load model and predict (lazy import to avoid startup delay)."""
    try:
        from src.predict import predict_single
        return predict_single(text)
    except Exception as e:
        return {
            "original_text": text,
            "clean_text":    "",
            "sentiment":     "neutral",
            "confidence":    0.0,
            "scores":        {"negative": 0.0, "neutral": 0.0, "positive": 0.0},
            "error":         str(e)
        }


# ============================================================
# DATA LOAD (at startup)
# ============================================================
df_preds = load_predictions()
metrics  = load_metrics()
cm_data  = load_confusion_matrix()

# ============================================================
# DASH APP LAYOUT
# ============================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    suppress_callback_exceptions=True,
    title="Sentiment Dashboard"
)

# ---- Navbar ------------------------------------------------
navbar = dbc.Navbar(
    dbc.Container([
        html.Span("📊", style={"fontSize": "24px", "marginRight": "10px"}),
        dbc.NavbarBrand(
            "Social Media Sentiment Analysis Dashboard",
            style={"fontWeight": "700", "fontSize": "20px", "color": "white"}
        ),
        dbc.NavItem(
            dbc.NavLink(
                "DistilBERT | Sentiment140 | 3-Class NLP",
                style={"color": "rgba(255,255,255,0.75)", "fontSize": "13px"}
            )
        )
    ]),
    color=ACCENT,
    dark=True,
    style={"marginBottom": "0px"}
)

# ---- KPI Cards ---------------------------------------------
def kpi_card(title, value, color, icon):
    return dbc.Card(
        dbc.CardBody([
            html.Div(icon, style={"fontSize": "28px"}),
            html.H3(value, style={"fontWeight": "700", "color": color, "margin": "4px 0"}),
            html.P(title, style={"margin": 0, "color": "#666", "fontSize": "13px"})
        ]),
        style={**CARD_STYLE, "textAlign": "center"}
    )

accuracy_val = f"{metrics.get('accuracy', 0)*100:.2f}%" if metrics else "—"
f1_val       = f"{metrics.get('macro_f1', 0):.4f}"      if metrics else "—"
total_val    = f"{len(df_preds):,}" if not df_preds.empty else "—"
pos_val      = f"{(df_preds['predicted_sentiment']=='positive').sum():,}" if not df_preds.empty else "—"

kpi_row = dbc.Row([
    dbc.Col(kpi_card("Test Accuracy",     accuracy_val, ACCENT,               "🎯"), md=3),
    dbc.Col(kpi_card("Macro F1 Score",    f1_val,        "#2ECC71",            "📈"), md=3),
    dbc.Col(kpi_card("Test Samples",      total_val,     "#E67E22",            "📋"), md=3),
    dbc.Col(kpi_card("Positive Posts",    pos_val,       SENTIMENT_COLORS["positive"], "😊"), md=3),
], style={"margin": "20px 0 0 0"})

# ---- Tabs --------------------------------------------------
tabs = dbc.Tabs([

    # ---- Tab 1: Overview -----------------------------------
    dbc.Tab(label="📊 Overview", tab_id="tab-overview", children=[
        html.Div(style={"padding": "20px"}, children=[
            dbc.Row([
                dbc.Col(dbc.Card(
                    dbc.CardBody([
                        html.H5("True Sentiment Distribution", className="card-title"),
                        dcc.Graph(
                            figure=fig_sentiment_donut(df_preds, "sentiment_label", "True Labels"),
                            config={"displayModeBar": False}
                        )
                    ]), style=CARD_STYLE
                ), md=6),
                dbc.Col(dbc.Card(
                    dbc.CardBody([
                        html.H5("Predicted Sentiment Distribution", className="card-title"),
                        dcc.Graph(
                            figure=fig_sentiment_donut(df_preds, "predicted_sentiment", "Predicted Labels"),
                            config={"displayModeBar": False}
                        )
                    ]), style=CARD_STYLE
                ), md=6),
            ]),
            dbc.Row([
                dbc.Col(dbc.Card(
                    dbc.CardBody([
                        html.H5("Prediction Volume by Class", className="card-title"),
                        dcc.Graph(
                            figure=fig_confidence_histogram(df_preds),
                            config={"displayModeBar": False}
                        )
                    ]), style=CARD_STYLE
                ), md=12)
            ])
        ])
    ]),

    # ---- Tab 2: Analytics ----------------------------------
    dbc.Tab(label="🔬 Analytics", tab_id="tab-analytics", children=[
        html.Div(style={"padding": "20px"}, children=[
            dbc.Row([
                dbc.Col(dbc.Card(
                    dbc.CardBody([
                        html.H5("Confusion Matrix", className="card-title"),
                        dcc.Graph(
                            figure=fig_confusion_matrix(cm_data),
                            config={"displayModeBar": False}
                        )
                    ]), style=CARD_STYLE
                ), md=6),
                dbc.Col(dbc.Card(
                    dbc.CardBody([
                        html.H5("Per-Class Metrics (F1 / Precision / Recall)", className="card-title"),
                        dcc.Graph(
                            figure=fig_f1_scores(metrics),
                            config={"displayModeBar": False}
                        )
                    ]), style=CARD_STYLE
                ), md=6),
            ])
        ])
    ]),

    # ---- Tab 3: Explorer -----------------------------------
    dbc.Tab(label="🔍 Data Explorer", tab_id="tab-explorer", children=[
        html.Div(style={"padding": "20px"}, children=[
            dbc.Card(
                dbc.CardBody([
                    html.H5("Test Set Predictions", className="card-title"),
                    html.P("Browse the model's predictions on the test set.", style={"color": "#666"}),
                    dash_table.DataTable(
                        id="predictions-table",
                        columns=[
                            {"name": "Text (Cleaned)", "id": "clean_text"},
                            {"name": "True Sentiment", "id": "sentiment_label"},
                            {"name": "Predicted Sentiment", "id": "predicted_sentiment"},
                        ],
                        data=df_preds.head(500).to_dict("records") if not df_preds.empty else [],
                        page_size=15,
                        filter_action="native",
                        sort_action="native",
                        style_table={"overflowX": "auto"},
                        style_cell={
                            "textAlign": "left",
                            "padding": "10px",
                            "fontFamily": "Arial",
                            "fontSize": "13px",
                            "maxWidth": "450px",
                            "overflow": "hidden",
                            "textOverflow": "ellipsis"
                        },
                        style_header={
                            "backgroundColor": ACCENT,
                            "color": "white",
                            "fontWeight": "bold"
                        },
                        style_data_conditional=[
                            {"if": {"filter_query": '{predicted_sentiment} = "positive"'},
                             "backgroundColor": "#EAFAF1", "color": "#1E8449"},
                            {"if": {"filter_query": '{predicted_sentiment} = "negative"'},
                             "backgroundColor": "#FDEDEC", "color": "#C0392B"},
                            {"if": {"filter_query": '{predicted_sentiment} = "neutral"'},
                             "backgroundColor": "#FEF9E7", "color": "#B7950B"},
                        ]
                    )
                ]),
                style=CARD_STYLE
            )
        ])
    ]),

    # ---- Tab 4: Live Demo ----------------------------------
    dbc.Tab(label="⚡ Live Demo", tab_id="tab-live", children=[
        html.Div(style={"padding": "20px"}, children=[
            dbc.Card(
                dbc.CardBody([
                    html.H5("Real-Time Sentiment Prediction", className="card-title"),
                    html.P(
                        "Type any social media post, tweet, or review below and get instant sentiment prediction.",
                        style={"color": "#666"}
                    ),
                    dbc.Textarea(
                        id="live-text-input",
                        placeholder="Example: This product completely changed my life! Absolutely love it.",
                        rows=4,
                        style={"fontSize": "15px", "marginBottom": "12px"}
                    ),
                    dbc.Button(
                        "🔍 Analyze Sentiment",
                        id="predict-button",
                        color="primary",
                        style={"fontWeight": "600", "marginBottom": "20px"}
                    ),
                    html.Div(id="live-prediction-output")
                ]),
                style=CARD_STYLE
            ),
            dbc.Card(
                dbc.CardBody([
                    html.H5("Quick Test Examples", className="card-title"),
                    html.P("Click any example to load it:", style={"color": "#666", "marginBottom": "10px"}),
                    dbc.Row([
                        dbc.Col(dbc.Button(
                            "😊 Positive Example",
                            id="ex-pos", color="success", outline=True, size="sm"
                        ), width="auto"),
                        dbc.Col(dbc.Button(
                            "😠 Negative Example",
                            id="ex-neg", color="danger", outline=True, size="sm"
                        ), width="auto"),
                        dbc.Col(dbc.Button(
                            "😐 Neutral Example",
                            id="ex-neu", color="warning", outline=True, size="sm"
                        ), width="auto"),
                    ])
                ]),
                style=CARD_STYLE
            )
        ])
    ]),

], id="main-tabs", active_tab="tab-overview")

# ---- Full Layout -------------------------------------------
app.layout = html.Div(
    style={"backgroundColor": BG, "minHeight": "100vh"},
    children=[
        navbar,
        dbc.Container([
            kpi_row,
            html.Hr(style={"margin": "10px 0 20px 0"}),
            tabs
        ], fluid=True, style={"padding": "0 20px"})
    ]
)

# ============================================================
# CALLBACKS
# ============================================================

@app.callback(
    Output("live-text-input", "value"),
    Input("ex-pos", "n_clicks"),
    Input("ex-neg", "n_clicks"),
    Input("ex-neu", "n_clicks"),
    prevent_initial_call=True
)
def fill_example(pos_clicks, neg_clicks, neu_clicks):
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    button_id = ctx.triggered[0]["prop_id"].split(".")[0]
    examples = {
        "ex-pos": "I absolutely love this app! It's so easy to use and the customer support is fantastic. Highly recommend!",
        "ex-neg": "This is the worst product I've ever bought. Complete waste of money. The customer service was rude and unhelpful.",
        "ex-neu": "Got my delivery today. The package was intact and the product is okay. Matches the description."
    }
    return examples.get(button_id, "")


@app.callback(
    Output("live-prediction-output", "children"),
    Input("predict-button", "n_clicks"),
    State("live-text-input", "value"),
    prevent_initial_call=True
)
def run_live_prediction(n_clicks, text):
    if not text or not text.strip():
        return dbc.Alert("Please enter some text first.", color="warning")

    result = get_live_prediction(text.strip())

    if "error" in result:
        return dbc.Alert(
            [
                html.Strong("Model not loaded. "),
                "Run ",
                html.Code("python src/train.py"),
                " first, then restart the dashboard."
            ],
            color="danger"
        )

    sentiment = result["sentiment"]
    color_map = {"negative": "danger", "neutral": "warning", "positive": "success"}
    emoji_map = {"negative": "🔴", "neutral": "🟡", "positive": "🟢"}
    color     = color_map[sentiment]

    scores = result["scores"]
    gauge_fig = go.Figure(go.Bar(
        x=list(scores.keys()),
        y=list(scores.values()),
        marker_color=[SENTIMENT_COLORS[k] for k in scores.keys()],
        text=[f"{v:.1f}%" for v in scores.values()],
        textposition="outside"
    ))
    gauge_fig.update_layout(
        yaxis=dict(range=[0, 110], title="Confidence (%)"),
        xaxis=dict(title="Sentiment"),
        title="Confidence Scores",
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=280,
        margin=dict(t=40, b=40, l=40, r=40)
    )

    return html.Div([
        dbc.Alert(
            [
                html.H4(
                    f"{emoji_map[sentiment]}  Sentiment: {sentiment.upper()}",
                    style={"fontWeight": "700"}
                ),
                html.P(f"Confidence: {result['confidence']:.2f}%"),
                html.Hr(),
                html.P([html.Strong("Cleaned text: "), result["clean_text"]],
                       style={"fontSize": "13px", "color": "#555"})
            ],
            color=color,
            style={"marginBottom": "16px"}
        ),
        dcc.Graph(figure=gauge_fig, config={"displayModeBar": False})
    ])


# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Social Media Sentiment Analysis Dashboard")
    print("  Open in browser: http://127.0.0.1:8050")
    print("=" * 60 + "\n")
    app.run(debug=False, host="127.0.0.1", port=8050)
