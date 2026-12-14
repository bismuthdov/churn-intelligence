"""Interactive aggregate and local views with no customer identifiers."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from explanations import Explanation
from ui import feature_name

NAVY = "#14243D"
BLUE = "#477DA9"
RED = "#DC2626"


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=22, t=32, b=10),
                      font=dict(color=NAVY, size=13), showlegend=False,
                      plot_bgcolor="white", paper_bgcolor="white",
                      hoverlabel=dict(bgcolor=NAVY, font_color="white"))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def distribution(scores: pd.Series, threshold: float) -> go.Figure:
    """Count exact flags in each bucket, even at the displayed cutoff."""
    edges = np.linspace(0, 1, 21)
    fig = go.Figure()
    for flagged, label, color in [(False, "Below threshold", BLUE), (True, "Flagged", RED)]:
        counts, _ = np.histogram(scores[(scores >= threshold) == flagged], bins=edges)
        fig.add_bar(x=edges[:-1] + .025, y=counts, marker_color=color, name=label,
                    customdata=list(zip(edges[:-1], edges[1:])),
                    hovertemplate="%{customdata[0]:.0%} – %{customdata[1]:.0%}<br>"
                                  + label + " · %{y:,}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=.14)
    fig.add_vline(x=threshold, line_color=NAVY, line_dash="dot",
                  annotation_text=f"Cutoff {threshold:.0%}", annotation_position="top right")
    fig.update_xaxes(tickformat=".0%", range=[0, 1], title="Predicted churn probability")
    fig.update_yaxes(title="Customers", gridcolor="#EDF1F7", rangemode="tozero")
    return _style(fig, 310)


def waterfall(explanation: Explanation, score: float) -> go.Figure:
    """Show all original features as signed steps from the SHAP base."""
    effects = explanation.contributions.sort_values(key=abs, ascending=False) * 100
    names = ["Base score", *map(feature_name, effects.index), "Prediction"]
    labels = [f"{explanation.base:.2%}", *[f"{v:+.2f} pp" for v in effects], f"{score:.2%}"]
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute", *(["relative"] * len(effects)), "total"],
        y=names,
        x=[100 * explanation.base, *effects.values, 0],
        text=labels, textposition="none",
        hovertemplate="%{y} · %{text}<extra></extra>",
        increasing=dict(marker_color=RED), decreasing=dict(marker_color=BLUE),
        totals=dict(marker_color=NAVY), connector=dict(line=dict(color="#94A3B8"))))
    # Reserve a fixed-width gutter so the labels stay visible even near 0% and 100%.
    colors = [NAVY, *[RED if v > 0 else "#36688F" for v in effects], NAVY]
    for name, label, color in zip(names, labels, colors, strict=True):
        fig.add_annotation(xref="paper", x=1, xshift=76, xanchor="right", y=name,
                           text=label, showarrow=False, font=dict(size=12, color=color))
    _style(fig, 635)
    fig.update_layout(margin=dict(r=84, t=34), autosize=True)
    fig.update_xaxes(ticksuffix="%", gridcolor="#EDF1F7", zeroline=True, side="top",
                     fixedrange=True, nticks=5)
    fig.update_yaxes(autorange="reversed", type="category", tickmode="array",
                     tickvals=names, ticktext=[s.replace(" ", "<br>", 1) if len(s)>14 else s for s in names],
                     tickfont_size=11, fixedrange=True)
    return fig
