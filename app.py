#!/usr/bin/env python3
# from https://gitlab.com/vtilloy/ard
# AMR Resistance Dashboard (ARD), displaying interactive heatmap of antimicrobial resistance genes per bacterial strain (AMRFinderPlus output) linked to metadata such as country and isolation source

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import leaves_list, linkage

st.set_page_config(page_title="AMR Dashboard", layout="wide")
DATA = Path(__file__).parent / "data"
try:
    APP_VERSION = (Path(__file__).parent / "VERSION").read_text().strip()
except OSError:
    APP_VERSION = "unknown"
META_FILTERS = ["species", "country", "source"]

def read_amr(src) -> pd.DataFrame:
    df = pd.read_csv(src, sep="\t")
    gene = "Element symbol" if "Element symbol" in df.columns else "Gene symbol"
    if "Name" not in df.columns or gene not in df.columns:
        raise ValueError("Expected AMRFinderPlus output with a 'Name' column "
                         "(run amrfinder with --name <strain>).")
    if "Type" in df.columns:
        df = df[df["Type"] == "AMR"]
    return df.rename(columns={gene: "gene", "Name": "strain"})[
        ["strain", "gene", "Class"]].drop_duplicates()

def order_rows(mat: pd.DataFrame, meta: pd.DataFrame, mode: str) -> list:
    if mode == "Cluster by resistance profile" and len(mat) > 2 and mat.values.sum() > 0:
        link = linkage(mat.values, method="average", metric="jaccard")
        return list(mat.index[leaves_list(link)])
    col = mode.replace("Sort by ", "")
    return list(meta.loc[mat.index].sort_values([col]).index)

st.sidebar.header("Data")
if st.sidebar.button("Load example dataset", type="primary"):
    st.session_state["amr"] = read_amr(DATA / "example_amr.tsv")
    st.session_state["meta"] = pd.read_csv(DATA / "example_metadata.csv")
    st.session_state["example"] = True
amr_up = st.sidebar.file_uploader("AMRFinderPlus TSV file", type=["tsv", "txt"])
meta_up = st.sidebar.file_uploader("Metadata CSV file (column: strain)", type="csv")
if amr_up and meta_up:
    try:
        st.session_state["amr"] = read_amr(amr_up)
        st.session_state["meta"] = pd.read_csv(meta_up)
        st.session_state["example"] = False
    except Exception as e:
        st.sidebar.error(str(e))

filters_box = st.sidebar.container()
st.sidebar.divider()
st.sidebar.caption(f"Antibiotic Resistance Dashboard . v{APP_VERSION}")
st.sidebar.caption((f"https://gitlab.com/vtilloy/ard"))

st.title("Antibiotic Resistance Dashboard (ARD)")
if "amr" not in st.session_state:
    st.info("Click **Load example dataset** in the sidebar, or upload your own "
            "AMRFinderPlus output and strain metadata.")
    st.stop()
if st.session_state.get("example"):
    st.warning("Showing here a **synthetic** example dataset")

amr, meta = st.session_state["amr"], st.session_state["meta"]
if "strain" not in meta.columns:
    st.error("Metadata needs a 'strain' column.")
    st.stop()
meta = meta.set_index("strain")

# filters
st.sidebar.header("Filters")
keep = meta.index
for col in [c for c in META_FILTERS if c in meta.columns]:
    opts = sorted(meta[col].dropna().unique())
    sel = st.sidebar.multiselect(col.capitalize(), opts, default=opts)
    keep = keep.intersection(meta.index[meta[col].isin(sel)])
classes = sorted(amr["Class"].dropna().unique())
sel_cls = st.sidebar.multiselect("Drug class", classes, default=classes)

meta_f = meta.loc[keep]
hits = amr[amr["strain"].isin(keep) & amr["Class"].isin(sel_cls)]
if meta_f.empty:
    st.warning("No strains match the filters.")
    st.stop()

mat = (hits.assign(v=1).pivot_table(index="strain", columns="gene", values="v", fill_value=0)
       .reindex(meta_f.index, fill_value=0))
mat = mat.loc[:, mat.sum() > 0]
gene_class = hits.drop_duplicates("gene").set_index("gene")["Class"]

c1, c2, c3 = st.columns(3)
c1.metric("Strains", len(mat))
c2.metric("Resistance genes detected", mat.shape[1])
c3.metric("Mean genes / strain", f"{mat.sum(axis=1).mean():.1f}")

# heatmap
sort_opts = ["Cluster by resistance profile"] + [f"Sort by {c}" for c in meta_f.columns]
mode = st.radio("Row order", sort_opts, horizontal=True)
rows = order_rows(mat, meta_f, mode)
cols = sorted(mat.columns, key=lambda g: (gene_class.get(g, ""), -mat[g].sum()))
m = mat.loc[rows, cols]
row_txt = [" | ".join(f"{k}: {v}" for k, v in meta_f.loc[r].items()) for r in m.index]
text = [[f"{row_txt[i]}<br>Class: {gene_class.get(g, '?')}" for g in m.columns]
        for i in range(len(m))]

fig = go.Figure(go.Heatmap(
    z=m.values, x=m.columns, y=m.index, text=text, showscale=False, xgap=1, ygap=1,
    colorscale=[[0, "#eceff3"], [1, "#c0392b"]],
    hovertemplate="<b>%{y}</b> — %{x}<br>%{text}<extra></extra>"))
fig.update_layout(height=max(420, 16 * len(m) + 160), margin=dict(l=10, r=10, t=10, b=10),
                  yaxis=dict(autorange="reversed", type="category"), xaxis=dict(tickangle=-60))
st.plotly_chart(fig, width="stretch")

# summaries
left, right = st.columns(2)
prev = (mat.mean() * 100).sort_values().tail(15).reset_index()
prev.columns = ["gene", "prevalence_%"]
left.plotly_chart(px.bar(prev, x="prevalence_%", y="gene", orientation="h",
                         title="Gene prevalence (% of filtered strains)"), width="stretch")

group = right.selectbox("Group classes by", [c for c in meta_f.columns if not pd.api.types.is_numeric_dtype(meta_f[c])])
cls = (hits.merge(meta_f[[group]].reset_index(), on="strain")
       .drop_duplicates(["strain", "Class"]).groupby([group, "Class"]).size().reset_index(name="strains"))
totals = meta_f.groupby(group).size().rename("total")
cls = cls.join(totals, on=group)
cls["% strains"] = 100 * cls["strains"] / cls["total"]
right.plotly_chart(px.bar(cls, x=group, y="% strains", color="Class", barmode="group",
                          title=f"Strains carrying each drug class, by {group}"),
                   width="stretch")

with st.expander("Presence/Absence table"):
    st.dataframe(m.join(meta_f))
    st.download_button("Download CSV", m.join(meta_f).to_csv().encode(), "amr_matrix.csv")