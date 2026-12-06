import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="TOF Gene Expression Explorer (GSE146218)",
    page_icon="🧬",
    layout="wide",
)


@st.cache_data
def generate_demo_de_table(seed: int = 42) -> pd.DataFrame:
    """
    Creates a realistic starter differential-expression table modeled on
    TOF vs. control cardiac tissue profiles so the app works out of the box.
    """
    rng = np.random.default_rng(seed)
    n_genes = 1200

    # Include recognizable cardiac / mitochondrial / developmental symbols + generic symbols
    notable_genes = [
        ("UQCR10", 1.85, 0.0012),
        ("NDUFA6", 1.52, 0.0034),
        ("MYH7", 1.40, 0.0065),
        ("NPPA", 1.68, 0.0021),
        ("NPPB", 1.48, 0.0080),
        ("ACTA1", 1.25, 0.0140),
        ("ATP5F1A", 1.18, 0.0190),
        ("COL1A1", 1.32, 0.0110),
        ("GATA4", -1.35, 0.0075),
        ("NKX2-5", -1.22, 0.0150),
        ("RYR2", -1.15, 0.0210),
        ("ATP2A2", -1.28, 0.0125),
    ]

    rows = []
    used_symbols = set()

    for sym, lfc, pval in notable_genes:
        used_symbols.add(sym)
        padj = min(1.0, pval * 12.0)
        rows.append({
            "Gene": sym,
            "log2FC": round(lfc, 3),
            "pvalue": pval,
            "padj": round(padj, 4),
            "AveExpr": round(float(rng.uniform(5.0, 12.0)), 2),
        })

    for i in range(n_genes - len(notable_genes)):
        sym = f"GENE_{i+1:04d}"
        while sym in used_symbols:
            i += 1
            sym = f"GENE_{i+1:04d}"
        used_symbols.add(sym)

        lfc = float(rng.normal(0.0, 0.75))
        # Make larger fold changes slightly more likely to have lower p-values
        signal_strength = abs(lfc) + float(rng.exponential(0.5))
        pval = float(np.clip(np.exp(-1.4 * signal_strength) * rng.uniform(0.2, 1.5), 1e-5, 0.99))
        rows.append({
            "Gene": sym,
            "log2FC": round(lfc, 3),
            "pvalue": round(pval, 6),
            "AveExpr": round(float(rng.uniform(3.5, 13.5)), 2),
        })

    df = pd.DataFrame(rows)
    # Benjamini-Hochberg FDR adjustment for rows without precomputed padj
    if "padj" not in df.columns:
        df["padj"] = benjamini_hochberg(df["pvalue"].values)
    else:
        mask = df["padj"].isna()
        if mask.any():
            df.loc[mask, "padj"] = benjamini_hochberg(df.loc[mask, "pvalue"].values)

    return df


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked_p = p[order]
    adj = ranked_p * n / (np.arange(1, n + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return np.round(out, 5)


def parse_uploaded_table(uploaded_file) -> tuple[pd.DataFrame, str]:
    raw_bytes = uploaded_file.getvalue()
    sep = "\t" if uploaded_file.name.lower().endswith(".tsv") else ","
    df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep)

    # Flexible column mapping for GEO2R or standard DE exports
    col_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in {"gene", "gene.symbol", "gene_symbol", "symbol", "id"} and "Gene" not in col_map.values():
            col_map[col] = "Gene"
        elif low in {"log2fc", "logfc", "log2foldchange"} and "log2FC" not in col_map.values():
            col_map[col] = "log2FC"
        elif low in {"pvalue", "p.value", "p_value", "pval"} and "pvalue" not in col_map.values():
            col_map[col] = "pvalue"
        elif low in {"padj", "adj.p.val", "fdr", "qvalue"} and "padj" not in col_map.values():
            col_map[col] = "padj"

    df = df.rename(columns=col_map)
    required = {"Gene", "log2FC", "pvalue"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Uploaded file must contain columns matching Gene, log2FC, and pvalue. Found: {list(df.columns)}"
        )

    df = df.dropna(subset=["Gene", "log2FC", "pvalue"]).copy()
    df["Gene"] = df["Gene"].astype(str).str.strip()
    df = df[df["Gene"] != ""].copy()
    df["log2FC"] = pd.to_numeric(df["log2FC"], errors="coerce")
    df["pvalue"] = pd.to_numeric(df["pvalue"], errors="coerce")
    df = df.dropna(subset=["log2FC", "pvalue"]).copy()
    df = df[df["pvalue"] > 0].copy()

    if "padj" in df.columns:
        df["padj"] = pd.to_numeric(df["padj"], errors="coerce")
        missing_adj = df["padj"].isna()
        if missing_adj.any():
            df.loc[missing_adj, "padj"] = benjamini_hochberg(df.loc[missing_adj, "pvalue"].values)
    else:
        df["padj"] = benjamini_hochberg(df["pvalue"].values)

    return df.reset_index(drop=True), f"Uploaded file: {uploaded_file.name}"


# ---------------------------------------------------------
# Header & Context
# ---------------------------------------------------------
st.title("🧬 Tetralogy of Fallot (TOF) Gene Expression Explorer")
st.caption(
    "Exploratory transcriptomics app modeled on GSE146218 (5 TOF vs. 5 control heart tissue samples). "
    "For research & educational exploration—not clinical diagnosis."
)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("1. Data Input")
uploaded = st.sidebar.file_uploader("Upload GEO2R TSV or DE CSV", type=["tsv", "csv"])

if uploaded is not None:
    try:
        df, source_label = parse_uploaded_table(uploaded)
    except Exception as exc:
        st.sidebar.error(str(exc))
        df, source_label = generate_demo_de_table(), "Demo dataset (upload error fallback)"
else:
    df, source_label = generate_demo_de_table(), "Built-in demo DE table (upload a GEO2R .tsv/.csv to switch)"

st.sidebar.header("2. Significance Thresholds")
lfc_cutoff = st.sidebar.slider("Minimum |log2 Fold Change|", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
metric_choice = st.sidebar.selectbox("P-value Metric", options=["pvalue", "padj (FDR)"])
pval_cutoff = st.sidebar.select_slider(
    "Maximum P-value Cutoff",
    options=[0.001, 0.01, 0.05, 0.10, 0.25],
    value=0.05,
)

p_col = "pvalue" if metric_choice == "pvalue" else "padj"

# Classify genes
up_mask = (df["log2FC"] >= lfc_cutoff) & (df[p_col] < pval_cutoff)
down_mask = (df["log2FC"] <= -lfc_cutoff) & (df[p_col] < pval_cutoff)

df_plot = df.copy()
df_plot["Status"] = "Not Significant"
df_plot.loc[up_mask, "Status"] = "Up-regulated in TOF"
df_plot.loc[down_mask, "Status"] = "Down-regulated in TOF"
df_plot["neg_log10_p"] = -np.log10(np.clip(df_plot[p_col].values, 1e-300, 1.0))

st.info(f"**Source:** {source_label} | **Total genes:** {len(df_plot)}")

# Summary metrics
m1, m2, m3 = st.columns(3)
m1.metric("Up-regulated in TOF", int(up_mask.sum()))
m2.metric("Down-regulated in TOF", int(down_mask.sum()))
m3.metric("Total Passing Cutoffs", int((up_mask | down_mask).sum()))

# ---------------------------------------------------------
# Volcano Plot & Gene Lookup
# ---------------------------------------------------------
left_col, right_col = st.columns([1.45, 1.0])

with left_col:
    st.subheader("Volcano Plot")
    fig, ax = plt.subplots(figsize=(7, 4.8))

    ns = df_plot[df_plot["Status"] == "Not Significant"]
    up = df_plot[df_plot["Status"] == "Up-regulated in TOF"]
    dn = df_plot[df_plot["Status"] == "Down-regulated in TOF"]

    ax.scatter(ns["log2FC"], ns["neg_log10_p"], c="#9aa5b1", s=14, alpha=0.55, label="Not Significant")
    ax.scatter(dn["log2FC"], dn["neg_log10_p"], c="#2563eb", s=20, alpha=0.85, label="Down-regulated")
    ax.scatter(up["log2FC"], up["neg_log10_p"], c="#dc2626", s=20, alpha=0.85, label="Up-regulated")

    ax.axvline(lfc_cutoff, color="#475569", linestyle="--", linewidth=1)
    ax.axvline(-lfc_cutoff, color="#475569", linestyle="--", linewidth=1)
    ax.axhline(-np.log10(pval_cutoff), color="#475569", linestyle=":", linewidth=1)

    # Label top 6 most significant differentially expressed genes
    sig_df = df_plot[up_mask | down_mask].sort_values(p_col).head(6)
    for _, row in sig_df.iterrows():
        ax.annotate(
            row["Gene"],
            (row["log2FC"], row["neg_log10_p"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xlabel("log2 Fold Change (TOF vs. Control)")
    ax.set_ylabel(f"-log10({metric_choice})")
    ax.set_title("Differential Expression Volcano Plot")
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)

with right_col:
    st.subheader("Gene Lookup")
    query = st.text_input("Search gene symbol (e.g., UQCR10, NDUFA6, GATA4)", value="UQCR10").strip()
    if query:
        matches = df_plot[df_plot["Gene"].str.contains(query, case=False, na=False)]
        if len(matches) == 0:
            st.warning(f"No gene matching '{query}' found.")
        else:
            st.dataframe(
                matches[["Gene", "log2FC", "pvalue", "padj", "Status"]].head(15),
                use_container_width=True,
                hide_index=True,
            )

# ---------------------------------------------------------
# Top Differentially Expressed Genes Table
# ---------------------------------------------------------
st.subheader("Top Differentially Expressed Genes")
filtered_sig = df_plot[up_mask | down_mask].sort_values(by=[p_col, "log2FC"], ascending=[True, False])

if len(filtered_sig) == 0:
    st.warning("No genes pass the current thresholds. Try lowering |log2FC| or raising the p-value cutoff.")
else:
    st.dataframe(
        filtered_sig[["Gene", "log2FC", "pvalue", "padj", "Status"]].head(25),
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = filtered_sig.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered DE Genes (CSV)",
        data=csv_bytes,
        file_name="tof_filtered_deg.csv",
        mime="text/csv",
    )