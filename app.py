"""
Lab 11 — K-Means Customer Segmentation
Streamlit Frontend App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import io
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────
st.set_page_config(
    page_title="K-Means Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .metric-number {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.85;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1a1a2e;
        border-left: 4px solid #667eea;
        padding-left: 10px;
        margin: 1.2rem 0 0.6rem 0;
    }
    .cluster-card {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
        border-left: 5px solid;
    }
    .insight-box {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

COLORS = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6',
          '#1abc9c', '#e67e22', '#e91e63', '#00bcd4', '#8bc34a']

CLUSTER_PROFILES = {
    5: [
        ("🔴", "Low Income, High Spender", "Impulsive buyers — target with loyalty rewards"),
        ("🟢", "High Income, High Spender", "Premium customers — VIP offers & luxury products"),
        ("🔵", "Mid Income, Mid Spender",   "Average customers — standard promotions"),
        ("🟠", "Low Income, Low Spender",  "Budget conscious — discounts & value deals"),
        ("🟣", "High Income, Low Spender",  "Careful spenders — targeted high-value campaigns"),
    ],
    3: [
        ("🔴", "Low Spender",    "Price-sensitive customers"),
        ("🟢", "High Spender",   "Enthusiastic shoppers"),
        ("🔵", "Medium Spender", "Moderate shoppers"),
    ],
    4: [
        ("🔴", "Cluster 1", "Segment 1"),
        ("🟢", "Cluster 2", "Segment 2"),
        ("🔵", "Cluster 3", "Segment 3"),
        ("🟠", "Cluster 4", "Segment 4"),
    ],
}

# ── Sidebar ───────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shopping-mall.png", width=70)
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    uploaded_file = st.file_uploader("📂 Upload Mall_Customers.csv", type=["csv"])

    st.markdown("### Clustering Settings")
    feature_choice = st.radio(
        "Select Features",
        ["Annual Income & Spending Score", "Age & Spending Score"],
        index=0,
    )

    k_val = st.slider("Number of Clusters (K)", min_value=2, max_value=10, value=5, step=1)

    st.markdown("---")
    st.markdown("### Compare K values")
    compare_k = st.multiselect("Compare K =", options=list(range(2, 11)),
                                default=[3, 5, 7])

    st.markdown("---")
    st.markdown("### 📘 About")
    st.info("**Lab 11** — Unsupervised Learning\nK-Means Clustering on Mall Customer Dataset")


# ── Load Data ────────────────────────────────
@st.cache_data
def load_data(file):
    return pd.read_csv(file)

# ── Header ───────────────────────────────────
st.markdown('<p class="main-header">🛍️ Mall Customer Segmentation</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Lab 11 · Unsupervised Learning · K-Means Clustering</p>', unsafe_allow_html=True)

if uploaded_file is None:
    st.markdown("""
    <div style="text-align:center; padding: 3rem; background: #f8f9ff;
                border-radius:16px; border: 2px dashed #aab4e8; margin: 1rem 0;">
        <img src="https://img.icons8.com/fluency/96/upload-to-cloud.png" width="64"/>
        <h3 style="color:#555; margin-top:1rem;">Upload your Mall_Customers.csv to begin</h3>
        <p style="color:#888;">Download from Kaggle: <a href="https://www.kaggle.com/datasets/shwetabh123/mall-customers" target="_blank">Mall Customers Dataset</a></p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load & Validate ───────────────────────────
data = load_data(uploaded_file)

# ── Auto-detect column names (handles spaces, caps, variations) ──
def find_col(df, keywords):
    """Return first column whose name contains any of the keywords (case-insensitive)."""
    for col in df.columns:
        col_lower = col.lower().replace(" ", "").replace("_", "")
        for kw in keywords:
            if kw in col_lower:
                return col
    return None

col_id      = find_col(data, ['customerid', 'custid', 'id'])
col_gender  = find_col(data, ['gender', 'genre', 'sex'])
col_age     = find_col(data, ['age'])
col_income  = find_col(data, ['annualincome', 'income'])
col_spend   = find_col(data, ['spendingscore', 'spending', 'score'])

missing = []
if not col_income: missing.append("Annual Income")
if not col_spend:  missing.append("Spending Score")
if not col_age:    missing.append("Age")

if missing:
    st.error(f"❌ Could not find these columns in your CSV: **{', '.join(missing)}**")
    st.markdown("**Your CSV has these columns:**")
    st.code(", ".join(data.columns.tolist()))
    st.info("💡 Make sure you uploaded **Mall_Customers.csv** from Kaggle (not a different file).")
    st.stop()

# Rename to standard names so the rest of the app works normally
rename_map = {}
if col_income != 'Annual Income (k$)':  rename_map[col_income] = 'Annual Income (k$)'
if col_spend  != 'Spending Score (1-100)': rename_map[col_spend] = 'Spending Score (1-100)'
if col_age    != 'Age':                  rename_map[col_age]    = 'Age'
if col_gender and col_gender != 'Gender': rename_map[col_gender] = 'Gender'
if col_id     and col_id     != 'CustomerID': rename_map[col_id] = 'CustomerID'
data = data.rename(columns=rename_map)

# Feature selection
if feature_choice == "Annual Income & Spending Score":
    feat_cols = ['Annual Income (k$)', 'Spending Score (1-100)']
    x_label, y_label = "Annual Income (k$)", "Spending Score (1-100)"
else:
    feat_cols = ['Age', 'Spending Score (1-100)']
    x_label, y_label = "Age", "Spending Score (1-100)"

X = data[feat_cols].values

# ── KMeans ───────────────────────────────────
@st.cache_data
def run_kmeans(X_array, k, cols):
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = km.fit_predict(X_array)
    return labels, km.cluster_centers_, km.inertia_

labels, centers, inertia = run_kmeans(X, k_val, feat_cols)
data_c = data.copy()
data_c['Cluster'] = labels

# ── Top Metrics ───────────────────────────────
st.markdown("")
c1, c2, c3, c4 = st.columns(4)
metrics = [
    ("👥", str(len(data)),   "Total Customers"),
    ("🎯", str(k_val),       "Clusters (K)"),
    ("📊", str(len(feat_cols)), "Features Used"),
    ("⚡", f"{inertia:,.0f}", "WCSS Inertia"),
]
for col, (icon, val, label) in zip([c1, c2, c3, c4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:1.6rem">{icon}</div>
            <div class="metric-number">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("")

# ── Tabs ─────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset",
    "🔍 Elbow Method",
    "🎯 Clusters",
    "🔄 Compare K",
    "📋 Cluster Insights",
])

# ── TAB 1: Dataset ───────────────────────────
with tab1:
    st.markdown('<p class="section-title">Dataset Preview</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.dataframe(data.head(20), use_container_width=True, height=350)
    with col_b:
        st.markdown("**Shape**")
        st.code(f"Rows: {data.shape[0]}\nColumns: {data.shape[1]}")
        st.markdown("**Data Types**")
        st.dataframe(data.dtypes.rename("dtype").reset_index(), use_container_width=True)

    st.markdown('<p class="section-title">Statistical Summary</p>', unsafe_allow_html=True)
    st.dataframe(data.describe().round(2), use_container_width=True)

    st.markdown('<p class="section-title">Raw Customer Distribution</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(X[:, 0], X[:, 1], color='steelblue', edgecolors='white',
               s=70, alpha=0.8)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title("Customer Distribution (Before Clustering)", fontsize=14, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig, use_container_width=True)

    col_gender, col_age = st.columns(2)
    with col_gender:
        st.markdown('<p class="section-title">Gender / Genre Distribution</p>', unsafe_allow_html=True)
        # Works for both "Gender" and "Genre" column names
        gender_col = next((c for c in data.columns if c.lower() in ['gender', 'genre', 'sex']), None)
        if gender_col:
            gen_counts = data[gender_col].value_counts()
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.pie(gen_counts, labels=gen_counts.index, autopct='%1.1f%%',
                    colors=['#3498db', '#e91e63'], startangle=90,
                    wedgeprops=dict(edgecolor='white', linewidth=2))
            ax2.set_title(f"{gender_col} Split", fontweight='bold')
            st.pyplot(fig2, use_container_width=True)
        else:
            st.info("No Gender/Genre column found in your CSV.")
    with col_age:
        st.markdown('<p class="section-title">Age Distribution</p>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        ax3.hist(data['Age'], bins=20, color='#667eea', edgecolor='white', alpha=0.85)
        ax3.set_xlabel("Age")
        ax3.set_ylabel("Count")
        ax3.set_title("Age Histogram", fontweight='bold')
        ax3.grid(axis='y', linestyle='--', alpha=0.4)
        st.pyplot(fig3, use_container_width=True)

# ── TAB 2: Elbow Method ──────────────────────
with tab2:
    st.markdown('<p class="section-title">Finding the Optimal Number of Clusters</p>', unsafe_allow_html=True)
    st.info("The **Elbow Method** plots WCSS vs K. Look for the 'elbow' — the point where adding more clusters gives diminishing returns.")

    wcss_vals = []
    for i in range(1, 11):
        km_e = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        km_e.fit(X)
        wcss_vals.append(km_e.inertia_)

    fig_elbow, ax_e = plt.subplots(figsize=(10, 5))
    ax_e.plot(range(1, 11), wcss_vals, marker='o', color='crimson', linewidth=2.5,
              markersize=9, markerfacecolor='white', markeredgewidth=2.5)
    ax_e.fill_between(range(1, 11), wcss_vals, alpha=0.08, color='crimson')
    ax_e.axvline(x=k_val, color='green', linestyle='--', linewidth=2,
                 label=f'Selected K={k_val}')
    ax_e.set_xlabel("Number of Clusters (K)", fontsize=13)
    ax_e.set_ylabel("WCSS", fontsize=13)
    ax_e.set_title("Elbow Method", fontsize=15, fontweight='bold')
    ax_e.legend(fontsize=12)
    ax_e.set_xticks(range(1, 11))
    ax_e.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig_elbow, use_container_width=True)

    st.markdown('<p class="section-title">WCSS Values Table</p>', unsafe_allow_html=True)
    wcss_df = pd.DataFrame({
        'K': range(1, 11),
        'WCSS': [round(w, 2) for w in wcss_vals],
        'Reduction (%)': ['—'] + [f"{(wcss_vals[i-1]-wcss_vals[i])/wcss_vals[i-1]*100:.1f}%" for i in range(1, 10)]
    })
    st.dataframe(wcss_df, use_container_width=True, hide_index=True)

# ── TAB 3: Clusters ───────────────────────────
with tab3:
    st.markdown(f'<p class="section-title">K-Means Clustering — K={k_val} on {feature_choice}</p>', unsafe_allow_html=True)

    fig_cl, ax_cl = plt.subplots(figsize=(10, 7))
    for i in range(k_val):
        mask = labels == i
        ax_cl.scatter(X[mask, 0], X[mask, 1],
                      s=100, color=COLORS[i], edgecolors='white',
                      linewidths=0.6, alpha=0.85, label=f'Cluster {i+1}')
    ax_cl.scatter(centers[:, 0], centers[:, 1],
                  s=380, marker='X', color='black', zorder=5,
                  edgecolors='white', linewidths=1.8, label='Centroids ✕')
    ax_cl.set_xlabel(x_label, fontsize=13)
    ax_cl.set_ylabel(y_label, fontsize=13)
    ax_cl.set_title(f"Customer Segmentation — K={k_val}", fontsize=15, fontweight='bold')
    ax_cl.legend(fontsize=10, framealpha=0.9)
    ax_cl.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig_cl, use_container_width=True)

    # Cluster centroids table
    st.markdown('<p class="section-title">Cluster Centroids</p>', unsafe_allow_html=True)
    cdf = pd.DataFrame(centers, columns=feat_cols)
    cdf.index = [f"Cluster {i+1}" for i in range(k_val)]
    cdf['Customer Count'] = [int((labels == i).sum()) for i in range(k_val)]
    st.dataframe(cdf.round(2), use_container_width=True)

    # Download clustered data
    st.markdown('<p class="section-title">Download Results</p>', unsafe_allow_html=True)
    csv_out = data_c.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Clustered Dataset (CSV)",
                        csv_out, "Customer_Clusters.csv", "text/csv")

# ── TAB 4: Compare K ─────────────────────────
with tab4:
    st.markdown('<p class="section-title">Compare Multiple K Values</p>', unsafe_allow_html=True)
    if not compare_k:
        st.warning("Select at least one K value from the sidebar.")
    else:
        n_plots = len(compare_k)
        cols_per_row = min(n_plots, 3)
        rows = (n_plots + cols_per_row - 1) // cols_per_row
        fig_cmp, axes_cmp = plt.subplots(rows, cols_per_row,
                                          figsize=(6 * cols_per_row, 5 * rows))
        if n_plots == 1:
            axes_cmp = [[axes_cmp]]
        elif rows == 1:
            axes_cmp = [axes_cmp]

        for idx, k_c in enumerate(sorted(compare_k)):
            r, c = divmod(idx, cols_per_row)
            ax = axes_cmp[r][c]
            km_c = KMeans(n_clusters=k_c, init='k-means++', random_state=42, n_init=10)
            lbl_c = km_c.fit_predict(X)
            for i in range(k_c):
                mask = lbl_c == i
                ax.scatter(X[mask, 0], X[mask, 1], s=70, color=COLORS[i % 10],
                           edgecolors='white', linewidths=0.5, alpha=0.85)
            ax.scatter(km_c.cluster_centers_[:, 0], km_c.cluster_centers_[:, 1],
                       s=260, marker='X', color='black', zorder=5,
                       edgecolors='white', linewidths=1.5)
            ax.set_title(f"K = {k_c}", fontsize=13, fontweight='bold')
            ax.set_xlabel(x_label, fontsize=10)
            ax.set_ylabel(y_label, fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.3)

        # Hide unused axes
        for idx in range(n_plots, rows * cols_per_row):
            r, c = divmod(idx, cols_per_row)
            axes_cmp[r][c].set_visible(False)

        plt.suptitle("K-Means Comparison Across Different K Values",
                     fontsize=15, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_cmp, use_container_width=True)

# ── TAB 5: Cluster Insights ───────────────────
with tab5:
    st.markdown('<p class="section-title">Cluster Summary & Business Insights</p>', unsafe_allow_html=True)

    summary = data_c.groupby('Cluster')[
        ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    ].agg(['mean', 'min', 'max']).round(1)
    summary.columns = [f"{c[0]} ({c[1]})" for c in summary.columns]
    summary['Customer Count'] = data_c['Cluster'].value_counts().sort_index()
    summary.index = [f"Cluster {i+1}" for i in range(k_val)]
    st.dataframe(summary, use_container_width=True)

    # Profiles
    if k_val in CLUSTER_PROFILES:
        st.markdown('<p class="section-title">Cluster Profiles & Business Recommendations</p>', unsafe_allow_html=True)
        profiles = CLUSTER_PROFILES[k_val]
        for i, (emoji, label, tip) in enumerate(profiles[:k_val]):
            bg = COLORS[i] + "22"
            border = COLORS[i]
            st.markdown(f"""
            <div class="cluster-card" style="background:{bg}; border-color:{border};">
                <b>{emoji} Cluster {i+1} — {label}</b><br>
                <span style="color:#555">💡 {tip}</span>
            </div>""", unsafe_allow_html=True)

    # Cluster size pie chart
    st.markdown('<p class="section-title">Cluster Size Distribution</p>', unsafe_allow_html=True)
    counts = data_c['Cluster'].value_counts().sort_index()
    fig_pie, ax_pie = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax_pie.pie(
        counts, labels=[f"Cluster {i+1}" for i in range(k_val)],
        autopct='%1.1f%%', colors=COLORS[:k_val],
        startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(10)
    ax_pie.set_title(f"Customer Distribution across {k_val} Clusters",
                     fontweight='bold', fontsize=13)
    col_pie, col_bar = st.columns(2)
    with col_pie:
        st.pyplot(fig_pie, use_container_width=True)

    # Bar chart
    with col_bar:
        fig_bar, ax_bar = plt.subplots(figsize=(6, 5))
        ax_bar.bar([f"C{i+1}" for i in range(k_val)], counts,
                   color=COLORS[:k_val], edgecolor='white', linewidth=1.5)
        ax_bar.set_xlabel("Cluster", fontsize=12)
        ax_bar.set_ylabel("Number of Customers", fontsize=12)
        ax_bar.set_title("Customers per Cluster", fontweight='bold', fontsize=13)
        ax_bar.grid(axis='y', linestyle='--', alpha=0.4)
        for j, v in enumerate(counts):
            ax_bar.text(j, v + 1, str(v), ha='center', fontsize=11, fontweight='bold')
        st.pyplot(fig_bar, use_container_width=True)

    # Income vs Spending per cluster (box plots)
    st.markdown('<p class="section-title">Income & Spending Distributions per Cluster</p>', unsafe_allow_html=True)
    fig_box, axes_box = plt.subplots(1, 2, figsize=(14, 5))
    groups_income = [data_c[data_c['Cluster'] == i]['Annual Income (k$)'].values for i in range(k_val)]
    groups_spend  = [data_c[data_c['Cluster'] == i]['Spending Score (1-100)'].values for i in range(k_val)]

    bp1 = axes_box[0].boxplot(groups_income, patch_artist=True,
                               medianprops=dict(color='black', linewidth=2))
    bp2 = axes_box[1].boxplot(groups_spend, patch_artist=True,
                               medianprops=dict(color='black', linewidth=2))
    for patch, color in zip(bp1['boxes'], COLORS[:k_val]):
        patch.set_facecolor(color + 'aa')
    for patch, color in zip(bp2['boxes'], COLORS[:k_val]):
        patch.set_facecolor(color + 'aa')

    axes_box[0].set_title("Annual Income by Cluster", fontweight='bold', fontsize=13)
    axes_box[0].set_xlabel("Cluster")
    axes_box[0].set_ylabel("Annual Income (k$)")
    axes_box[0].set_xticklabels([f"C{i+1}" for i in range(k_val)])
    axes_box[0].grid(axis='y', linestyle='--', alpha=0.4)

    axes_box[1].set_title("Spending Score by Cluster", fontweight='bold', fontsize=13)
    axes_box[1].set_xlabel("Cluster")
    axes_box[1].set_ylabel("Spending Score (1-100)")
    axes_box[1].set_xticklabels([f"C{i+1}" for i in range(k_val)])
    axes_box[1].grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    st.pyplot(fig_box, use_container_width=True)

# ── Footer ────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:0.85rem; padding: 0.5rem 0">
    Lab 11 · Unsupervised Learning · K-Means Clustering · Mall Customer Segmentation
</div>
""", unsafe_allow_html=True)