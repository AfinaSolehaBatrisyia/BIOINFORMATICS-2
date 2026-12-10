import os
import json
import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from utils.network_analysis import generate_network, get_centralities

st.set_page_config(page_title="Assignment 1: Conservation vs Connectivity", layout="wide")

st.title("Assignment 1: Are Well-Connected Proteins Well Conserved?")
st.markdown("**Seed Protein:** `CASP3` (Caspase-3) | **Species:** *Homo sapiens* (`9606`) | **STRING Cut-off:** $\ge 0.70$")

DATASET_PATH = os.path.join("data", "CASP3_dataset.json")
MSA_PATH = os.path.join("data", "CASP3_msa_results.json")

if not os.path.exists(DATASET_PATH) or not os.path.exists(MSA_PATH):
    st.error("Cached data files not found! Run `python utils/data_fetcher.py` and `python utils/alignment.py` first.")
    st.stop()

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

with open(MSA_PATH, "r", encoding="utf-8") as f:
    msa_results = json.load(f)

st.success(f"Running in offline mode using cached STRING & UniProt data retrieved on **{dataset['retrieval_date']}**.")


# 1. PPI DATA INFORMATION & NETWORK VISUALIZATION

st.header("1. Protein-Protein Interaction (PPI) Network")

edges_df = pd.DataFrame(dataset["network_edges"])
proteins_list = dataset["proteins"]
G = generate_network(edges_df, all_proteins=proteins_list)

col_table, col_graph = st.columns([1.1, 1])

with col_table:
    m1, m2 = st.columns(2)
    m1.metric("Number of Nodes (Proteins)", G.number_of_nodes())
    m2.metric("Number of Edges (Score ≥ 0.7)", G.number_of_edges())

    display_edges = edges_df[["preferredName_A", "preferredName_B", "score", "escore", "dscore", "tscore"]].rename(
        columns={
            "preferredName_A": "Protein A",
            "preferredName_B": "Protein B",
            "score": "Combined Score",
            "escore": "Experimental",
            "dscore": "Database",
            "tscore": "Text Mining"
        }
    )
    st.dataframe(display_edges, use_container_width=True, height=340)

with col_graph:
    fig_net, ax_net = plt.subplots(figsize=(6.5, 5.2))
    pos = nx.spring_layout(G, seed=42, k=0.65)
    node_colors = ["#ff4b4b" if n == dataset["seed"] else "#4da6ff" for n in G.nodes()]
    node_sizes = [950 if n == dataset["seed"] else 650 for n in G.nodes()]

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color=node_colors,
        node_size=node_sizes,
        font_size=8,
        font_weight="bold",
        edge_color="#b0b0b0",
        width=1.3,
        ax=ax_net
    )
    ax_net.set_title("CASP3 21-Protein Subnetwork (Seed in Red)", fontsize=11, fontweight="bold")
    st.pyplot(fig_net)


# 2. CENTRALITY MEASURES

st.header("2. Network Centrality Measures")

cent_df = get_centralities(G)
st.dataframe(
    cent_df.style.highlight_max(
        axis=0,
        subset=["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"],
        color="#d4edda"
    ),
    use_container_width=True
)

top_deg = cent_df.loc[cent_df["Degree"].idxmax(), "Protein"]
top_bet = cent_df.loc[cent_df["Betweenness"].idxmax(), "Protein"]
top_eig = cent_df.loc[cent_df["Eigenvector"].idxmax(), "Protein"]

st.info(
    f"**Network Interpretation:** **{top_deg}** has the highest Degree centrality (primary hub), "
    f"**{top_bet}** leads in Betweenness centrality (main bridge connecting sub-modules), and "
    f"**{top_eig}** ranks highest in Eigenvector centrality (strongly embedded within well-connected apoptotic partners)."
)


# 3. MULTIPLE SEQUENCE ALIGNMENT & CONSERVATION

st.header("3. Multiple Sequence Alignment & Conservation")

selected_protein = st.selectbox("Choose a protein family to inspect its alignment and conservation:", proteins_list)
prot_data = msa_results[selected_protein]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Species Aligned", prot_data["num_species"])
c2.metric("Alignment Length", f"{prot_data['alignment_length']} aa")
c3.metric("Sum-of-Pairs (SP) Score", f"{prot_data['sp_score']:,}")
c4.metric("Mean Conservation", f"{prot_data['mean_conservation']:.4f} bits")


fasta_lines = []
for lbl, seq in zip(prot_data["labels"], prot_data["aligned_sequences"]):
    fasta_lines.append(f">{lbl}\n{seq}")
st.text_area("Centre-Star Multiple Sequence Alignment (FASTA)", "\n".join(fasta_lines), height=200)


per_col = [val if val is not None else 0.0 for val in prot_data["per_column_conservation"]]
fig_cons, ax_cons = plt.subplots(figsize=(11, 2.8))
ax_cons.bar(range(1, len(per_col) + 1), per_col, color="#2b8cbe", width=1.0)
ax_cons.axhline(prot_data["mean_conservation"], color="#e34a33", linestyle="--", linewidth=1.2, label=f"Mean ({prot_data['mean_conservation']:.2f} bits)")
ax_cons.set_xlim(1, len(per_col))
ax_cons.set_ylim(0, 4.5)
ax_cons.set_xlabel("Alignment Column Position")
ax_cons.set_ylabel("Conservation (bits)")
ax_cons.set_title(f"Per-Column Conservation Profile for {selected_protein} (Columns >50% gaps shown as 0)")
ax_cons.legend(loc="upper right")
st.pyplot(fig_cons)


# 4. ANALYSIS & BIOLOGICAL INTERPRETATION

st.header("4. Connectivity vs. Conservation Analysis")

cons_summary = pd.DataFrame([
    {"Protein": p, "Mean_Conservation": msa_results[p]["mean_conservation"]}
    for p in proteins_list
])
analysis_df = pd.merge(cent_df, cons_summary, on="Protein")

chosen_centrality = st.selectbox(
    "Select Centrality Measure for Scatter Plot:",
    ["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]
)

col_scatter, col_spearman = st.columns([1.2, 1])

with col_scatter:
    fig_sc, ax_sc = plt.subplots(figsize=(6.2, 4.3))
    ax_sc.scatter(analysis_df[chosen_centrality], analysis_df["Mean_Conservation"], color="#1f77b4", s=65, alpha=0.85)
    for _, row in analysis_df.iterrows():
        ax_sc.annotate(
            row["Protein"],
            (row[chosen_centrality], row["Mean_Conservation"]),
            fontsize=7.5,
            xytext=(4, 3),
            textcoords="offset points"
        )
    ax_sc.set_xlabel(f"{chosen_centrality} Centrality")
    ax_sc.set_ylabel("Mean Sequence Conservation (bits)")
    ax_sc.set_title(f"Sequence Conservation vs. {chosen_centrality} Centrality (n = 21)")
    ax_sc.grid(True, linestyle=":", alpha=0.5)
    st.pyplot(fig_sc)

with col_spearman:
    st.subheader("Spearman Rank Correlation")
    corr_results = []
    for metric in ["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]:
        rho, p_val = spearmanr(analysis_df[metric], analysis_df["Mean_Conservation"])
        corr_results.append({
            "Centrality Measure": metric,
            "Spearman ρ": round(float(rho), 4),
            "p-value": round(float(p_val), 4)
        })
    corr_df = pd.DataFrame(corr_results)
    st.table(corr_df)

st.subheader("Answer to the Biologist's Question")
st.write(
    "**No.** Within the **CASP3** subnetwork ($n = 21$, $92$ edges), well-connected proteins are **not** significantly more conserved. "
    "All five centrality metrics show very weak, statistically non-significant positive correlations with mean sequence conservation: "
    "PageRank ($\\rho = 0.1390, p = 0.5480$), Degree ($\\rho = 0.1182, p = 0.6099$), Closeness ($\\rho = 0.1182, p = 0.6099$), "
    "Betweenness ($\\rho = 0.0715, p = 0.7580$), and Eigenvector ($\\rho = 0.0299, p = 0.8977$). For instance, peripheral proteins like "
    "PAK2 ($4.30$ bits) and ACTB ($4.32$ bits) are more conserved across species than the central hub CASP3 ($3.85$ bits).\n\n"
    "**Two reasons this trend may not hold in general:**\n"
    "1. **Ego-Network Sampling Bias:** Restricting the graph to CASP3 and its top 20 partners truncates the global human interactome, artificially lowering the degree of peripheral proteins that act as major hubs elsewhere.\n"
    "2. **Intrinsically Disordered Regions (IDRs):** Many signaling hubs bind diverse partners via flexible IDRs and short linear motifs that tolerate mutations faster than rigid globular enzymes, decoupling connectivity from whole-sequence conservation."
)