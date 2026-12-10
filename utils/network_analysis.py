import networkx as nx
import pandas as pd


def generate_network(dataframe: pd.DataFrame, all_proteins: list[str] | None = None) -> nx.Graph:
    """
    Task 3.1: Builds and returns a NetworkX graph from the interaction DataFrame.
    """
    G = nx.Graph()
    if all_proteins:
        G.add_nodes_from(all_proteins)

    for _, row in dataframe.iterrows():
        G.add_edge(
            row["preferredName_A"],
            row["preferredName_B"],
            weight=float(row["score"])
        )
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """
    Task 3.2: Returns the five centrality measures described in Appendix B
    for every protein in the network.
    """
    deg = nx.degree_centrality(network_graph)
    bet = nx.betweenness_centrality(network_graph)
    clo = nx.closeness_centrality(network_graph)
    eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    pgr = nx.pagerank(network_graph)

    rows = []
    for node in network_graph.nodes():
        rows.append({
            "Protein": node,
            "Degree": round(deg[node], 4),
            "Betweenness": round(bet[node], 4),
            "Closeness": round(clo[node], 4),
            "Eigenvector": round(eig[node], 4),
            "PageRank": round(pgr[node], 4)
        })

    df = pd.DataFrame(rows).sort_values(by="Degree", ascending=False).reset_index(drop=True)
    return df