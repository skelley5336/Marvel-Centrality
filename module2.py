import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load dataset

df = pd.read_csv("archive/hero-network.csv")

# Build graph
G = nx.from_pandas_edgelist(df, "hero1", "hero2")

print("Number of heroes:", G.number_of_nodes())
print("Number of connections:", G.number_of_edges())

# measure centrality on a smaller, important subgraph to make it faster
degree_full = dict(G.degree())
top_nodes = [n for n, _ in sorted(degree_full.items(), key=lambda x: x[1], reverse=True)[:200]]
H_central = G.subgraph(top_nodes).copy()

degree = dict(H_central.degree())
pagerank = nx.pagerank(H_central)
betweenness = nx.betweenness_centrality(H_central)

results = pd.DataFrame({
    "hero": list(H_central.nodes()),
    "degree": [degree[n] for n in H_central.nodes()],
    "pagerank": [pagerank[n] for n in H_central.nodes()],
    "betweenness": [betweenness[n] for n in H_central.nodes()]
})

# top 10 important heroes (by PageRank on the important subgraph)
top10 = results.sort_values("pagerank", ascending=False).head(10)

print("\nTop 10 heroes by PageRank:")
print(top10)

top10.to_csv("top10_heroes.csv", index=False)

#bar chart
plt.figure(figsize=(10,5))
plt.bar(range(len(top10)), top10["pagerank"])
plt.xticks(range(len(top10)), top10["hero"], rotation=45, ha="right")
plt.title("Top Marvel Characters by PageRank")
plt.ylabel("PageRank")
plt.tight_layout()
plt.savefig("top10_pagerank.png")
plt.close()

# network visualization: much smaller, readable subgraph
top50 = set(results.sort_values("pagerank", ascending=False).head(50)["hero"])
H = G.subgraph(top50).copy()

pr50 = nx.pagerank(H)
node_sizes = [3000 * pr50[n] for n in H.nodes()]
node_colors = [pr50[n] for n in H.nodes()]

plt.figure(figsize=(10,8))
pos = nx.spring_layout(H, seed=42, k=0.3)
nodes = nx.draw_networkx_nodes(
    H, pos,
    node_size=node_sizes,
    node_color=node_colors,
    cmap=plt.cm.plasma
)
nx.draw_networkx_edges(H, pos, alpha=0.3, width=0.5)

# label only the top 10 by PageRank for readability
top10_labels = {n: n for n, _ in sorted(pr50.items(), key=lambda x: x[1], reverse=True)[:10]}
nx.draw_networkx_labels(H, pos, labels=top10_labels, font_size=8)

plt.colorbar(nodes, label="PageRank")
plt.title("Marvel Character Network (Top 50 by PageRank)")
plt.axis("off")
plt.tight_layout()
plt.savefig("network_graph.png", dpi=300)
plt.close()