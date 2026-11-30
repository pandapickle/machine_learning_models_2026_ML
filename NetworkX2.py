# Assignment 6: Telecom Tower Network Analysis using NetworkX
import networkx as nx
import matplotlib.pyplot as plt

edges = [
    ("T1", "T2"),
    ("T1", "T3"),
    ("T2", "T4"),
    ("T3", "T4"),
    ("T4", "T5"),
    ("T5", "T6"),
    ("T3", "T6"),
    ("T6", "T7"),
    ("T2", "T7"),
]

G = nx.Graph()
G.add_edges_from(edges)

deg_cent = nx.degree_centrality(G)
btw_cent = nx.betweenness_centrality(G)
clo_cent = nx.closeness_centrality(G)

print("Total nodes:", G.number_of_nodes())
print("Total edges:", G.number_of_edges())

print("\nDegree of each tower:")
for node, deg in sorted(G.degree(), key=lambda x: (-x[1], x[0])):
    print(f"  {node}: {deg}")

max_deg = max(dict(G.degree()).values())
top = sorted([n for n, d in G.degree() if d == max_deg])
print("\nTower(s) with highest degree:", ", ".join(top), f"(degree = {max_deg})")

path = nx.shortest_path(G, source="T1", target="T7")
print(f"\nShortest path T1 -> T7: {' -> '.join(path)}")
print(f"Path length (edges): {nx.shortest_path_length(G, source='T1', target='T7')}")

print("\nCentrality measures:")
print(f"{'Tower':<8}{'Degree':<10}{'Betweenness':<14}{'Closeness':<10}")
for node in sorted(G.nodes()):
    print(f"{node:<8}{deg_cent[node]:<10.4f}{btw_cent[node]:<14.4f}{clo_cent[node]:<10.4f}")

is_connected = nx.is_connected(G)
print("\nIs the network fully connected?", is_connected)
if not is_connected:
    print("Number of connected components:", nx.number_connected_components(G))

hub = max(btw_cent, key=btw_cent.get)
print(f"\nTower with highest betweenness centrality: {hub} ({btw_cent[hub]:.4f})")

plt.figure(figsize=(10, 7))
pos = nx.spring_layout(G, seed=7)

node_sizes = [2200 if n == hub else 1100 for n in G.nodes()]
node_colors = ["#E63946" if n == hub else "#457B9D" for n in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                       edgecolors="black", linewidths=2)
nx.draw_networkx_edges(G, pos, edge_color="#888888", width=2.5)
nx.draw_networkx_labels(G, pos, font_size=11, font_weight="bold", font_color="white")

plt.title("Telecom Tower Network (Red = Highest Betweenness Hub)", fontsize=15, fontweight="bold")
plt.legend(
    handles=[
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E63946",
                   markersize=16, label=f"Highest betweenness hub ({hub})"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#457B9D",
                   markersize=12, label="Other towers"),
    ],
    loc="lower left", fontsize=10,
)
plt.axis("off")
plt.tight_layout()
plt.show()