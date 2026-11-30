# Assignment 5: Friendship Network Analysis using NetworkX
import networkx as nx
import matplotlib.pyplot as plt

edges = [
    ("Alice", "Bob"),
    ("Alice", "Charlie"),
    ("Bob", "David"),
    ("Charlie", "David"),
    ("David", "Eva"),
    ("Eva", "Frank"),
    ("Charlie", "Frank"),
]

G = nx.Graph()
G.add_edges_from(edges)

plt.figure(figsize=(9, 7))
pos = nx.spring_layout(G, seed=42)

node_colors = ["#FF6B6B" if n in ("Alice", "Frank") else "#4ECDC4" for n in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1200, edgecolors="black", linewidths=2)
nx.draw_networkx_edges(G, pos, edge_color="#555555", width=2.5, style="solid")
nx.draw_networkx_labels(G, pos, font_size=12, font_weight="bold", font_color="white")

plt.title("Student Friendship Network", fontsize=16, fontweight="bold")
plt.legend(
    handles=[
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FF6B6B",
                   markersize=12, label="Alice / Frank (endpoints of interest)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4ECDC4",
                   markersize=12, label="Other students"),
    ],
    loc="lower left", fontsize=10,
)
plt.axis("off")
plt.tight_layout()
plt.show()

print("Total nodes:", G.number_of_nodes())
print("Total edges:", G.number_of_edges())

print("\nDegree of each student:")
for node, deg in sorted(G.degree(), key=lambda x: -x[1]):
    print(f"  {node}: {deg}")

max_deg = max(dict(G.degree()).values())
top = [n for n, d in G.degree() if d == max_deg]
print("\nStudent(s) with the highest number of friends:", ", ".join(top), f"(degree = {max_deg})")

print("\nDirect friendship between Alice and Eva:", G.has_edge("Alice", "Eva"))

path = nx.shortest_path(G, source="Alice", target="Frank")
length = nx.shortest_path_length(G, source="Alice", target="Frank")
print(f"\nShortest path Alice -> Frank: {' -> '.join(path)}")
print(f"Path length (number of edges): {length}")