import csv
import time
import numpy as np
from scipy.sparse import csr_matrix
import networkx as nx
import matplotlib.pyplot as plt


class PageRankEngine:
    def __init__(self, damping_factor=0.85, max_iter=200, tol=1e-8):
        self.d = damping_factor
        self.max_iter = max_iter
        self.tol = tol
        self.nodes = []
        self.node_to_idx = {}
        self.matrix = None
        self.dangling_mask = None
        self.ranks = None
        self.iterations = 0
        self.runtime = 0.0

    def load_edges_from_csv(self, file_path):
        edges = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            required_columns = {"source", "target", "weight"}
            if not required_columns.issubset(reader.fieldnames):
                raise ValueError(
                    "CSV must contain these columns: source, target, weight"
                )

            for row in reader:
                source = row["source"].strip()
                target = row["target"].strip()
                weight = float(row["weight"])

                if not source or not target:
                    continue

                if weight <= 0:
                    raise ValueError(
                        f"Weight must be positive. Invalid row: {row}"
                    )

                edges.append((source, target, weight))

        if not edges:
            raise ValueError("No valid edges were found in the CSV file.")

        return edges

    def build_from_edges(self, edges):
        raw_nodes = set()
        for source, target, _ in edges:
            raw_nodes.add(source)
            raw_nodes.add(target)

        self.nodes = sorted(raw_nodes)
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        n = len(self.nodes)

        rows = []
        cols = []
        data = []
        out_degree = np.zeros(n, dtype=float)

        for source, target, weight in edges:
            u = self.node_to_idx[source]
            v = self.node_to_idx[target]

            rows.append(v)
            cols.append(u)
            data.append(weight)
            out_degree[u] += weight

        weighted_adj = csr_matrix((data, (rows, cols)), shape=(n, n))

        inv_out_degree = np.zeros(n, dtype=float)
        nonzero_mask = out_degree > 0
        inv_out_degree[nonzero_mask] = 1.0 / out_degree[nonzero_mask]

        normalization = csr_matrix(
            (inv_out_degree, (range(n), range(n))),
            shape=(n, n)
        )

        self.matrix = weighted_adj @ normalization
        self.dangling_mask = out_degree == 0

    def run(self):
        if self.matrix is None:
            raise ValueError("Graph is not built. Load data and build the graph first.")

        n = len(self.nodes)
        rank = np.ones(n, dtype=float) / n
        start_time = time.time()

        for i in range(self.max_iter):
            prev_rank = rank.copy()

            dangling_mass = prev_rank[self.dangling_mask].sum()

            rank = (
                self.d * (self.matrix @ prev_rank)
                + ((1 - self.d) + self.d * dangling_mass) / n
            )

            if np.linalg.norm(rank - prev_rank, 1) < self.tol:
                self.iterations = i + 1
                break
        else:
            self.iterations = self.max_iter

        rank = rank / rank.sum()
        self.runtime = time.time() - start_time
        self.ranks = dict(zip(self.nodes, rank))

        return self.ranks

    def visualize_graph(self, file_path, output_image="pagerank_graph.png"):
        if self.ranks is None:
            raise ValueError("Run the algorithm first.")

        graph = nx.DiGraph()

        with open(file_path, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                source = row["source"].strip()
                target = row["target"].strip()
                weight = float(row["weight"])
                graph.add_edge(source, target, weight=weight)

        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(graph, seed=42)

        node_sizes = [3000 * self.ranks.get(node, 0) + 300 for node in graph.nodes()]
        edge_widths = [graph[u][v]["weight"] for u, v in graph.edges()]

        node_colors = []
        for node in graph.nodes():
            if "brand" in node.lower():
                node_colors.append("orange")
            else:
                node_colors.append("skyblue")

        nx.draw_networkx_nodes(
            graph,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            alpha=0.9
        )

        nx.draw_networkx_edges(
            graph,
            pos,
            width=edge_widths,
            edge_color="gray",
            arrows=True,
            arrowsize=20,
            alpha=0.6
        )

        nx.draw_networkx_labels(
            graph,
            pos,
            font_size=10,
            font_family="sans-serif"
        )

        edge_labels = {
            (u, v): graph[u][v]["weight"] for u, v in graph.edges()
        }
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=8
        )

        plt.title("Instagram-like Network with PageRank Centrality")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_image, dpi=300)
        plt.show()

    def get_sorted_ranks(self):
        if self.ranks is None:
            raise ValueError("Run the algorithm first.")

        return sorted(self.ranks.items(), key=lambda item: item[1], reverse=True)

    def print_results(self):
        results = self.get_sorted_ranks()

        print(f"Converged in {self.iterations} iterations")
        print(f"Runtime: {self.runtime:.6f} seconds")
        print("\nPageRank Centrality Results")
        print("-" * 35)

        for node, score in results:
            print(f"{node:<12} {score:.6f}")


if __name__ == "__main__":
    engine = PageRankEngine(damping_factor=0.85, max_iter=200, tol=1e-8)

    edges = engine.load_edges_from_csv("reaction.csv")
    engine.build_from_edges(edges)
    engine.run()
    engine.print_results()
    engine.visualize_graph("reaction.csv")

