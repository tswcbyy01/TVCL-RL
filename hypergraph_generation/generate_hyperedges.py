import numpy as np
import torch
import networkx as nx
import csv as csv
from collections import namedtuple
import os

# GPU visibility is controlled by the caller's environment.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Generate_Different_Groups_of_Hyperedges:
    def __init__(self, graph_data: namedtuple):
        default_feat = torch.zeros(graph_data.feat_dim, device=device)
        self.default_feat = default_feat
        self.relations = list(graph_data.graph.etypes)
        self.graph = graph_data.graph

        self.features = graph_data.features.to(device)
        self.labels = graph_data.labels.to(device)

        self.train_mask = graph_data.train_mask.to(device)
        self.val_mask = graph_data.val_mask.to(device)
        self.test_mask = graph_data.test_mask.to(device)

        self.train_nid = graph_data.train_nid.to(device)
        self.val_nid = graph_data.val_nid.to(device)
        self.test_nid = graph_data.test_nid.to(device)

        self.train_nid_set = set(self.train_nid.tolist())
        self.val_nid_set = set(self.val_nid.tolist())
        self.test_nid_set = set(self.test_nid.tolist())

    def load_generated_hyperedges(self, graph, args):
        os.makedirs("hyperedge_cache", exist_ok=True)
        print(f"Start generating hyperedges based on Nhop (n={args['Nhop_n']}) ...")
        khop_neigh_dict_rel_1, khop_neigh_dict_rel_2, khop_neigh_dict_rel_3 = self.generate_Khop(graph, n=args["Nhop_n"])

        # save Khop neighbors hyperedges dictionaries for different relations
        torch.save(khop_neigh_dict_rel_1, f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_UPU_{args['dataset']}.pt")
        torch.save(khop_neigh_dict_rel_2, f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_USU_{args['dataset']}.pt")
        torch.save(khop_neigh_dict_rel_3, f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_UVU_{args['dataset']}.pt")

        print(f"Start generating hyperedges based on kNN (k={args['Knn_k']}) ...")
        KNN_dict = self.generate_KNN(graph, k=args["Knn_k"])

        # save hyperdeges based on KNN
        torch.save(KNN_dict, f"hyperedge_cache/kNN_{args['Knn_k']}_hyperedges_{args['dataset']}.pt")

        # print("Start generating hyperedges based on one_hop ...")
        # one_hop_dict_rel_1, one_hop_dict_rel_2, one_hop_dict_rel_3 = self.generate_Khop(graph, n=args['Nhop_n'])
        # torch.save(one_hop_dict_rel_1, f"{args['Nhop_n']}_hop_hyperedges_UPU_{args['dataset']}.pt")
        # torch.save(one_hop_dict_rel_2, f"{args['Nhop_n']}_hop_hyperedges_USU_{args['dataset']}.pt")
        # torch.save(one_hop_dict_rel_3, f"{args['Nhop_n']}_hop_hyperedges_UVU_{args['dataset']}.pt")

        return (
            khop_neigh_dict_rel_1,
            khop_neigh_dict_rel_2,
            khop_neigh_dict_rel_3,
            KNN_dict,
        #     one_hop_dict_rel_1,
        #     one_hop_dict_rel_2,
        #     one_hop_dict_rel_3,
        )

    def calculateLength(self, a, b, spl):
        try:
            return spl[a][b]
        except KeyError:
            return 0

    def calculate_khop_neighbors_matrix(self, graph, k):
        nx_graph = graph.to_networkx()

        # shortest path lenght for each pairs of nodes
        spl = dict(nx.all_pairs_shortest_path_length(nx_graph))

        unique_nodes = list(np.unique(graph.nodes()))
        num_nodes = len(unique_nodes)
        unique_nodes.sort()

        k_matrix = np.zeros((num_nodes, num_nodes))
        for i, row in enumerate(unique_nodes):
            for j, col in enumerate(unique_nodes):
                length = self.calculateLength(row, col, spl)
                if length <= k and length != 0:
                    k_matrix[i, j] = 1
                else:
                    k_matrix[i, j] = 0
        self_loop_matrix = np.eye(num_nodes)
        k_matrix = k_matrix + self_loop_matrix
        k_matrix = torch.tensor(k_matrix)

        return k_matrix

    def calculate_khop_neighbors_matrix_BFS(self, graph, k):
        nx_graph = graph.to_networkx()

        num_nodes = len(nx_graph.nodes())
        khop_matrices = {}
        for i in range(1, k + 1):
            khop_matrix = np.zeros((num_nodes, num_nodes))
            for node in nx_graph.nodes():
                neighbors = set(nx.bfs_tree(nx_graph, node, depth_limit=i).nodes()) - {node}
                for neighbor in neighbors:
                    khop_matrix[node, neighbor] = 1
            khop_matrices[i] = torch.tensor(khop_matrix)

            self_loop_matrix = np.eye(num_nodes)
            khop_matrices[i] = khop_matrices[i] + self_loop_matrix
            khop_matrices[i] = torch.tensor(khop_matrices[i])

        return khop_matrices[k]

    def generate_Khop(self, graph, n):
        rels = graph.etypes
        out = []
        for et in rels:
            sub = graph.edge_type_subgraph([et]).to(device)
            adj = sub.adj_external(scipy_fmt="csr")
            adj_k = adj.copy()
            for _ in range(n - 1):
                adj_k = adj_k.dot(adj)
            adj_k = (adj_k > 0).astype(np.float32)
            d = {}
            for i in range(adj_k.shape[0]):
                neighbors = adj_k[i].nonzero()[1].tolist()
                d[i] = neighbors
            out.append(d)
        return out

    def generate_hyperedges_with_Khop(self, graph, k):
        relations = graph.etypes
        print("relations:", relations, relations[0], relations[1], relations[2])

        print("generate hyperedges with khop neighors for relation:" + relations[0])
        sub_graph_1 = graph.edge_type_subgraph([relations[0]])
        k_matrix_relation_1 = self.calculate_khop_neighbors_matrix(sub_graph_1, k)
        nodes = sub_graph_1.nodes().tolist()
        k_hop_neighbors_relation_1 = {}
        for i, node_id in enumerate(nodes):
            # Get the row corresponding to the current node
            row = k_matrix_relation_1[i]
            # Find the indices where the row has non-zero values (indicating neighbors)
            neighbor_indices = torch.nonzero(row, as_tuple=False).flatten()
            # Convert the neighbor indices to neighbor node IDs
            neighbor_node_ids = [nodes[idx.item()] for idx in neighbor_indices]
            # Store the neighbors in the dictionary
            k_hop_neighbors_relation_1[node_id] = neighbor_node_ids

        print("generate hyperedges with khop neighors for relation:" + relations[1])
        sub_graph_2 = graph.edge_type_subgraph([relations[1]])
        k_matrix_relation_2 = self.calculate_khop_neighbors_matrix(sub_graph_2, k)
        nodes = sub_graph_2.nodes().tolist()
        k_hop_neighbors_relation_2 = {}
        for i, node_id in enumerate(nodes):
            # Get the row corresponding to the current node
            row = k_matrix_relation_2[i]
            # Find the indices where the row has non-zero values (indicating neighbors)
            neighbor_indices = torch.nonzero(row, as_tuple=False).flatten()
            # Convert the neighbor indices to neighbor node IDs
            neighbor_node_ids = [nodes[idx.item()] for idx in neighbor_indices]
            # Store the neighbors in the dictionary
            k_hop_neighbors_relation_2[node_id] = neighbor_node_ids

        print("generate hyperedges with khop neighors for relation:" + relations[2])
        sub_graph_3 = graph.edge_type_subgraph([relations[2]])
        k_matrix_relation_3 = self.calculate_khop_neighbors_matrix(sub_graph_3, k)
        nodes = sub_graph_3.nodes().tolist()
        k_hop_neighbors_relation_3 = {}
        for i, node_id in enumerate(nodes):
            # Get the row corresponding to the current node
            row = k_matrix_relation_3[i]
            # Find the indices where the row has non-zero values (indicating neighbors)
            neighbor_indices = torch.nonzero(row, as_tuple=False).flatten()
            # Convert the neighbor indices to neighbor node IDs
            neighbor_node_ids = [nodes[idx.item()] for idx in neighbor_indices]
            # Store the neighbors in the dictionary
            k_hop_neighbors_relation_3[node_id] = neighbor_node_ids

        return k_hop_neighbors_relation_1, k_hop_neighbors_relation_2, k_hop_neighbors_relation_3

    def Eu_dis(self, x):
        """
        Calculate the distance among each raw of x
        :param x: N X D
                    N: the object number
                    D: Dimension of the feature
        :return: N X N distance matrix
        """
        x = np.mat(x)
        aa = np.sum(np.multiply(x, x), 1)
        ab = x * x.T
        dist_mat = aa + aa.T - 2 * ab
        dist_mat[dist_mat < 0] = 0
        dist_mat = np.sqrt(dist_mat)
        dist_mat = np.maximum(dist_mat, dist_mat.T)
        return dist_mat

    def construct_hyperedges_with_KNN_from_distance(self, dis_mat, k):
        num_nodes = dis_mat.shape[0]
        dic = {}
        for idx in range(num_nodes):
            dis_vec = dis_mat[idx]
            nearest_idx = np.array(np.argsort(dis_vec)).squeeze()

            # select K nearest neighbors for each individual node based on the pair-wise calculated Euclidian distance
            nearest_idx = nearest_idx.tolist()[0 : k + 1]
            # create hyperedges dictionary
            dic[idx] = nearest_idx
        return dic


    def generate_KNN(self, graph, k, batch_size=10240):
        # 内存溢出，batch_size分批量计算
        X = graph.ndata["feature"].to(device)
        num_nodes = X.shape[0]
        norm_sq = torch.sum(X**2, dim=1, keepdim=True)
        knn_dict = {}

        # 按批次切分
        for start in range(0, num_nodes, batch_size):
            end = min(start + batch_size, num_nodes)
            batch_X = X[start:end]  # [B, D]
            batch_norm_sq = norm_sq[start:end]  # [B, 1]

            # 批量计算当前批次所有节点与全图的距离 [B, N]
            dist_sq = batch_norm_sq + norm_sq.t() - 2 * torch.matmul(batch_X, X.t())
            dist_sq = dist_sq.clamp(min=0.0)

            # 批量取 TopK
            _, batch_idx = dist_sq.topk(k + 1, dim=1, largest=False)

            # 写入字典
            for local_idx, global_idx in enumerate(batch_idx):
                global_node_id = start + local_idx
                knn_dict[global_node_id] = global_idx.cpu().tolist()

        return knn_dict

    def generate_hyperedges_with_KNN(self, graph):
        """
        init multi-scale hypergraph Vertex-Edge matrix from original node feature matrix
        :param X: N_object x feature_number
        :param K_neigs: the number of neighbor expansion
        :param split_diff_scale: whether split hyperedge group at different neighbor scale
        :param is_probH: prob Vertex-Edge matrix or binary
        :param m_prob: prob
        :return: N_object x N_hyperedge
        """
        X = graph.ndata["feature"]
        dis_mat = self.Eu_dis(X)
        dict_2 = self.construct_hyperedges_with_KNN_from_distance(dis_mat, k=5)
        return dict_2


