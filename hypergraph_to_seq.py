import argparse
import torch
from tqdm import tqdm
import math
from collections import namedtuple
import data_preparation
import torch.nn.functional as F

import os
# GPU visibility is controlled by the caller's environment.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Hypergraph_to_Sequence_Generator:
    def __init__(self, graph_data: namedtuple):
        self.graph = graph_data.graph
        self.relations = list(graph_data.graph.etypes)
        self.features = graph_data.features.to(device)
        self.labels = graph_data.labels.to(device)
        self.n_groups = graph_data.n_classes + 1
        self.train_nid = graph_data.train_nid.to(device)
        self.val_nid = graph_data.val_nid.to(device)
        self.test_nid = graph_data.test_nid.to(device)
        self.train_nid_set = set(self.train_nid.tolist())
        self.val_nid_set = set(self.val_nid.tolist())
        self.test_nid_set = set(self.test_nid.tolist())

    def sequence_loader(
        self,
        nids: torch.Tensor,
        khop_neigh_dict_rel_1,
        khop_neigh_dict_rel_2,
        khop_neigh_dict_rel_3,
        one_hop_neigh_dict_rel_1,
        one_hop_neigh_dict_rel_2,
        one_hop_neigh_dict_rel_3,
        KNN_dict,
        args
    ):
        grp_feat_list = []
        nids = nids.to(device)
        for nid in tqdm(nids):
            agg_feat = []
            nid = nid.item()
            # print("node number:", nid)
            knn_nid = KNN_dict.get(nid, [])
            knn_agg_feat = self.knn_feat_aggregation(knn_nid)
            center_feat = self.features[nid]

            # get the khop neighbors list for a single node (nid) under different relations
            khop_neighbor_list_rel_1 = khop_neigh_dict_rel_1.get(nid)
            khop_neighbor_list_rel_2 = khop_neigh_dict_rel_2.get(nid)
            khop_neighbor_list_rel_3 = khop_neigh_dict_rel_3.get(nid)

            # get the one_hop neighbors list for a single node (nid) under different relations
            one_hop_neighbor_list_rel_1 = one_hop_neigh_dict_rel_1.get(nid)
            one_hop_neighbor_list_rel_2 = one_hop_neigh_dict_rel_2.get(nid)
            one_hop_neighbor_list_rel_3 = one_hop_neigh_dict_rel_3.get(nid)

            agg_feat.append(self.group_aggregation(nid, khop_neighbor_list_rel_1, one_hop_neighbor_list_rel_1))
            agg_feat.append(self.group_aggregation(nid, khop_neighbor_list_rel_2, one_hop_neighbor_list_rel_2))
            agg_feat.append(self.group_aggregation(nid, khop_neighbor_list_rel_3, one_hop_neighbor_list_rel_3))

            # dimension:  (([n_relations*(2 * (n_classes))] + 1 + 1), E)
            # dimension:  ([number of relations * (Khop_based group aggregation + one_hop_based group aggregation)] + KNN-based aggregation + self_features) * E
            hop_agg_feat = torch.cat(agg_feat, dim=0)
            grp_feat = torch.cat([hop_agg_feat, knn_agg_feat.unsqueeze(0), center_feat.unsqueeze(0)], dim=0)
            grp_feat_list.append(grp_feat)

        final_seq_feats = torch.stack(grp_feat_list, dim=0)
        print("final shape of final_seq_feats", final_seq_feats.shape)
        # print("final output of sequence_loader", final_seq_feats)
        output_dir = args.get("save_dir", "./data/sequential_data")
        os.makedirs(output_dir, exist_ok=True)
        output_name = f"seq_features_{args['dataset']}_one_Plus_{args['Nhop_n']}_hop_{args['Knn_k']}_knn.pt"
        torch.save(final_seq_feats, os.path.join(output_dir, output_name))

        return final_seq_feats

    def group_aggregation(self, nid, khop_neighbor_list, one_hop_neighbor_list):
        center_feat = self.features[nid]
        if len(khop_neighbor_list) == 1:
            khop_agg_feat = torch.stack([center_feat, center_feat], dim=0)
        else:
            khop_nb_set = set(khop_neighbor_list)  # 去重
            khop_pos_nid, khop_neg_nid = self.pos_neg_split(nid, khop_nb_set)
            h_0 = self.feat_aggregation(khop_neg_nid, center_feat)
            h_1 = self.feat_aggregation(khop_pos_nid, center_feat)
            khop_agg_feat = torch.stack([h_0, h_1], dim=0)

        if len(one_hop_neighbor_list) == 1:
            one_hop_agg_feat = torch.stack([center_feat, center_feat], dim=0)
        else:
            one_hop_nb_set = set(one_hop_neighbor_list)
            one_hop_pos_nid, one_hop_neg_nid = self.pos_neg_split(nid, one_hop_nb_set)
            h_0 = self.feat_aggregation(one_hop_neg_nid, center_feat)
            h_1 = self.feat_aggregation(one_hop_pos_nid, center_feat)
            one_hop_agg_feat = torch.stack([h_0, h_1], dim=0)
        # generating the sequence of khop and one-hop aggregated features
        feat_sequence = torch.cat([khop_agg_feat, one_hop_agg_feat], dim=0)
        return feat_sequence

    def feat_aggregation(self, nids, center_feat):
        if len(nids) == 0:
            return center_feat
        else:
            long_nids = torch.tensor(nids, dtype=torch.int64, device=device)
            feats = torch.index_select(self.features, dim=0, index=long_nids)
            feats = torch.mean(feats, dim=0)
            feats = feats * (1 / math.sqrt(long_nids.shape[0]))

            return feats

    def knn_feat_aggregation(self, nids):
        long_nids = torch.tensor(nids, dtype=torch.int64, device=device)
        feats = torch.index_select(self.features, dim=0, index=long_nids)
        feats = torch.mean(feats, dim=0)
        feats = feats * (1 / math.sqrt(long_nids.shape[0]))
        return feats


    # RUN in GPU
    def pos_neg_split(self, nid, nb_set):
        target_feat = self.features[nid]
        nb_list = list(nb_set)
        if not nb_list:
            return [], []
        # 邻居ID转GPU张量
        nb_tensor = torch.tensor(nb_list, dtype=torch.int64, device=device)
        nb_feats = torch.index_select(self.features, dim=0, index=nb_tensor)
        # 批量计算余弦相似度
        sim = F.cosine_similarity(target_feat.unsqueeze(0), nb_feats, dim=1)
        threshold = 0.5
        # 掩码划分正负样本
        pos_mask = sim >= threshold
        neg_mask = sim < threshold
        # 转回节点ID列表
        pos_nids = [nb_list[i] for i in torch.where(pos_mask)[0].cpu().tolist()]
        neg_nids = [nb_list[i] for i in torch.where(neg_mask)[0].cpu().tolist()]
        return pos_nids, neg_nids
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="data_preparation")
    parser.add_argument("--dataset", type=str, default="yelp", help="Dataset name, [amazon, yelp]")
    parser.add_argument("--train_size", type=float, default=0.4, help="Train size of nodes.")
    parser.add_argument("--val_size", type=float, default=0.1, help="Val size of nodes.")
    parser.add_argument("--seed", type=int, default=717, help="Collecting neighbots in n hops.")
    parser.add_argument("--norm_feat", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--grp_norm", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--force_reload", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--add_self_loop", action="store_true", default=False, help="add self-loop to all the nodes")
    parser.add_argument("--fanouts", type=int, default=[-1], nargs="+", help="Sampling neighbors, default [-1] means full neighbors")
    parser.add_argument("--base_dir", type=str, default="~/.dgl", help="Directory for loading graph data.")
    parser.add_argument("--save_dir", type=str, default="./data/sequential_data", help="Directory for saving the processed sequence data.")
    parser.add_argument("--Nhop_n", type=int, default=2, help="n hop of the node.")
    parser.add_argument("--Knn_k", type=int, default=3, help="k neighbor of the node.")
    args = vars(parser.parse_args())
    print(args)

    data, graph = data_preparation.prepare_data(args)
    # print(data)
    nids = data.graph.nodes()

    ### load hyperedges
    khop_hyperedges_RSR_YelpChi = torch.load(f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_UPU_{args['dataset']}.pt")
    khop_hyperedges_RTR_YelpChi = torch.load(f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_USU_{args['dataset']}.pt")
    khop_hyperedges_RUR_YelpChi = torch.load(f"hyperedge_cache/{args['Nhop_n']}_hop_hyperedges_UVU_{args['dataset']}.pt")
    one_hop_hyperedges_RSR_YelpChi = torch.load(f"hyperedge_cache/1_hop_hyperedges_UPU_{args['dataset']}.pt")
    one_hop_hyperedges_RTR_YelpChi = torch.load(f"hyperedge_cache/1_hop_hyperedges_USU_{args['dataset']}.pt")
    one_hop_hyperedges_RUR_YelpChi = torch.load(f"hyperedge_cache/1_hop_hyperedges_UVU_{args['dataset']}.pt")
    kNN_hyperedges_YelpChi = torch.load(f"hyperedge_cache/kNN_{args['Knn_k']}_hyperedges_{args['dataset']}.pt")

    HTSG = Hypergraph_to_Sequence_Generator(data)
    final_seq_features = HTSG.sequence_loader(
        nids,
        khop_hyperedges_RSR_YelpChi,
        khop_hyperedges_RTR_YelpChi,
        khop_hyperedges_RUR_YelpChi,
        one_hop_hyperedges_RSR_YelpChi,
        one_hop_hyperedges_RTR_YelpChi,
        one_hop_hyperedges_RUR_YelpChi,
        kNN_hyperedges_YelpChi,
        args
    )
    print("final_seq_features:", final_seq_features, final_seq_features.shape)
