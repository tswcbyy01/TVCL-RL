import os
import argparse
import dgl
import torch
import numpy as np
from collections import namedtuple
from data import fraud_dataset, data_helper
from hypergraph_generation import generate_hyperedges

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"当前计算设备: {device}")


def load_data(
    dataset_name="yelp", raw_dir="~/.dgl/", train_size=0.4, val_size=0.1, seed=717, norm=True, force_reload=False, verbose=True
) -> dict:
    """Loading dataset from dgl's FraudDataset."""
    if dataset_name in ["amazon", "yelp"]:
        fraud_data = fraud_dataset.FraudDataset(
            dataset_name, raw_dir=raw_dir, train_size=train_size, val_size=val_size,
            random_seed=seed, force_reload=force_reload
        )

    g = fraud_data[0].to(device)
    # Feature tensor dtpye is float64, change it to float32
    if norm:
        h = data_helper.row_normalize(g.ndata["feature"], dtype=np.float32)
        g.ndata["feature"] = torch.from_numpy(h).to(device)
    else:
        g.ndata["feature"] = g.ndata["feature"].float().to(device)
    # 标签也显式放到GPU
    g.ndata["label"] = g.ndata["label"].to(device)
    # 掩码张量放到GPU
    g.ndata["train_mask"] = g.ndata["train_mask"].to(device)
    g.ndata["val_mask"] = g.ndata["val_mask"].to(device)
    g.ndata["test_mask"] = g.ndata["test_mask"].to(device)
    return g


def prepare_data(args, add_self_loop=False):
    add_self_loop = add_self_loop or args.get("add_self_loop", False)
    g = load_data(
        dataset_name=args["dataset"],
        raw_dir=args["base_dir"],
        train_size=args["train_size"],
        val_size=args["val_size"],
        seed=args["seed"],
        norm=args["norm_feat"],
        force_reload=args["force_reload"],
    )

    relations = list(g.etypes)
    if add_self_loop is True:
        for etype in relations:
            g = dgl.remove_self_loop(g, etype=etype)
            g = dgl.add_self_loop(g, etype=etype)
        print("add self-loop for ", g)

    # Processing mask
    train_mask = g.ndata["train_mask"]
    val_mask = g.ndata["val_mask"]
    test_mask = g.ndata["test_mask"]
    train_nid = torch.nonzero(train_mask, as_tuple=True)[0].to(device)
    val_nid = torch.nonzero(val_mask, as_tuple=True)[0].to(device)
    test_nid = torch.nonzero(test_mask, as_tuple=True)[0].to(device)

    # Processing features and labels
    n_classes = 2
    n_relations = len(g.etypes)
    features = g.ndata["feature"]
    feat_dim = features.shape[1]
    labels = g.ndata["label"].squeeze().long().to(device)

    print(
        f"[Global] Dataset <{args['dataset']}> Overview\n"
        f"\tEntire (postive/total) {torch.sum(labels):>6} / {labels.shape[0]:<6}\n"
        f"\tTrain  (postive/total) {torch.sum(labels[train_nid]):>6} / {labels[train_nid].shape[0]:<6}\n"
        f"\tValid  (postive/total) {torch.sum(labels[val_nid]):>6} / {labels[val_nid].shape[0]:<6}\n"
        f"\tTest   (postive/total) {torch.sum(labels[test_nid]):>6} / {labels[test_nid].shape[0]:<6}\n"
    )

    Datatype = namedtuple(
        "GraphData",
        [
            "graph",
            "features",
            "labels",
            "train_mask",
            "train_nid",
            "val_mask",
            "val_nid",
            "test_mask",
            "test_nid",
            "n_classes",
            "feat_dim",
            "n_relations",
        ],
    )
    graph_data = Datatype(
        graph=g,
        features=features,
        labels=labels,
        train_mask=train_mask,
        train_nid=train_nid,
        val_mask=val_mask,
        val_nid=val_nid,
        test_mask=test_mask,
        test_nid=test_nid,
        n_classes=n_classes,
        feat_dim=feat_dim,
        n_relations=n_relations,
    )
    return graph_data, g


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="data_preparation")
    parser.add_argument("--dataset", type=str, default="amazon", help="Dataset name, [amazon, yelp]")
    parser.add_argument("--train_size", type=float, default=0.4, help="Train size of nodes.")
    parser.add_argument("--val_size", type=float, default=0.1, help="Val size of nodes.")
    parser.add_argument("--seed", type=int, default=717, help="Collecting neighbots in n hops.")
    parser.add_argument("--norm_feat", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--grp_norm", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--force_reload", action="store_true", default=False, help="Using group norm, default False")
    parser.add_argument("--add_self_loop", action="store_true", default=False, help="add self-loop to all the nodes")
    parser.add_argument("--fanouts", type=int, default=[-1], nargs="+", help="Sampling neighbors, default [-1] means full neighbors")
    parser.add_argument("--base_dir", type=str, default="~/.dgl", help="Directory for loading graph data.")
    parser.add_argument("--save_dir", type=str, default="seq_data", help="Directory for saving the processed sequence data.")
    parser.add_argument("--Nhop_n", type=int, default=4, help="n hop of the node.")
    parser.add_argument("--Knn_k", type=int, default=5, help="k neighbor of the node.")
    args = vars(parser.parse_args())
    print(args)
    data, graph = prepare_data(args)
    # print(data)

    generated_hyperedges = generate_hyperedges.Generate_Different_Groups_of_Hyperedges(data)
    (
        khop_neigh_dict_rel_1,
        khop_neigh_dict_rel_2,
        khop_neigh_dict_rel_3,
        KNN_dict,
        # one_hop_dict_rel_1,
        # one_hop_dict_rel_2,
        # one_hop_dict_rel_3,
    ) = generated_hyperedges.load_generated_hyperedges(graph, args)
