# TVCL-RL

PyTorch implementation of **TVCL-RL: Tri-View Contrastive Learning with Reinforcement Learning-Driven Dynamic Temperature Tuning for Fraud Detection**.

![TVCL-RL framework](TVCLRL.png)


## Dependencies

- Python 3.10
- PyTorch 2.0.1
- DGL 1.1.1
- PyTorch Geometric
- NumPy, SciPy, NetworkX, scikit-learn, and tqdm

Install PyTorch, DGL, and PyTorch Geometric using wheels compatible with the local CUDA version. Then install the remaining Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data

The pipeline supports YelpChi (`yelp`) and Amazon (`amazon`) through the included DGL-style dataset loader. The raw data are downloaded through DGL's dataset URL mechanism on first use.

-YelpChi: Contains hotel and restaurant reviews filtered (spam) and recommended (legitimate) by Yelp.

-Amazon: Contains product reviews under the Musical Instruments category.

The default data directory is `~/.dgl`. It can be changed with `BASE_DIR` in `config.py` or `--base_dir` in preprocessing scripts.

## Preprocessing

The sequence generator requires one-hop and n-hop relation caches plus a kNN cache. The following example uses the uploaded training defaults `n=3` and `k=5` for YelpChi:

```bash
python data_preparation.py --dataset yelp --train_size 0.4 --val_size 0.1 --seed 206 --Nhop_n 1 --Knn_k 5
python data_preparation.py --dataset yelp --train_size 0.4 --val_size 0.1 --seed 206 --Nhop_n 3 --Knn_k 5
python hypergraph_to_seq.py --dataset yelp --train_size 0.4 --val_size 0.1 --seed 206 --Nhop_n 3 --Knn_k 5
```

For another dataset, n-hop value, or kNN value, use the same settings consistently in all three steps. The sequence file is written to `data/sequential_data/`, matching `SEQ_DIR` in `config.py`.


## Training

Edit `config.py` and then run:

```bash
python train.py
```

All training and DQN settings are read from `config.py`.

For a multi-seed experiment, run each seed separately and preserve every run directory. 

