import os
import json
import pickle
import random
import logging
import pathlib
import argparse
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

import model_zoo as mz
import utils.utils as ut
import utils.plotting_utils as plut


os.environ['TORCH'] = torch.__version__

logging.basicConfig(**ut.LOGGER_CONFIGURATION)
logger = logging.getLogger(__name__)

logger.debug(f'Running torch version {torch.__version__}')
logger.debug(f'CUDA is available: {torch.cuda.is_available()}')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

HIST_BINS = 16
# Collate cannot stack the k-mer strings. They stay on the Data object for the baseline.
EXCLUDE_FROM_BATCH = ['kmer', 'sample_name']


def get_args():
    """Get training args from the command line using argparse.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=pathlib.Path,
        help='directory with built de Bruijn graphs')
    parser.add_argument('--name_prefix', default='CAMDA',
        help='only load graphs whose filename starts with this prefix. Empty loads every graph')

    parser.add_argument('-ts', '--train_split', type=float, default=0.8,
        help='ignored. Stratified folds replaced the single random split')

    parser.add_argument('-tbs', '--train_batch_size', type=int, default=64,
        help='train batch size for pytorch dataloader')
    parser.add_argument('-st', '--shuffle_train',
        help='shuffle train batch', action='store_true')

    parser.add_argument('-vls', '--validation_batch_size', type=int, default=1,
        help='validation batch size for pytorch dataloader')
    parser.add_argument('-sv', '--shuffle_validation',
        help='ignored. Validation order follows the fold so embeddings stay aligned',
        action='store_true')

    parser.add_argument('-sd', '--seed', type=int, default=123,
        help='torch seed for training')
    parser.add_argument('--n_folds', type=int, default=5,
        help='stratified folds. The smallest class should have at least this many samples')
    parser.add_argument('--patience', type=int, default=50,
        help='stop a fold after this many epochs without a macro-F1 improvement')
    parser.add_argument('--function_tsv', type=pathlib.Path, default=None,
        help='optional sample-level function profile. First column is the graph filename stem')
    parser.add_argument('--readout', choices=['mean', 'max', 'sum', 'attention'], default='mean',
        help='sample pooling. mean dilutes a rare path; sum, max, and attention keep it')

    parser.add_argument('-lr', '--learning_rate', type=float, default=0.01,
        help="optimizer's learning rate")
    parser.add_argument('-n', '--n_epochs', type=int, default=3_000,
        help='maximum number of training epochs per fold')
    parser.add_argument('-pn', '--log_every_n_epochs', type=int, default=10,
        help='print loss values every num of epochs')
    parser.add_argument('-sn', '--save_every_n_epochs', type=int, default=1_000,
        help='unused. The best epoch of each fold is saved at the end')

    parser.add_argument('-o', '--outfile', type=pathlib.Path,
        help='path to save out-of-fold embeddings and scores')

    parser.add_argument('-plo', '--plots_outdir', type=pathlib.Path,
        help='path to save training plots to')

    parser.add_argument('-v', '--verbose',
        help='verbosity level', action='count', default=0)

    args = parser.parse_args()
    return args


def get_num_node_features(data) -> int:
    """Get number of node features from a graph stored as a torch_geometric.data.data.Data object.
    """
    return data.x.shape[1]


def read_graphs_from_dir(indir: str, name_prefix: str = 'CAMDA'):
    """Read graph objects from a directory. Returns graphs, filename stems, city codes."""
    graphs = []
    names = []
    cities_in_dataset = set()
    for file in sorted(os.listdir(indir)):
        if name_prefix and not file.startswith(name_prefix):
            continue
        if not file.endswith(ut.GRAPH_EXT):
            continue

        logger.info(f'Reading {file}')
        parts = file[: -len(ut.GRAPH_EXT)].split('_')
        if len(parts) > 3:
            cities_in_dataset.add(parts[3])

        with open(os.path.join(indir, file), 'rb') as handle:
            graph = pickle.load(handle)
        graphs.append(graph)
        names.append(file[: -len(ut.GRAPH_EXT)])

    return graphs, names, cities_in_dataset


def load_function_tsv(path) -> dict:
    """sample stem -> list of floats. A non-numeric row is treated as a header."""
    table = {}
    width = None
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            try:
                values = [float(item) for item in parts[1:]]
            except ValueError:
                continue
            if width is None:
                width = len(values)
            if len(values) != width:
                raise ValueError(f'{path}: function rows do not have the same width')
            table[parts[0]] = values
    if not table:
        raise ValueError(f'{path}: no numeric function rows')
    return table


def attach_function_vectors(graphs, names, table) -> tuple[int, int]:
    width = len(next(iter(table.values())))
    missing = 0
    for graph, name in zip(graphs, names):
        values = table.get(name)
        if values is None:
            values = [0.0] * width
            missing += 1
        graph.func = torch.tensor(values, dtype=torch.float32).view(1, -1)
    return width, missing


def stratified_folds(labels: list[int], n_folds: int, seed: int) -> list[list[int]]:
    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[int(label)].append(index)
    rng = random.Random(seed)
    folds = [[] for _ in range(n_folds)]
    for indices in by_class.values():
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            folds[offset % n_folds].append(index)
    if any(len(fold) == 0 for fold in folds):
        smallest = min(len(indices) for indices in by_class.values())
        raise ValueError(
            f'{n_folds} folds left an empty validation set. '
            f'The smallest class has {smallest} samples')
    return folds


def class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    present = (counts > 0).sum().clamp(min=1)
    return counts.sum() / (counts.clamp(min=1) * present)


def classification_scores(pred: torch.Tensor, labels: torch.Tensor, num_classes: int):
    """Macro-F1 and balanced accuracy over classes that appear in labels."""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for truth, guess in zip(labels.tolist(), pred.tolist()):
        confusion[int(truth), int(guess)] += 1
    recalls = []
    f1_scores = []
    for cls in range(num_classes):
        true_positive = float(confusion[cls, cls])
        support = float(confusion[cls].sum())
        predicted = float(confusion[:, cls].sum())
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        recalls.append(recall)
        f1_scores.append(f1)
    present = [cls for cls in range(num_classes) if confusion[cls].sum() > 0]
    macro_f1 = sum(f1_scores[cls] for cls in present) / len(present)
    balanced_accuracy = sum(recalls[cls] for cls in present) / len(present)
    return macro_f1, balanced_accuracy, recalls, confusion


def histogram_row(graph) -> torch.Tensor:
    # shortcut: old pickles have no k-mer ids, so edges cannot be aligned. A weight
    # histogram is the stand-in. Upgrade to aligned transitions once every graph stores kmers.
    weight = graph.weight.detach().float().view(-1).cpu()
    if weight.numel() == 0:
        hist = torch.zeros(HIST_BINS)
        total = 0.0
    else:
        hist = torch.histc(weight.clamp(0, 1), bins=HIST_BINS, min=0.0, max=1.0)
        hist = hist / hist.sum().clamp(min=1)
        total = float(weight.sum())
    depth = torch.tensor([total, float(weight.numel()), float(graph.num_nodes)])
    return torch.cat([hist, depth])


def graphs_have_kmers(graphs) -> bool:
    for graph in graphs:
        kmers = getattr(graph, 'kmer', None)
        if not isinstance(kmers, list) or len(kmers) != graph.num_nodes:
            return False
    return True


def aligned_edge_matrix(graphs, indices: list[int]) -> torch.Tensor:
    """One column per observed (source k-mer, dest k-mer) transition."""
    columns = {}
    per_graph = []
    for index in indices:
        graph = graphs[index]
        kmers = graph.kmer
        edge_index = graph.edge_index
        weight = graph.weight.detach().float().view(-1).cpu()
        weights = {}
        for edge in range(edge_index.shape[1]):
            key = (kmers[int(edge_index[0, edge])], kmers[int(edge_index[1, edge])])
            weights[key] = float(weight[edge])
            if key not in columns:
                columns[key] = len(columns)
        per_graph.append(weights)
    matrix = torch.zeros(len(indices), max(len(columns), 1))
    for row, weights in enumerate(per_graph):
        for key, value in weights.items():
            matrix[row, columns[key]] = value
    return matrix


def feature_matrix(graphs, indices: list[int], kind: str, use_aligned: bool) -> torch.Tensor:
    if kind == 'depth':
        rows = []
        for index in indices:
            weight = graphs[index].weight.detach().float().view(-1)
            rows.append(torch.tensor([float(weight.sum()) if weight.numel() else 0.0]))
        return torch.stack(rows)
    if use_aligned:
        return aligned_edge_matrix(graphs, indices)
    return torch.stack([histogram_row(graphs[index]) for index in indices])


def fit_logistic(x_train, y_train, x_val, num_classes: int, seed: int) -> torch.Tensor:
    if x_val.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long)
    mean = x_train.mean(0)
    scale = x_train.std(0).clamp(min=1e-6)
    x_train = (x_train - mean) / scale
    x_val = (x_val - mean) / scale
    torch.manual_seed(seed)
    layer = torch.nn.Linear(x_train.shape[1], num_classes)
    weight = class_weights(y_train.tolist(), num_classes)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        optimizer.zero_grad()
        loss = F.cross_entropy(layer(x_train), y_train, weight=weight)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return layer(x_val).argmax(dim=1)


def baseline_macro_f1(graphs, train_idx, val_idx, labels, num_classes, seed, use_aligned):
    scores = {}
    y_train = torch.tensor([labels[index] for index in train_idx])
    y_val = torch.tensor([labels[index] for index in val_idx])
    for kind in ('depth', 'edge'):
        if kind == 'edge' and use_aligned:
            # One column space for the fold. Train and val are slices of that matrix.
            both = aligned_edge_matrix(graphs, train_idx + val_idx)
            x_train = both[:len(train_idx)]
            x_val = both[len(train_idx):]
        else:
            x_train = feature_matrix(graphs, train_idx, kind, use_aligned=False)
            x_val = feature_matrix(graphs, val_idx, kind, use_aligned=False)
        pred = fit_logistic(x_train, y_train, x_val, num_classes, seed)
        scores[kind], _, _, _ = classification_scores(pred, y_val, num_classes)
    return scores


def train_epoch(model, optimizer, criterion, train_loader):
    model.train()
    total_loss = 0
    correct = 0
    for data in train_loader:
        data = data.to(device)
        func = data.func if model.func_dim else None
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.weight, data.batch, func=func)
        loss = criterion(out, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (out.argmax(dim=1) == data.y.view(-1)).sum().item()
    return total_loss / len(train_loader), correct / len(train_loader.dataset)


def collect_predictions(model, loader):
    model.eval()
    preds, labels, embeddings = [], [], []
    for data in loader:
        data = data.to(device)
        func = data.func if model.func_dim else None
        with torch.no_grad():
            out, embedding = model(
                data.x, data.edge_index, data.weight, data.batch,
                func=func, return_embedding=True)
        preds.append(out.argmax(dim=1).cpu())
        labels.append(data.y.view(-1).cpu())
        embeddings.append(embedding.cpu())
    return torch.cat(preds), torch.cat(labels), torch.cat(embeddings)


def make_loader(graphs, batch_size, shuffle):
    return DataLoader(
        graphs, batch_size=batch_size, shuffle=shuffle,
        pin_memory=True, exclude_keys=EXCLUDE_FROM_BATCH)


def main():
    args = get_args()

    ut.save_run_params_to_json(args, args.outfile.parent, 'run_parameters.json')
    logger.setLevel(ut.get_verbosity_level(args.verbose))
    if args.train_split != 0.8:
        logger.info('train_split is ignored; using stratified folds')

    logger.info(f'Loading DBGs from folder {args.indir}')
    graphs, names, city_codes_in_dataset = read_graphs_from_dir(args.indir, args.name_prefix)
    if not graphs:
        raise ValueError(f'no graphs found in {args.indir}')

    labels = [int(graph.y.view(-1)[0]) for graph in graphs]
    num_classes = max(labels) + 1
    logger.info(f'{len(graphs) = } {num_classes = } filename cities={sorted(city_codes_in_dataset)}')

    func_dim = 0
    if args.function_tsv is not None:
        table = load_function_tsv(args.function_tsv)
        func_dim, missing = attach_function_vectors(graphs, names, table)
        logger.info(f'function vector width {func_dim}, samples missing from the table: {missing}')

    use_aligned = graphs_have_kmers(graphs)
    logger.info(
        'edge baseline uses aligned transitions'
        if use_aligned else
        'edge baseline uses a weight histogram because k-mer strings are not stored')

    folds = stratified_folds(labels, args.n_folds, args.seed)
    hidden = 32
    oof_pred = torch.full((len(graphs),), -1, dtype=torch.long)
    oof_emb = torch.zeros(len(graphs), hidden)
    fold_scores = []
    baseline_scores = []
    last_curves = None
    state_dicts = []

    for fold, val_idx in enumerate(folds):
        val_set = set(val_idx)
        train_idx = [index for index in range(len(graphs)) if index not in val_set]
        logger.info(f'fold {fold}: train {len(train_idx)} val {len(val_idx)}')

        baselines = baseline_macro_f1(
            graphs, train_idx, val_idx, labels, num_classes, args.seed + fold, use_aligned)
        baseline_scores.append(baselines)
        logger.info(
            f'fold {fold} baseline macro-F1 depth={baselines["depth"]:.4f} '
            f'edge={baselines["edge"]:.4f}')

        train_loader = make_loader(
            [graphs[index] for index in train_idx], args.train_batch_size, args.shuffle_train)
        val_loader = make_loader(
            [graphs[index] for index in val_idx], args.validation_batch_size, shuffle=False)

        torch.manual_seed(args.seed + fold)
        model = mz.GCN_MLP(
            num_features=get_num_node_features(graphs[0]),
            num_classes=num_classes,
            mlp_hidden_channels=128,
            hidden_channels=hidden,
            seed=args.seed + fold,
            func_dim=func_dim,
            readout=args.readout,
        )
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        criterion = torch.nn.CrossEntropyLoss(
            weight=class_weights([labels[index] for index in train_idx], num_classes).to(device))

        best_f1 = -1.0
        epochs_without_improvement = 0
        best_state = None
        best_pred = None
        best_emb = None
        train_loss_record, train_acc_record, val_f1_record = [], [], []

        for epoch in range(args.n_epochs):
            train_loss, train_acc = train_epoch(model, optimizer, criterion, train_loader)
            pred, truth, embedding = collect_predictions(model, val_loader)
            val_f1, _, _, _ = classification_scores(pred, truth, num_classes)
            train_loss_record.append(train_loss)
            train_acc_record.append(train_acc)
            val_f1_record.append(val_f1)

            if val_f1 > best_f1:
                best_f1 = val_f1
                epochs_without_improvement = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_pred = pred
                best_emb = embedding
            else:
                epochs_without_improvement += 1

            if epoch % args.log_every_n_epochs == 0:
                logger.info(
                    f'fold {fold} epoch {epoch} train loss {train_loss:.4f} '
                    f'train acc {train_acc:.4f} val macro-F1 {val_f1:.4f}')

            if epochs_without_improvement >= args.patience:
                logger.info(f'fold {fold} early stop at epoch {epoch}')
                break

        model.load_state_dict(best_state)
        oof_pred[val_idx] = best_pred
        oof_emb[val_idx] = best_emb
        fold_scores.append(best_f1)
        state_dicts.append(best_state)
        last_curves = (train_loss_record, train_acc_record, val_f1_record)
        logger.info(f'fold {fold} best val macro-F1 {best_f1:.4f}')

    y = torch.tensor(labels)
    macro_f1, balanced_accuracy, recalls, confusion = classification_scores(oof_pred, y, num_classes)
    depth_mean = sum(item['depth'] for item in baseline_scores) / len(baseline_scores)
    edge_mean = sum(item['edge'] for item in baseline_scores) / len(baseline_scores)
    logger.info(
        f'OOF macro-F1 {macro_f1:.4f} balanced accuracy {balanced_accuracy:.4f} '
        f'depth baseline {depth_mean:.4f} edge baseline {edge_mean:.4f}')

    result = {
        'oof_embedding': oof_emb,
        'oof_pred': oof_pred,
        'y': y,
        'sample_name': names,
        'fold_macro_f1': fold_scores,
        'macro_f1': macro_f1,
        'balanced_accuracy': balanced_accuracy,
        'per_class_recall': recalls,
        'confusion_matrix': confusion.tolist(),
        'baseline_macro_f1': baseline_scores,
        'baseline_depth_mean': depth_mean,
        'baseline_edge_mean': edge_mean,
        'state_dicts': state_dicts,
        'func_dim': func_dim,
    }
    os.makedirs(os.path.dirname(args.outfile), exist_ok=True)
    with open(args.outfile, 'wb') as handle:
        pickle.dump(result, handle)

    os.makedirs(args.plots_outdir, exist_ok=True)
    with open(os.path.join(args.plots_outdir, 'metrics.json'), 'w') as handle:
        json.dump({
            'macro_f1': macro_f1,
            'balanced_accuracy': balanced_accuracy,
            'per_class_recall': recalls,
            'confusion_matrix': confusion.tolist(),
            'fold_macro_f1': fold_scores,
            'baseline_depth_mean': depth_mean,
            'baseline_edge_mean': edge_mean,
            'edge_baseline': 'aligned' if use_aligned else 'histogram',
        }, handle, indent=2)

    plot_filename = os.path.join(args.plots_outdir, 'losses.png')
    figure = plut.plot_in_row(
        list(last_curves),
        titles=['Train Loss', 'Train Accuracy', 'Validation macro-F1'])
    figure.savefig(plot_filename)
    logger.info('Finished training GNN. Goodbye :)')


if __name__ == '__main__':
    main()
