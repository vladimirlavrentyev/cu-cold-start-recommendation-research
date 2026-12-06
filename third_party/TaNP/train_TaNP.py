import os
from datetime import datetime
import time
import numpy as np
import random
import argparse
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import json
from utils.loader import Preprocess
from TaNP import Trainer
from TaNP_training import training, load_training_checkpoint
from utils import helper
from eval import testing

METRIC_NAMES = (
    'precision5', 'ndcg5', 'map5',
    'precision7', 'ndcg7', 'map7',
    'precision10', 'ndcg10', 'map10',
)
LOG_HEADER = (
    "# epoch\ttrain_loss\tprecision5\tNDCG5\tMAP5\tprecision7"
    "\tNDCG7\tMAP7\tprecision10\tNDCG10\tMAP10"
)


def load_episode_dataset(data_dir, split, episode_dir):
    split_dir = os.path.join(data_dir, split, episode_dir)
    size = len([
        name for name in os.listdir(split_dir)
        if name.startswith('supp_x_') and name.endswith('.pkl')
    ])
    if size == 0:
        raise RuntimeError('No episodes found in {}'.format(split_dir))

    parts = ([], [], [], [])
    names = ('supp_x', 'supp_y', 'query_x', 'query_y')
    for idx in range(size):
        for values, name in zip(parts, names):
            path = os.path.join(split_dir, '{}_{}.pkl'.format(name, idx))
            with open(path, 'rb') as stream:
                values.append(pickle.load(stream))
    return list(zip(*parts))


def format_metrics_line(epoch, train_loss, metrics):
    return (
        "{}\t{:.6f}\t TOP-5 {:.4f}\t{:.4f}\t{:.4f}"
        "\t TOP-7: {:.4f}\t{:.4f}\t{:.4f}"
        "\t TOP-10: {:.4f}\t{:.4f}\t{:.4f}"
    ).format(epoch, train_loss, *metrics)


def write_selected_test_outputs(
    trainer,
    opt,
    test_dataset,
    selection,
    model_filename,
    repeats,
):
    samples = np.asarray([
        testing(trainer, opt, test_dataset)
        for _ in range(repeats)
    ], dtype=float)
    means = samples.mean(axis=0)
    stds = samples.std(axis=0)
    final_logger = helper.FileLogger(
        opt["model_save_dir"] + '/' + opt['id'] + ".log",
        header=LOG_HEADER,
        append=False,
    )
    final_logger.log(format_metrics_line(
        selection['best_epoch'],
        selection['best_train_loss'],
        means,
    ))
    test_metrics = {
        'checkpoint': model_filename,
        'selection_split': 'validation',
        'selection_metric': selection['selection_metric'],
        'selected_epoch': selection['best_epoch'],
        'selection_value': selection['best_value'],
        'evaluation_repeats': repeats,
        'mean': dict(zip(METRIC_NAMES, means.tolist())),
        'std': dict(zip(METRIC_NAMES, stds.tolist())),
    }
    with open(
        opt["model_save_dir"] + '/' + opt['id'] + ".test_metrics.json",
        'w',
        encoding='utf-8',
    ) as stream:
        json.dump(test_metrics, stream, indent=2)


parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default='data/lastfm_20')#1
parser.add_argument('--model_save_dir', type=str, default='save_model_dir')#1
parser.add_argument('--id', type=str, default='1', help='used for save hyper-parameters.')#1
parser.add_argument('--decoder', choices=('film', 'gating_film'), default='film',
                    help='Task modulation decoder used by TaNP.')
parser.add_argument('--embedding_mode', choices=('ids', 'melu_content'), default='ids')
parser.add_argument('--content_include_year', type=int, choices=(0, 1), default=1,
                    help='Use release year when available in content features.')
parser.add_argument('--content_features_path', type=str, default='')
parser.add_argument('--prediction_loss', choices=('mse', 'bce_logits'), default='mse',
                    help='Prediction loss; bce_logits matches Eq. (18) for implicit feedback.')
parser.add_argument('--episode_format', choices=('dense', 'ids'), default='dense',
                    help='Store dense one-hot inputs or compact item/user ids.')
parser.add_argument('--cluster_distance', choices=('l2', 'squared_l2'), default='l2',
                    help='Original code uses L2; the paper uses squared L2 distance.')
parser.add_argument('--group_representation', choices=('sum', 'linear_sigmoid'), default='sum',
                    help='Original code adds embeddings; the paper applies sigmoid(W_o(...)).')
parser.add_argument('--training_split', choices=('random', 'episode', 'resampled_episode'), default='random',
                    help='random: original variable context; episode: fixed support/query; '
                         'resampled_episode: redraw exactly support_size observations per update.')

parser.add_argument('--first_embedding_dim', type=int, default=32, help='Embedding dimension for item and user.')#1
parser.add_argument('--second_embedding_dim', type=int, default=16, help='Embedding dimension for item and user.')#1

parser.add_argument('--z1_dim', type=int, default=32, help='The dimension of z1 in latent path.')
parser.add_argument('--z2_dim', type=int, default=32, help='The dimension of z2 in latent path.')
parser.add_argument('--z_dim', type=int, default=32, help='The dimension of z in latent path.')

parser.add_argument('--enc_h1_dim', type=int, default=64, help='The hidden first dimension of encoder.')
parser.add_argument('--enc_h2_dim', type=int, default=64, help='The hidden second dimension of encoder.')

parser.add_argument('--taskenc_h1_dim', type=int, default=128, help='The hidden first dimension of task encoder.')
parser.add_argument('--taskenc_h2_dim', type=int, default=64, help='The hidden second dimension of task encoder.')
parser.add_argument('--taskenc_final_dim', type=int, default=64, help='The hidden second dimension of task encoder.')

parser.add_argument('--clusters_k', type=int, default=7, help='Cluster numbers of tasks.')
parser.add_argument('--temperature', type=float, default=1.0, help='used for student-t distribution.')
parser.add_argument('--lambda', type=float, default=0.1, help='used to balance the clustering loss and NP loss.')

parser.add_argument('--dec_h1_dim', type=int, default=128, help='The hidden first dimension of encoder.')
parser.add_argument('--dec_h2_dim', type=int, default=128, help='The hidden second dimension of encoder.')
parser.add_argument('--dec_h3_dim', type=int, default=128, help='The hidden third dimension of encoder.')

# used for movie datasets
#parser.add_argument('--num_gender', type=int, default=2, help='User information.')#1
#parser.add_argument('--num_age', type=int, default=7, help='User information.')#1
#parser.add_argument('--num_occupation', type=int, default=21, help='User information.')#1
#parser.add_argument('--num_zipcode', type=int, default=3402, help='User information.')#1
#parser.add_argument('--num_rate', type=int, default=6, help='Item information.')#1
#parser.add_argument('--num_genre', type=int, default=25, help='Item information.')#1
#parser.add_argument('--num_director', type=int, default=2186, help='Item information.')#1
#parser.add_argument('--num_actor', type=int, default=8030, help='Item information.')#1

parser.add_argument('--dropout_rate', type=float, default=0, help='used in encoder and decoder.')
parser.add_argument('--lr', type=float, default=1e-4, help='Applies to SGD and Adagrad.')#1
parser.add_argument('--optim', type=str, default='adam', help='sgd, adagrad, adam or adamax.')
parser.add_argument('--num_epoch', type=int, default=150)#1
parser.add_argument('--batch_size', type=int, default=32)#1
parser.add_argument('--train_ratio', type=float, default=0.7, help='Warm user ratio for training.')#1
parser.add_argument('--valid_ratio', type=float, default=0.1, help='Cold user ratio for validation.')#1
parser.add_argument('--seed', type=int, default=2020)#1
parser.add_argument('--save', type=int, default=0)#1
parser.add_argument('--use_cuda', type=bool, default=torch.cuda.is_available())#1
parser.add_argument('--cpu', action='store_true', help='Ignore CUDA.')#1
parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto',
                    help='Execution device. --cpu is kept for backwards compatibility.')
parser.add_argument('--support_size', type=int, default=20)#1
parser.add_argument('--query_size', type=int, default=10)#1
parser.add_argument('--max_len', type=int, default=200, help='The max length of interactions for each user.')
parser.add_argument('--context_min', type=int, default=20, help='Minimum size of context range.')
parser.add_argument('--checkpoint_every', type=int, default=10,
                    help='Save a resumable checkpoint every N epochs; 0 disables it.')
parser.add_argument('--resume', action='store_true',
                    help='Continue from <id>.checkpoint.pt when it exists.')
parser.add_argument('--evaluation_split', choices=('test', 'validation'), default='test',
                    help='Split evaluated after every epoch. Use validation for model selection.')
parser.add_argument('--selection_metric', choices=METRIC_NAMES, default='ndcg10',
                    help='Validation metric used to select the final checkpoint.')
parser.add_argument('--extra_selection_metrics', type=str, default='',
                    help='Comma-separated additional validation metrics with separate best checkpoints.')
parser.add_argument('--final_eval_repeats', type=int, default=1,
                    help='Repeated stochastic test evaluations of the selected checkpoint.')
parser.add_argument('--defer_test', action='store_true',
                    help='Select and save a validation checkpoint without evaluating test.')
args = parser.parse_args()

extra_selection_metrics = tuple(
    metric.strip() for metric in args.extra_selection_metrics.split(',') if metric.strip()
)
if len(set(extra_selection_metrics)) != len(extra_selection_metrics):
    raise ValueError('Extra selection metrics must be distinct.')
if any(metric not in METRIC_NAMES for metric in extra_selection_metrics):
    raise ValueError('Unknown extra selection metric.')
if args.selection_metric in extra_selection_metrics:
    raise ValueError('The primary selection metric must not be repeated as extra.')
if extra_selection_metrics and args.evaluation_split != 'validation':
    raise ValueError('Extra selection metrics require validation evaluation.')

if args.final_eval_repeats < 1:
    raise ValueError('--final_eval_repeats must be positive.')
if args.evaluation_split == 'validation' and not args.save:
    raise ValueError('Validation selection requires --save 1.')
if args.defer_test and args.evaluation_split != 'validation':
    raise ValueError('--defer_test requires --evaluation_split validation.')

def seed_everything(seed=1023):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed = args.seed
seed_everything(seed)

if args.cpu or args.device == 'cpu':
    args.use_cuda = False
elif args.device == 'cuda':
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested, but torch.cuda.is_available() is False.')
    args.use_cuda = True
elif args.use_cuda:
    torch.cuda.manual_seed(args.seed)

opt = vars(args)

# print model info
helper.print_config(opt)
helper.ensure_dir(opt["model_save_dir"], verbose=True)
model_filename = "{}/{}.pt".format(opt['model_save_dir'], opt["id"])
best_model_filename = "{}/{}.best.pt".format(opt['model_save_dir'], opt["id"])
final_model_filename = "{}/{}.final.pt".format(opt['model_save_dir'], opt["id"])
selection_state_filename = "{}/{}.selection.json".format(
    opt['model_save_dir'], opt["id"]
)
extra_selection_state_filename = "{}/{}.extra_selection.json".format(
    opt['model_save_dir'], opt["id"]
)
checkpoint_filename = "{}/{}.checkpoint.pt".format(
    opt['model_save_dir'], opt["id"]
)
resume_available = args.resume and os.path.exists(checkpoint_filename)
if (
    os.path.exists(checkpoint_filename)
    and not args.resume
    and not os.path.exists(model_filename)
):
    raise RuntimeError(
        "A resumable checkpoint exists. Pass --resume to continue without "
        "overwriting the existing log."
    )
preserve_log = resume_available or os.path.exists(model_filename)
# save model config
helper.save_config(opt, opt["model_save_dir"] + "/" +opt["id"] + '.config', verbose=True)
# record training log
progress_log_filename = opt["model_save_dir"] + '/' + opt['id'] + (
    ".validation.log" if args.evaluation_split == 'validation' else ".log"
)
file_logger = helper.FileLogger(progress_log_filename,
                                header=LOG_HEADER,
                                append=preserve_log)

preprocess = Preprocess(opt)
print("Preprocess is done.")
print("Create model TaNP...")

opt['uf_dim'] = preprocess.uf_dim
opt['if_dim'] = preprocess.if_dim

trainer = Trainer(opt)
if opt['use_cuda']:
    trainer.cuda()

episode_dir = preprocess.episode_dir
train_dataset = load_episode_dataset(opt["data_dir"], "training", episode_dir)
test_dataset = load_episode_dataset(opt["data_dir"], "testing", episode_dir)
validation_dataset = None
if args.evaluation_split == 'validation':
    validation_dataset = load_episode_dataset(
        opt["data_dir"], "validation", episode_dir
    )

print("# epoch\ttrain_loss\tprecision5\tNDCG5\tMAP5\tprecision7\tNDCG7\tMAP7\tprecision10\tNDCG10\tMAP10")

if not os.path.exists(model_filename):
    start_epoch = 0
    sample_order = None
    if resume_available:
        start_epoch, sample_order = load_training_checkpoint(
            trainer, checkpoint_filename
        )
        print("Resume training from epoch {}...".format(start_epoch))
    else:
        print("Start training...")
    selection = training(
        trainer,
        opt,
        train_dataset,
        test_dataset,
        batch_size=opt['batch_size'],
        num_epoch=opt['num_epoch'],
        model_save=opt["save"],
        model_filename=model_filename,
        logger=file_logger,
        start_epoch=start_epoch,
        sample_order=sample_order,
        checkpoint_filename=checkpoint_filename,
        checkpoint_every=opt['checkpoint_every'],
        evaluation_dataset=(
            validation_dataset
            if args.evaluation_split == 'validation'
            else test_dataset
        ),
        selection_metric=args.selection_metric,
        best_model_filename=(
            best_model_filename
            if args.evaluation_split == 'validation'
            else None
        ),
        selection_state_filename=(
            selection_state_filename
            if args.evaluation_split == 'validation'
            else None
        ),
        final_model_filename=(
            final_model_filename
            if args.evaluation_split == 'validation'
            else None
        ),
        extra_selection_metrics=extra_selection_metrics,
        extra_selection_state_filename=(
            extra_selection_state_filename if extra_selection_metrics else None
        ),
    )

    if args.evaluation_split == 'validation':
        try:
            selected_state_dict = torch.load(
                best_model_filename,
                map_location=next(trainer.parameters()).device,
                weights_only=True,
            )
        except TypeError:
            selected_state_dict = torch.load(
                best_model_filename,
                map_location=next(trainer.parameters()).device,
            )
        trainer.load_state_dict(selected_state_dict)
        torch.save(trainer.state_dict(), model_filename)
        if not args.defer_test:
            write_selected_test_outputs(
                trainer,
                opt,
                test_dataset,
                selection,
                model_filename,
                args.final_eval_repeats,
            )

else:
    print("Load pre-trained model...")
    opt = helper.load_config(model_filename[:-2]+"config")
    helper.print_config(opt)
    try:
        trained_state_dict = torch.load(
            model_filename,
            map_location=next(trainer.parameters()).device,
            weights_only=True,
        )
    except TypeError:
        trained_state_dict = torch.load(
            model_filename,
            map_location=next(trainer.parameters()).device,
        )
    trainer.load_state_dict(trained_state_dict)
    if args.evaluation_split == 'validation':
        final_log_filename = (
            opt["model_save_dir"] + '/' + opt['id'] + ".log"
        )
        test_metrics_filename = (
            opt["model_save_dir"] + '/' + opt['id'] + ".test_metrics.json"
        )
        if not args.defer_test and not (
            os.path.exists(final_log_filename)
            and os.path.exists(test_metrics_filename)
        ):
            with open(selection_state_filename, encoding='utf-8') as stream:
                saved_selection = json.load(stream)
            selection = {
                'best_epoch': saved_selection['best_epoch'],
                'best_value': saved_selection['best_value'],
                'best_train_loss': saved_selection['best_train_loss'],
                'selection_metric': saved_selection['selection_metric'],
            }
            write_selected_test_outputs(
                trainer,
                opt,
                test_dataset,
                selection,
                model_filename,
                args.final_eval_repeats,
            )

