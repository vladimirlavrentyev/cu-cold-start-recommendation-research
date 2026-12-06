import os
import json
import torch
import pickle
import random
import numpy as np
from eval import testing


METRIC_NAMES = (
    'precision5', 'ndcg5', 'map5',
    'precision7', 'ndcg7', 'map7',
    'precision10', 'ndcg10', 'map10',
)


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def save_training_checkpoint(trainer, checkpoint_filename, epoch, sample_order):
    """Atomically save everything required to continue at the next epoch."""
    checkpoint = {
        'format_version': 1,
        'epoch': epoch,
        'model_state': trainer.state_dict(),
        'optimizer_state': trainer.optimizer.state_dict(),
        'python_random_state': random.getstate(),
        'numpy_random_state': np.random.get_state(),
        'torch_random_state': torch.get_rng_state(),
        'sample_order': list(sample_order),
    }
    if torch.cuda.is_available():
        checkpoint['cuda_random_state_all'] = torch.cuda.get_rng_state_all()

    temporary_filename = checkpoint_filename + '.tmp'
    torch.save(checkpoint, temporary_filename)
    os.replace(temporary_filename, checkpoint_filename)


def load_training_checkpoint(trainer, checkpoint_filename):
    """Restore model, optimizer and RNG state; return next epoch and order."""
    device = next(trainer.parameters()).device
    checkpoint = _torch_load(checkpoint_filename, map_location=device)
    trainer.load_state_dict(checkpoint['model_state'])
    trainer.optimizer.load_state_dict(checkpoint['optimizer_state'])
    random.setstate(checkpoint['python_random_state'])
    np.random.set_state(checkpoint['numpy_random_state'])
    torch.set_rng_state(checkpoint['torch_random_state'].cpu())
    if torch.cuda.is_available() and 'cuda_random_state_all' in checkpoint:
        cuda_states = [
            state.cpu() for state in checkpoint['cuda_random_state_all']
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    return checkpoint['epoch'] + 1, checkpoint.get('sample_order')


def training(
    trainer,
    opt,
    train_dataset,
    test_dataset,
    batch_size,
    num_epoch,
    model_save=True,
    model_filename=None,
    logger=None,
    start_epoch=0,
    sample_order=None,
    checkpoint_filename=None,
    checkpoint_every=0,
    evaluation_dataset=None,
    selection_metric='ndcg10',
    best_model_filename=None,
    selection_state_filename=None,
    final_model_filename=None,
    extra_selection_metrics=(),
    extra_selection_state_filename=None,
):
    training_set_size = len(train_dataset)
    if sample_order is None:
        sample_order = list(range(training_set_size))
    if len(sample_order) != training_set_size:
        raise ValueError('Checkpoint sample order does not match the training set.')

    if evaluation_dataset is None:
        evaluation_dataset = test_dataset
    if selection_metric not in METRIC_NAMES:
        raise ValueError('Unknown selection metric: {}'.format(selection_metric))

    best_epoch = None
    best_value = float('-inf')
    best_train_loss = float('nan')
    if selection_state_filename and os.path.exists(selection_state_filename):
        with open(selection_state_filename, encoding='utf-8') as stream:
            selection_state = json.load(stream)
        best_epoch = selection_state.get('best_epoch')
        best_value = float(selection_state.get('best_value', best_value))
        best_train_loss = float(
            selection_state.get('best_train_loss', best_train_loss)
        )

    extra_selection = {
        metric: {'best_epoch': None, 'best_value': float('-inf')}
        for metric in extra_selection_metrics
    }
    if extra_selection and extra_selection_state_filename and os.path.exists(extra_selection_state_filename):
        with open(extra_selection_state_filename, encoding='utf-8') as stream:
            saved_extra_selection = json.load(stream)
        if set(saved_extra_selection) != set(extra_selection):
            raise ValueError('Saved extra selection metrics differ from this run.')
        extra_selection = saved_extra_selection

    def extra_model_path(metric):
        return best_model_filename[:-3] + '.' + metric + '.pt'

    progress_every_batches = int(os.environ.get('TANP_PROGRESS_EVERY_BATCH', '0'))

    for epoch in range(start_epoch, num_epoch):
        random.shuffle(sample_order)
        epoch_dataset = [train_dataset[index] for index in sample_order]
        num_batch = int(training_set_size / batch_size)
        a, b, c, d = zip(*epoch_dataset)
        trainer.train()
        all_C_distribs = []
        train_loss = float('nan')
        for i in range(num_batch):
            try:
                supp_xs = list(a[batch_size*i:batch_size*(i+1)])
                supp_ys = list(b[batch_size*i:batch_size*(i+1)])
                query_xs = list(c[batch_size*i:batch_size*(i+1)])
                query_ys = list(d[batch_size*i:batch_size*(i+1)])
            except IndexError:
                continue
            train_loss, batch_C_distribs = trainer.global_update(supp_xs, supp_ys, query_xs, query_ys)
            all_C_distribs.append(batch_C_distribs)
            if progress_every_batches > 0 and ((i + 1) % progress_every_batches == 0 or i + 1 == num_batch):
                print('Epoch {}/{}: batch {}/{}, train_loss {:.6f}'.format(
                    epoch + 1, num_epoch, i + 1, num_batch, train_loss), flush=True)

        metrics = testing(trainer, opt, evaluation_dataset)
        P5, NDCG5, MAP5, P7, NDCG7, MAP7, P10, NDCG10, MAP10 = metrics
        logger.log(
            "{}\t{:.6f}\t TOP-5 {:.4f}\t{:.4f}\t{:.4f}\t TOP-7: {:.4f}\t{:.4f}\t{:.4f}"
            "\t TOP-10: {:.4f}\t{:.4f}\t{:.4f}".
                format(epoch, train_loss, P5, NDCG5, MAP5, P7, NDCG7, MAP7, P10, NDCG10, MAP10))
        if best_model_filename:
            metric_values = dict(zip(METRIC_NAMES, metrics))
            current_value = float(metric_values[selection_metric])
            if current_value > best_value:
                best_epoch = epoch
                best_value = current_value
                best_train_loss = float(train_loss)
                torch.save(trainer.state_dict(), best_model_filename)
                if selection_state_filename:
                    with open(selection_state_filename, 'w', encoding='utf-8') as stream:
                        json.dump(
                            {
                                'selection_metric': selection_metric,
                                'best_epoch': best_epoch,
                                'best_value': best_value,
                                'best_train_loss': best_train_loss,
                            },
                            stream,
                            indent=2,
                        )
            extra_changed = False
            for metric in extra_selection:
                current_value = float(metric_values[metric])
                if current_value > extra_selection[metric]['best_value']:
                    extra_selection[metric] = {
                        'best_epoch': epoch,
                        'best_value': current_value,
                        'best_train_loss': float(train_loss),
                        'checkpoint': extra_model_path(metric),
                    }
                    torch.save(trainer.state_dict(), extra_model_path(metric))
                    extra_changed = True
            if extra_changed and extra_selection_state_filename:
                with open(extra_selection_state_filename, 'w', encoding='utf-8') as stream:
                    json.dump(extra_selection, stream, indent=2)
        if epoch == (num_epoch-1):
            attention_filename = os.path.join(
                os.path.dirname(model_filename), 'output_att.pkl'
            )
            with open(attention_filename, 'wb') as fp:
                pickle.dump(all_C_distribs, fp)

        should_checkpoint = (
            checkpoint_filename
            and checkpoint_every > 0
            and ((epoch + 1) % checkpoint_every == 0 or epoch == num_epoch - 1)
        )
        if should_checkpoint:
            save_training_checkpoint(
                trainer, checkpoint_filename, epoch, sample_order
            )

    if model_save:
        if best_model_filename:
            if not os.path.exists(best_model_filename):
                torch.save(trainer.state_dict(), best_model_filename)
                best_epoch = num_epoch - 1
            if final_model_filename:
                torch.save(trainer.state_dict(), final_model_filename)
        else:
            torch.save(trainer.state_dict(), model_filename)

    return {
        'best_epoch': best_epoch,
        'best_value': best_value,
        'best_train_loss': best_train_loss,
        'selection_metric': selection_metric,
    }
