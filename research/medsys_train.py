"""Train the MEDSYS cardiac model faster than nnU-Net's default recipe.

    python -P research/medsys_train.py --fold 0 [--plans nnUNetPlans_10G] [--continue]

nnU-Net's default trainer runs 1000 epochs of 250 batches, planned for an
8 GB GPU. For seven structures on heart-cropped scans that is far more than
needed. MedsysTrainer keeps nnU-Net's network, augmentation and loss, and:

  * caps training at MEDSYS_EPOCHS (150); the learning-rate schedule spans it
    (the first full run reached 0.83-0.92 validation Dice by epoch 9)
  * stops early once nnU-Net's validation Dice (its EMA pseudo Dice) has not
    improved for MEDSYS_PATIENCE epochs (25), after MEDSYS_MIN_EPOCHS (60)
  * at each milestone (MEDSYS_MILESTONES, default 25,50,100,150) saves
    checkpoint_ep<N>.pth and appends the epoch, Dice per structure, epoch time
    and hours so far to milestones.json, so a milestone can be benchmarked
    while training goes on
  * stops before MEDSYS_DEADLINE (unix time) if one is set
  * lets TF32 run the float32 parts on the tensor cores

Run it with plans made for the whole GPU (the orchestrator plans with
-gpu_memory_target, which raises the patch and batch size).
Environment: nnUNet_raw, nnUNet_preprocessed, nnUNet_results as for nnU-Net.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

DATASET = 'Dataset501_MedsysCardiac'


def _env_int(name, default):
    return int(os.environ.get(name, default))


class MedsysTrainer(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = _env_int('MEDSYS_EPOCHS', 150)
        self.patience = _env_int('MEDSYS_PATIENCE', 25)
        self.min_epochs = _env_int('MEDSYS_MIN_EPOCHS', 60)
        self.milestones = sorted(int(m) for m in os.environ.get('MEDSYS_MILESTONES', '25,50,100,150').split(','))
        self.started = time.time()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _log_store(self):
        """nnU-Net's per-epoch values (nnU-Net 2.7 keeps them in its local logger)."""
        lg = self.logger
        return getattr(lg, 'my_fantastic_logging', None) or lg.local_logger.my_fantastic_logging

    def _ema(self):
        return list(self._log_store().get('ema_fg_dice', []))

    def should_stop(self):
        deadline = float(os.environ.get('MEDSYS_DEADLINE', 0) or 0)     # unix time, 0 = none
        if deadline:
            log = self._log_store()
            last = log['epoch_end_timestamps'][-1] - log['epoch_start_timestamps'][-1]
            if time.time() + last > deadline:
                self.print_to_log_file('Stopping: the next epoch would end after the time limit')
                return True
        ema = self._ema()
        if self.current_epoch < self.min_epochs or not ema:
            return False
        best_epoch = int(np.argmax(ema)) + 1            # epochs counted from 1
        return self.current_epoch - best_epoch >= self.patience

    def record_milestone(self):
        n = self.current_epoch
        if n not in self.milestones:
            return
        self.save_checkpoint(os.path.join(self.output_folder, f'checkpoint_ep{n}.pth'))
        log = self._log_store()
        labels = [k for k in self.dataset_json['labels'] if k != 'background']
        per_class = [float(x) for x in log['dice_per_class_or_region'][-1]]
        starts, ends = log['epoch_start_timestamps'], log['epoch_end_timestamps']
        entry = {'epoch': n, 'ema_dice': round(float(log['ema_fg_dice'][-1]), 4),
                 'best_ema_dice': round(float(max(log['ema_fg_dice'])), 4),
                 'dice': {k: round(v, 4) for k, v in zip(labels, per_class)},
                 'epoch_seconds': round(float(ends[-1] - starts[-1]), 1),
                 'hours_this_run': round((time.time() - self.started) / 3600, 2),
                 'batch_size': int(self.batch_size),
                 'patch_size': [int(p) for p in self.configuration_manager.patch_size]}
        path = os.path.join(self.output_folder, 'milestones.json')
        done = json.load(open(path)) if os.path.exists(path) else []
        done = [d for d in done if d['epoch'] != n] + [entry]
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(done, fh, indent=1)
        self.print_to_log_file(f'Milestone {n}: EMA Dice {entry["ema_dice"]}, {entry["epoch_seconds"]} s/epoch')

    def run_training(self):
        """nnU-Net's loop, plus milestones and early stopping."""
        self.on_train_start()
        for _epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = [self.validation_step(next(self.dataloader_val))
                               for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()                         # increments current_epoch
            self.record_milestone()
            if self.should_stop():
                self.print_to_log_file(f'Early stop at epoch {self.current_epoch}: no better validation '
                                       f'Dice for {self.patience} epochs')
                break
        self.on_train_end()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--plans', default='nnUNetPlans')
    ap.add_argument('--dataset', default=DATASET)
    ap.add_argument('--configuration', default='3d_fullres')
    ap.add_argument('--continue', dest='cont', action='store_true')
    a = ap.parse_args()
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.paths import nnUNet_preprocessed
    folder = os.path.join(nnUNet_preprocessed, a.dataset)
    plans = load_json(os.path.join(folder, f'{a.plans}.json'))
    plans['continue_training'] = a.cont          # nnU-Net 2.7 reads this from the plans, as its launcher sets it
    trainer = MedsysTrainer(plans, a.configuration, a.fold, load_json(os.path.join(folder, 'dataset.json')),
                            device=torch.device('cuda'))
    if a.cont:
        for name in ('checkpoint_latest.pth', 'checkpoint_best.pth'):
            p = os.path.join(trainer.output_folder, name)
            if os.path.exists(p):
                trainer.load_checkpoint(p)
                break
    trainer.run_training()
    trainer.perform_actual_validation()


if __name__ == '__main__':
    main()
