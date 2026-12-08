from utils.parsing import parse_train_args
from lightning_modules.promoter_module import PromoterModule
from utils.promoter_dataset import PromoterDataset

args = parse_train_args()

import argparse
import torch, os, wandb
import pytorch_lightning as pl
torch.serialization.add_safe_globals([argparse.Namespace])
from pytorch_lightning.callbacks import ModelCheckpoint
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Torch cuda version:", torch.version.cuda)
torch.cuda.init()
torch.cuda.set_device(0)

pl.seed_everything(args.seed, workers=True)

if args.wandb:
    _sampler_tag = f'_churn{args.churn}' if args.flow_method == 'sdm' else f'_lambda{args.lambd_}_eta{args.eta}'
    wandb.init(
        settings=wandb.Settings(start_method="fork"),
        project="Promoter3",
        name=f'{args.flow_method}_{args.alpha_max}{_sampler_tag}_seed{args.seed}',
        group=f'{args.flow_method}_{args.alpha_max}{_sampler_tag}',
        config=args,
        mode='online'
    )



trainer = pl.Trainer(
    default_root_dir=os.environ["MODEL_DIR"],
    accelerator="gpu" if torch.cuda.is_available() else 'auto',
    max_steps=args.max_steps,
    num_sanity_val_steps=0,
    limit_train_batches=args.limit_train_batches,
    limit_val_batches=args.limit_val_batches,
    enable_progress_bar=not (args.wandb or args.no_tqdm) or os.environ.get('USER', os.environ.get('LOGNAME', '')) == 'anonymized',
    gradient_clip_val=args.grad_clip,
    callbacks=[
        ModelCheckpoint(
            dirpath=os.environ["MODEL_DIR"],
            filename='fid-{epoch}-{step}' if args.fid_early_stop else '{epoch}-{step}',
            save_top_k=5 if args.fid_early_stop else 1,
            save_last=True,
            monitor='val_sp-mse',
            mode="min",
        ),
    ] + ([
        ModelCheckpoint(
            dirpath=os.environ["MODEL_DIR"],
            filename='perplexity-{epoch}-{step}',
            save_top_k=5,
            monitor='val_perplexity',
            mode="min",
        ),
    ] if args.fid_early_stop else []),
    check_val_every_n_epoch=args.check_val_every_n_epoch,
)

if not args.validate:
    train_ds = PromoterDataset(n_tsses=100000, rand_offset=10, split='train')
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=not args.overfit,
                                               num_workers=args.num_workers)
    print("Len train_ds: ", len(train_ds))

val_ds = PromoterDataset(n_tsses=100000, rand_offset=0, split='valid' if not args.validate_on_test else 'test') if not args.overfit else train_ds
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

print("Len val_ds: ", len(val_ds))
model = PromoterModule(args)

if args.validate:
    trainer.validate(model, train_loader if args.validate_on_train else val_loader, ckpt_path=args.ckpt)
else:
    trainer.fit(model, train_loader, val_loader, ckpt_path=args.ckpt)
