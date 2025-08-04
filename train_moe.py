from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import torch
import torch.utils.data
from lib.utils.opts import opts
from lib.utils.logger import Logger
from lib.models.stNet import get_det_net, load_model, save_model
from lib.models.Sparse_Ensemble_MoE_DSFNet import SparseEnsembleMoE_DSFNet
from lib.dataset.coco_rsdata import COCO
from lib.Trainer.ctdet import CtdetTrainer


def main(opt):
    torch.manual_seed(opt.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    print('Creating model...')
    DataTrain = COCO(opt, 'train')
    head = {'hm': DataTrain.num_classes, 'wh': 2, 'reg': 2}

    if opt.model_name == 'SparseEnsembleMoE_DSFNet':
        pretrained_paths = [
            './checkpoint/DSFNet_s1.pth',
            './checkpoint/DSFNet_s2.pth',
            './checkpoint/DSFNet_s3.pth',
        ]
        model = SparseEnsembleMoE_DSFNet(
            heads=head, num_experts=3, top_k=1, pretrained_paths=pretrained_paths
        )
    else:
        model = get_det_net(head, opt.model_name)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr)
    start_epoch = 0

    logger = Logger(opt)

    if opt.load_model != '' and opt.model_name != 'SparseEnsembleMoE_DSFNet':
        model, optimizer, start_epoch = load_model(
            model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)

    trainer = CtdetTrainer(opt, model, optimizer)
    trainer.set_device(opt.gpus, opt.device)

    DataVal = COCO(opt, 'test')
    val_loader = torch.utils.data.DataLoader(
        DataVal, batch_size=1, shuffle=False, num_workers=opt.num_workers, pin_memory=True
    )
    train_loader = torch.utils.data.DataLoader(
        DataTrain, batch_size=opt.batch_size, shuffle=True,
        num_workers=opt.num_workers, pin_memory=True, drop_last=True
    )

    print('Starting training...')
    best = -1
    for epoch in range(start_epoch + 1, opt.num_epochs + 1):
        log_dict_train, _ = trainer.train(epoch, train_loader)
        logger.write(f'epoch: {epoch} |')

        save_model(os.path.join(opt.save_weights_dir, 'model_last.pth'), epoch, model, optimizer)

        for k, v in log_dict_train.items():
            logger.write(f'{k} {v:8f} | ')

        if opt.val_intervals > 0 and epoch % opt.val_intervals == 0:
            save_model(os.path.join(opt.save_weights_dir, f'model_{epoch}.pth'), epoch, model, optimizer)
            with torch.no_grad():
                log_dict_val, _, stats = trainer.val(epoch, val_loader, DataVal.coco, DataVal)
            for k, v in log_dict_val.items():
                logger.write(f'{k} {v:8f} | ')
            logger.write('eval results: ')
            for k in stats.tolist():
                logger.write(f'{k:8f} | ')
            if log_dict_val['ap50'] > best:
                best = log_dict_val['ap50']
                save_model(os.path.join(opt.save_weights_dir, 'model_best.pth'), epoch, model)

        logger.write('\n')
        if epoch in opt.lr_step:
            save_model(os.path.join(opt.save_weights_dir, f'model_{epoch}.pth'), epoch, model, optimizer)
            lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
            print('Drop LR to', lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
    logger.close()


if __name__ == '__main__':
    opts_parser = opts()
    opt = opts_parser.parse()
    opt = opts_parser.init(opt)
    main(opt)