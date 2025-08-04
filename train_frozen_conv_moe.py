from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import torch
import torch.utils.data
from lib.utils.opts import opts
from lib.utils.logger import Logger
from lib.models.stNet import save_model
# ==================== [核心修改 1: 导入新模型] ====================
from lib.models.Frozen_Conv_MoE_DSFNet import FrozenConvMoE_DSFNet
# =================================================================
from lib.dataset.coco_rsdata import COCO
from lib.Trainer.ctdet import CtdetTrainer


def main(opt):
    torch.manual_seed(opt.seed)
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    DataTrain = COCO(opt, 'train')
    train_loader = torch.utils.data.DataLoader(
        DataTrain, batch_size=opt.batch_size, shuffle=True,
        num_workers=opt.num_workers, pin_memory=True, drop_last=True
    )
    DataVal = COCO(opt, 'test')
    val_loader = torch.utils.data.DataLoader(
        DataVal, batch_size=1, shuffle=False,
        num_workers=opt.num_workers, pin_memory=True
    )

    print('Creating model...')
    head = {'hm': DataTrain.num_classes, 'wh': 2, 'reg': 2}

    pretrained_paths = [
        './checkpoint/DSFNet_s1.pth',
        './checkpoint/DSFNet_s2.pth',
        './checkpoint/DSFNet_s3.pth',
    ]

    # ==================== [核心修改 2: 实例化新模型] ====================
    model = FrozenConvMoE_DSFNet(
        heads=head,
        num_experts=3,
        top_k=1,  # 强制 top_k=1 实现0/1选择
        pretrained_paths=pretrained_paths
    )
    # =================================================================

    print("Setting up optimizer for Gating Network ONLY...")
    optimizer = torch.optim.Adam(model.gating_network.parameters(), opt.lr)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   - 总参数量: {total_params / 1e6:.2f}M")
    print(f"   - 可训练参数量 (门控网络): {trainable_params}")
    assert trainable_params > 0 and trainable_params < total_params, "参数冻结失败!"
    print("✅ 参数冻结验证成功!")

    start_epoch = 0
    logger = Logger(opt)

    trainer = CtdetTrainer(opt, model, optimizer)
    trainer.set_device(opt.gpus, opt.device)

    print('Starting training of the Gating Network...')
    best = -1
    for epoch in range(start_epoch + 1, opt.num_epochs + 1):
        log_dict_train, _ = trainer.train(epoch, train_loader)
        logger.write(f'epoch: {epoch} |')

        save_model(os.path.join(opt.save_weights_dir, 'model_last.pth'), epoch, model, optimizer)

        for k, v in log_dict_train.items():
            logger.write(f'{k} {v:8f} | ')

        if opt.val_intervals > 0 and epoch % opt.val_intervals == 0:
            with torch.no_grad():
                log_dict_val, _, stats = trainer.val(epoch, val_loader, DataVal.coco, DataVal)
            for k, v in log_dict_val.items():
                logger.write(f'{k} {v:8f} | ')
            if log_dict_val['ap50'] > best:
                best = log_dict_val['ap50']
                save_model(os.path.join(opt.save_weights_dir, 'model_best.pth'), epoch, model)

        logger.write('\n')
        if epoch in opt.lr_step:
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