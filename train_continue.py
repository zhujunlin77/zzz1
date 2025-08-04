from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

import torch
import torch.utils.data
from lib.utils.opts import opts
from lib.utils.logger import Logger
from datetime import datetime

from lib.models.stNet import get_det_net, load_model, save_model
from lib.dataset.coco_rsdata import COCO
from lib.Trainer.ctdet import CtdetTrainer


def main(opt):
    torch.manual_seed(opt.seed)

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')


    val_intervals = opt.val_intervals

    DataVal = COCO(opt, 'test')

    val_loader = torch.utils.data.DataLoader(
        DataVal,
        batch_size=1,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True
    )

    DataTrain = COCO(opt, 'train')

    base_s = DataTrain.coco

    train_loader = torch.utils.data.DataLoader(
        DataTrain,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True
    )

    print('Creating model...')
    head = {'hm': DataTrain.num_classes, 'wh': 2, 'reg': 2}
    model = get_det_net(head, opt.model_name)  # 建立模型

    print(opt.model_name)

    optimizer = torch.optim.Adam(model.parameters(), opt.lr)  # 设置优化器

    start_epoch = 0

    if (not os.path.exists(opt.save_dir)):
        os.mkdir(opt.save_dir)

    if (not os.path.exists(opt.save_results_dir)):
        os.mkdir(opt.save_results_dir)

    logger = Logger(opt)

    # ==================== 修改部分：加载预训练模型 ====================

    # 检查是否有指定的预训练模型路径
    if opt.load_model != '':
        print(f"📂 正在加载模型: {opt.load_model}")

        if os.path.exists(opt.load_model):
            try:
                # 方法1：使用原有的load_model函数（如果支持完整checkpoint）
                if opt.resume:
                    print("🔄 继续训练模式：加载完整的训练状态")
                    model, optimizer, start_epoch = load_model(
                        model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)
                    print(f"✅ 从第 {start_epoch} 轮继续训练")
                else:
                    print("🆕 微调模式：只加载模型权重")
                    # 只加载模型权重，不加载训练状态
                    model, _, _ = load_model(
                        model, opt.load_model, None, False, opt.lr, opt.lr_step)
                    start_epoch = 0  # 从第0轮开始
                    print("✅ 模型权重加载成功，将从第0轮开始训练")

            except Exception as e:
                print(f"⚠️  使用原有load_model函数失败: {e}")
                print("🔧 尝试直接加载模型权重...")

                try:
                    # 方法2：直接加载模型权重
                    checkpoint = torch.load(opt.load_model, map_location='cpu')

                    if isinstance(checkpoint, dict):
                        if 'state_dict' in checkpoint:
                            # 完整的checkpoint格式
                            model.load_state_dict(checkpoint['state_dict'])

                            if opt.resume and 'epoch' in checkpoint:
                                start_epoch = checkpoint['epoch']
                                print(f"📍 从checkpoint第 {start_epoch} 轮继续训练")

                                # 尝试加载优化器状态
                                if 'optimizer' in checkpoint:
                                    try:
                                        optimizer.load_state_dict(checkpoint['optimizer'])
                                        print("✅ 优化器状态加载成功")
                                    except Exception as opt_e:
                                        print(f"⚠️  优化器状态加载失败: {opt_e}")
                                        print("🔧 将使用新的优化器状态")
                            else:
                                start_epoch = 0
                                print("🆕 只加载模型权重，从第0轮开始训练")

                        elif 'model' in checkpoint:
                            # 另一种checkpoint格式
                            model.load_state_dict(checkpoint['model'])
                            start_epoch = checkpoint.get('epoch', 0) if opt.resume else 0
                            print(f"✅ 模型加载成功，从第 {start_epoch} 轮开始")

                        else:
                            # 尝试直接加载
                            model.load_state_dict(checkpoint)
                            start_epoch = 0
                            print("✅ 直接加载模型权重成功")

                    else:
                        # checkpoint本身就是state_dict
                        model.load_state_dict(checkpoint)
                        start_epoch = 0
                        print("✅ 模型权重加载成功")

                except Exception as load_e:
                    print(f"❌ 模型加载失败: {load_e}")
                    print("🚫 将从头开始训练")
                    start_epoch = 0
        else:
            print(f"❌ 模型文件不存在: {opt.load_model}")
            print("🚫 将从头开始训练")
            start_epoch = 0
    else:
        print("🆕 没有指定预训练模型，从头开始训练")
        start_epoch = 0

    # ==================== 修改部分结束 ====================

    trainer = CtdetTrainer(opt, model, optimizer)
    trainer.set_device(opt.gpus, opt.device)

    print('Starting training...')
    print(f"🎯 训练配置:")
    print(f"   起始轮次: {start_epoch}")
    print(f"   总轮次: {opt.num_epochs}")
    print(f"   学习率: {opt.lr}")
    print(f"   批量大小: {opt.batch_size}")
    print(f"   验证间隔: {val_intervals}")

    best = -1

    for epoch in range(start_epoch + 1, opt.num_epochs + 1):
        print(f"\n📊 开始第 {epoch}/{opt.num_epochs} 轮训练...")

        log_dict_train, _ = trainer.train(epoch, train_loader)

        logger.write('epoch: {} |'.format(epoch))

        # 保存最新模型
        save_model(os.path.join(opt.save_dir, 'model_last.pth'),
                   epoch, model, optimizer)

        # 记录训练日志
        for k, v in log_dict_train.items():
            logger.write('{} {:8f} | '.format(k, v))

        print(f"📈 第 {epoch} 轮训练完成:")
        for k, v in log_dict_train.items():
            print(f"   {k}: {v:.6f}")

        # 验证和保存逻辑
        if val_intervals > 0 and epoch % val_intervals == 0:
            print(f"🔍 开始第 {epoch} 轮验证...")

            # 保存当前轮次模型
            save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)),
                       epoch, model, optimizer)

            # 验证
            with torch.no_grad():
                log_dict_val, preds, stats = trainer.val(epoch, val_loader, base_s, DataVal)

            # 记录验证日志
            for k, v in log_dict_val.items():
                logger.write('{} {:8f} | '.format(k, v))

            logger.write('eval results: ')
            for k in stats.tolist():
                logger.write('{:8f} | '.format(k))

            print(f"📊 第 {epoch} 轮验证完成:")
            for k, v in log_dict_val.items():
                print(f"   {k}: {v:.6f}")

            # 保存最佳模型
            if log_dict_val['ap50'] > best:
                best = log_dict_val['ap50']
                save_model(os.path.join(opt.save_dir, 'model_best.pth'),
                           epoch, model)
                print(f"🎉 发现更好的模型! AP50: {best:.6f}")
        else:
            # 非验证轮次也保存最新模型
            save_model(os.path.join(opt.save_dir, 'model_last.pth'),
                       epoch, model, optimizer)

        logger.write('\n')

        # 学习率调整
        if epoch in opt.lr_step:
            save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)),
                       epoch, model, optimizer)
            lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
            print(f'📉 调整学习率到: {lr}')
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

    print("🎊 训练完成!")
    print(f"💎 最佳AP50: {best:.6f}")
    logger.close()


if __name__ == '__main__':
    opt = opts().parse()

    # ==================== 添加命令行参数处理 ====================

    # 如果没有通过命令行指定，可以在这里设置默认值
    opt.load_model = './checkpoint/DSFNet.pth'  # 修改为你的实际路径
    print(f"🔧 使用默认模型路径: {opt.load_model}")

    if not hasattr(opt, 'resume'):
        opt.resume = True  # 设置为True表示继续训练，False表示只加载权重

    # 确保有保存目录
    if not hasattr(opt, 'save_dir') or opt.save_dir == '':
        opt.save_dir = './checkpoints'

    if not hasattr(opt, 'save_results_dir') or opt.save_results_dir == '':
        opt.save_results_dir = './results'

    print("🚀 开始训练流程...")
    print(f"📂 模型路径: {opt.load_model}")
    print(f"🔄 继续训练: {opt.resume}")
    print(f"💾 保存目录: {opt.save_dir}")

    main(opt)
