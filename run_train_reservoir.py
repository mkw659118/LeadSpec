"""Entry point for existing reservoir forecasting experiments."""

import argparse
import collections


def get_experiment_name(config):
    # === 构建 exper_detail 字典（基础字段）===
    detail_fields = {
        'Dataset': config.dataset,
        'batchsize': config.bs,
        'Model': config.model,
        'd_model': config.d_model,
        'reservoir': config.reservoir_sensor,
        'epochs' : config.epochs,
        'patience' : config.patience,
        # 'dropout' : config.dropout
    }

    # === 动态添加字段（只有在 config 中存在才加入）===
    optional_fields = [ 'use_memory', 'seq_len', 'pred_len', 'share_weights', 'mem_size' ]
    for field in optional_fields:
        if hasattr(config, field):
            key = field.replace('_', ' ').title().replace(' ', '_')  # e.g. seq_len -> Seq_Len
            detail_fields[key] = getattr(config, field)

    # === 构建字符串 ===
    exper_detail = ', '.join(f"{k} : {v}" for k, v in detail_fields.items())
    filename = '_'.join(f"{k.replace('_', '')}{v}" for k, v in detail_fields.items())
    return filename, exper_detail


def prepare_data(config):
    # data prepare
    import pandas as pd

    trainX = pd.read_csv(
        "./datasets/" + config.dataset + "/" + config.reservoir_sensor + ".tsv", sep="\t"
    )
    trainX.columns = ["datetime", "value"]
    trainX.sort_values("datetime", inplace=True)
    return trainX

def RunExperiments(log, config):
    import numpy as np
    from data_provider.DS_base import DS
    from exp.exp_model import Model
    import utils.model_efficiency
    from utils.utils import set_seed

    log('*' * 20 + 'Experiment Start' + '*' * 20)
    metrics = collections.defaultdict(list)

    for runId in range(config.rounds):
        set_seed(config.seed + runId)
        trainX = prepare_data(config)
        datamodule = DS(config, trainX)
        print("[debug] datamodule 获取成功")
        
        model = Model(config)
        log.plotter.reset_round()
        results = model.RunOnce(config, runId, model, datamodule, log)
        for key in results:
            metrics[key].append(results[key])
        log.plotter.append_round()

    log('*' * 20 + 'Experiment Results:' + '*' * 20)
    log(log.exper_detail)
    log(f'Train_length : {len(datamodule.train_data_loader.dataset)} Valid_length : {len(datamodule.val_data_loader.dataset)} Test_length : {len(datamodule.test_data_loader.dataset)}')

    for key in metrics:
        log(f'{key}: {np.mean(metrics[key]):.4f} ± {np.std(metrics[key]):.4f}')
    try:
        flops, params, inference_time = utils.model_efficiency.get_efficiency(datamodule, Model(config), config)
        log(f"Flops: {flops:.0f}")
        log(f"Params: {params:.0f}")
        log(f"Inference time: {inference_time:.2f} ms")
    except Exception as e:
        log('Skip the efficiency calculation')

    log.save_in_log(metrics)

    if config.record:
        log.save_result(metrics)
        log.plotter.record_metric(metrics)
    log('*' * 20 + 'Experiment Success' + '*' * 20)
    log.end_the_experiment(model)
    return metrics


def run(config):
    import torch
    from utils.exp_logger import Logger
    from utils.exp_metrics_plotter import MetricsPlotter
    from utils.utils import set_settings

    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('high')
    set_settings(config)
    filename, exper_detail = get_experiment_name(config)
    plotter = MetricsPlotter(filename, config)
    log = Logger(filename, exper_detail, plotter, config)
    metrics = RunExperiments(log, config)
    return metrics


def main():
    from utils.exp_config import get_config

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        type=str,
        default='ExtremeLSTMMemoConfig'
    )

    args, _ = parser.parse_known_args()

    config = get_config(args.config)
    return run(config)


if __name__ == '__main__':
    main()
