# Author  : mkw
# Desc    : Abilene dataset loader with first-order diff normalization + second diff + raw input features
# Shape   : raw data [T, C] = [3000, 144]
# X 特征拼接版本: [一阶差分标准化, 二阶差分原始值, 原始值]

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from torch.utils.data import DataLoader, Dataset


class TimeSeriesDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        config,
        id_offset: int = 0,
        stride: int = 96,
    ):
        self.x = x
        self.y = y
        self.id_offset = int(id_offset)
        self.stride = int(stride)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = self.x[idx]
        y = self.y[idx]

        # 当前模型没有真正使用 x_mark，保留占位
        x_mark = np.zeros((x.shape[0], 4), dtype=np.float32)

        # sample_id 表示这个窗口在原始全序列中的起始位置
        sample_id = np.int64(self.id_offset + idx * self.stride)

        return (
            x.astype(np.float32),
            x_mark,
            y.astype(np.float32),
            sample_id,
        )


@dataclass
class SplitSizes:
    train: int
    val: int
    test: int


class DS:
    """Abilene multivariate time-series dataset with concatenated input features.

    X feature order on the last dimension:
        [first-order diff normalized, second-order diff raw, raw value]

    For raw data [T, C], model input X becomes [N, seq_len, 3 * C].
    Label Y remains first-order diff normalized [N, pred_len, 1], so the
    original recover_level_from_diff() evaluation path is unchanged.
    """

    def __init__(self, config, trainX=None):
        del trainX

        self.config = config
        self.seq_len = int(self.config.seq_len)
        self.pred_len = int(self.config.pred_len)
        self.stride = int(getattr(self.config, "stride", 1))

        self.data_root = getattr(self.config, "path", "./datasets")
        self.dataset = getattr(self.config, "dataset", "Abilene")
        self.data_file = getattr(self.config, "data_file", "Abilene_single.csv")

        self.data_path = os.path.join(
            self.data_root,
            self.dataset,
            self.data_file,
        )


        self.target_col = int(getattr(self.config, "target_col", 0))
        self.target_dim = 1
        self.num_vars = None
        self.input_feature_dim = None

        setattr(self.config, "target_col", self.target_col)
        setattr(self.config, "target_dim", self.target_dim)

        # 原始数据，评估阶段累加还原会用到
        self.raw_data = None

        # 差分归一化参数，形状都是 [C]
        self.mean = None
        self.std = None
        self.mini = 0.0

        # 训练集阈值，用于 Tail / level 指标
        self.tail_q90 = 0.0
        self.raw_q90 = 0.0
        self.raw_q99 = 0.0

        self.train_data_loader = None
        self.val_data_loader = None
        self.test_data_loader = None

        self._load_and_build()

    def _load_csv(self) -> np.ndarray:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"CSV file not found: {self.data_path}")

        data = np.loadtxt(self.data_path, delimiter=",")

        # 单变量数据可能被 np.loadtxt 读成 [T]，统一转成 [T, 1]
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        if data.ndim != 2:
            raise ValueError(f"Expected 2D array [T, C], got shape {data.shape}")

        if np.isnan(data).any():
            raise ValueError("NaN found in csv.")

        # 直接从数据本身推断变量数
        self.num_vars = int(data.shape[1])

        # X 会在最后一维拼接三类特征：
        #   1) 一阶差分标准化值
        #   2) 二阶差分原始值
        #   3) 原始值
        # 因此模型实际输入维度是 3 * C。
        self.input_feature_dim = self.num_vars * 3

        # 回写 config，给后面的模型初始化用。
        # num_vars 保留原始变量数 C；enc_in 表示模型实际输入维度 3C。
        setattr(self.config, "num_vars", self.num_vars)
        setattr(self.config, "input_feature_dim", self.input_feature_dim)
        setattr(self.config, "enc_in", self.input_feature_dim)

        # 现在才检查 target_col 是否越界
        if not 0 <= self.target_col < self.num_vars:
            raise ValueError(
                f"target_col={self.target_col} is out of range. "
                f"Data has {self.num_vars} variables."
            )

        return data.astype(np.float32)

    def _split_ratio(self, n: int) -> Tuple[SplitSizes, Tuple[int, int]]:
        train_size = int(n * 0.7)
        val_size = int(n * 0.1)
        test_size = n - train_size - val_size

        train_end = train_size
        val_end = train_size + val_size

        return SplitSizes(train_size, val_size, test_size), (train_end, val_end)

    @staticmethod
    def _first_order_diff(data: np.ndarray) -> np.ndarray:
        """
        模拟你原来的 r_log_std_normalization 做法：

        原单变量逻辑：
            data1 = data[1:]
            data2[i] = data[i+1] - data[i]
            c = np.array([1] + data2)

        多变量版本：
            data: [T, C]
            diff: [T, C]
            diff[0, :] = 1
            diff[t, :] = data[t, :] - data[t-1, :]
        """
        diff = np.zeros_like(data, dtype=np.float32)
        diff[0, :] = 1.0
        diff[1:, :] = data[1:, :] - data[:-1, :]
        return diff

    @staticmethod
    def _second_order_diff(data: np.ndarray) -> np.ndarray:
        """
        计算二阶差分原始值，不做标准化。

        data: [T, C]
        second_diff: [T, C]

        定义：
            second_diff[t] = (data[t] - data[t-1]) - (data[t-1] - data[t-2])
                           = data[t] - 2 * data[t-1] + data[t-2]

        前两个时间步没有完整二阶差分历史，置为 0。
        """
        second_diff = np.zeros_like(data, dtype=np.float32)
        second_diff[2:, :] = data[2:, :] - 2.0 * data[1:-1, :] + data[:-2, :]
        return second_diff

    @classmethod
    def _diff_std_normalization(
        cls,
        data: np.ndarray,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        First-order difference followed by z-score normalization.

        data: [T, C]
        return:
            norm: [T, C]
            mean: [C]
            std:  [C]
            mini: kept for compatibility with the old dataset API
        """
        diff = cls._first_order_diff(data)

        if mean is None:
            mean = np.nanmean(diff, axis=0)
        if std is None:
            std = np.nanstd(diff, axis=0)

        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)

        mean = np.where(np.isnan(mean), 0.0, mean)
        std = np.where((std == 0) | np.isnan(std), 1.0, std)

        norm = (diff - mean) / std
        mini = 0.0

        return norm.astype(np.float32), mean.astype(np.float32), std.astype(np.float32), mini

    def _fit_diff_normalizer(self, train_raw: np.ndarray):
        """
        只用训练集拟合差分归一化参数，避免验证/测试泄漏。
        """
        _, self.mean, self.std, self.mini = self._diff_std_normalization(train_raw)

    def _transform_diff(self, raw: np.ndarray) -> np.ndarray:
        """
        使用训练集 mean/std，把原始序列转成标准化一阶差分序列。
        """
        norm, _, _, _ = self._diff_std_normalization(
            raw,
            mean=self.mean,
            std=self.std,
        )
        return norm

    def _make_windows(
        self,
        diff_norm: np.ndarray,
        second_diff_raw: np.ndarray,
        raw: np.ndarray,
    ):
        """
        构造窗口。

        diff_norm:       [T, C] 一阶差分标准化值
        second_diff_raw: [T, C] 二阶差分原始值，不做标准化
        raw:             [T, C] 原始值，不做标准化

        return:
            x: [N, seq_len, 3 * C]
               最后一维拼接顺序为：
               [一阶差分标准化, 二阶差分原始值, 原始值]
            y: [N, pred_len, 1]
               仍然是一阶差分标准化后的目标列。

        注意：这里只增强 X，不改变 Y。
        模型仍然预测一阶差分标准化值，评估阶段继续通过
        recover_level_from_diff() 反归一化并累加还原。
        """
        if diff_norm.shape != second_diff_raw.shape or diff_norm.shape != raw.shape:
            raise ValueError(
                "diff_norm, second_diff_raw and raw must have the same shape. "
                f"Got diff_norm={diff_norm.shape}, "
                f"second_diff_raw={second_diff_raw.shape}, raw={raw.shape}"
            )

        total = diff_norm.shape[0] - self.seq_len - self.pred_len + 1

        if total <= 0:
            raise ValueError(
                f"Sequence too short: T={diff_norm.shape[0]}, "
                f"seq_len={self.seq_len}, pred_len={self.pred_len}"
            )

        x_list = []
        y_list = []

        for start in range(0, total, self.stride):
            y_start = start + self.seq_len
            y_end = y_start + self.pred_len

            x_diff_norm = diff_norm[start : start + self.seq_len, :]
            x_second_diff_raw = second_diff_raw[start : start + self.seq_len, :]
            x_raw = raw[start : start + self.seq_len, :]

            # [seq_len, C] + [seq_len, C] + [seq_len, C]
            # -> [seq_len, 3C]
            x = np.concatenate(
                [x_diff_norm, x_second_diff_raw, x_raw],
                axis=-1,
            )

            # y 不拼接，仍然只预测目标列的一阶差分标准化值。
            y = diff_norm[y_start:y_end, self.target_col : self.target_col + 1]

            x_list.append(x)
            y_list.append(y)

        x = np.stack(x_list, axis=0).astype(np.float32)
        y = np.stack(y_list, axis=0).astype(np.float32)

        return x, y

    def _load_and_build(self):
        data = self._load_csv()
        self.raw_data = data

        split_sizes, (train_end, val_end) = self._split_ratio(len(data))

        train_raw = data[:train_end]

        # 验证集和测试集保留前 seq_len 个历史点作为输入上下文
        val_start = max(0, train_end - self.seq_len)
        test_start = max(0, val_end - self.seq_len)

        val_raw = data[val_start:val_end]
        test_raw = data[test_start:]

        # 只用训练集拟合差分归一化参数
        self._fit_diff_normalizer(train_raw)

        train_norm = self._transform_diff(train_raw)
        val_norm = self._transform_diff(val_raw)
        test_norm = self._transform_diff(test_raw)

        # 二阶差分原始值，不做标准化。
        train_second_diff = self._second_order_diff(train_raw)
        val_second_diff = self._second_order_diff(val_raw)
        test_second_diff = self._second_order_diff(test_raw)

        x_train, y_train = self._make_windows(
            train_norm,
            train_second_diff,
            train_raw,
        )
        x_val, y_val = self._make_windows(
            val_norm,
            val_second_diff,
            val_raw,
        )
        x_test, y_test = self._make_windows(
            test_norm,
            test_second_diff,
            test_raw,
        )

        # ===== 计算训练集点级 |diff| q90（用于 Tail 指标） =====
        # 多变量场景下，y_train 的形状是 [N, pred_len, C]。
        # y_train 是标准化一阶差分，因此先反归一化成原始差分，
        # 再把所有窗口、所有预测步、所有变量展开后计算分位数。
        train_diff_raw = self.inverse_diff_norm(y_train)
        all_diff_vals = np.abs(train_diff_raw).reshape(-1)
        all_diff_vals = all_diff_vals[np.isfinite(all_diff_vals)]

        if len(all_diff_vals) > 0:
            self.tail_q90 = float(np.quantile(all_diff_vals, 0.90))
        else:
            self.tail_q90 = 0.0

        setattr(self.config, "tail_q90", self.tail_q90)
        print(f"[Tail Threshold] |diff| q90={self.tail_q90:.6f}")

        # ===== 计算训练集点级原始值 q90/q99（用于 level 指标） =====
        # y_train 对应的原始值区间是：
        # raw[start + seq_len : start + seq_len + pred_len]
        # 多变量场景下同样展开所有窗口、所有预测步、所有变量。
        raw_y_list = []
        total = train_raw.shape[0] - self.seq_len - self.pred_len + 1

        for start in range(0, total, self.stride):
            y_start = start + self.seq_len
            y_end = y_start + self.pred_len
            raw_y = train_raw[y_start:y_end, self.target_col : self.target_col + 1]
            raw_y_list.append(raw_y)

        if len(raw_y_list) > 0:
            all_raw_vals = np.stack(raw_y_list, axis=0).astype(np.float32).reshape(-1)
            all_raw_vals = all_raw_vals[np.isfinite(all_raw_vals)]

            if len(all_raw_vals) > 0:
                self.raw_q90 = float(np.quantile(all_raw_vals, 0.90))
                self.raw_q99 = float(np.quantile(all_raw_vals, 0.99))
            else:
                self.raw_q90 = 0.0
                self.raw_q99 = 0.0
        else:
            self.raw_q90 = 0.0
            self.raw_q99 = 0.0

        setattr(self.config, "raw_q90", self.raw_q90)
        setattr(self.config, "raw_q99", self.raw_q99)

        print(
            f"[Raw Threshold] value q90={self.raw_q90:.6f}, "
            f"q99={self.raw_q99:.6f}"
        )

        batch_size = int(self.config.bs)
        num_workers = int(getattr(self.config, "num_workers", 0))

        self.train_data_loader = DataLoader(
            TimeSeriesDataset(
                x_train,
                y_train,
                self.config,
                id_offset=0,
                stride=self.stride,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        self.val_data_loader = DataLoader(
            TimeSeriesDataset(
                x_val,
                y_val,
                self.config,
                id_offset=val_start,
                stride=self.stride,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        self.test_data_loader = DataLoader(
            TimeSeriesDataset(
                x_test,
                y_test,
                self.config,
                id_offset=test_start,
                stride=self.stride,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        print(
            f"[Dataset] raw shape: {data.shape}, "
            f"T={data.shape[0]}, C={data.shape[1]}"
        )
        print(
            f"[Dataset] split points: "
            f"train_end={train_end}, val_end={val_end}"
        )
        print(
            f"[Dataset] raw split lengths with context: "
            f"train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}"
        )
        print(
            "[Dataset] windows:",
            f"x_train={x_train.shape}, y_train={y_train.shape}",
            f"x_val={x_val.shape}, y_val={y_val.shape}",
            f"x_test={x_test.shape}, y_test={y_test.shape}",
        )
        print(
            f"[Dataset] input feature concat: "
            f"num_vars={self.num_vars}, enc_in={self.input_feature_dim}, "
            f"feature_order=[diff_norm, second_diff_raw, raw]"
        )
        print(
            f"[Dataset] many-to-one target: "
            f"target_col={self.target_col}, target_dim={self.target_dim}"
        )
        print(
            f"[Dataset] diff norm mean/std shape: "
            f"mean={self.mean.shape}, std={self.std.shape}"
        )

    def inverse_diff_norm(self, diff_norm: np.ndarray) -> np.ndarray:
        """
        把标准化差分还原成原始差分。

        diff_norm: [..., C] or [..., 1]
        return:    [..., C] or [..., 1]
        """
        diff_norm = np.asarray(diff_norm)

        if diff_norm.shape[-1] == self.target_dim:
            mean = self.mean[self.target_col : self.target_col + 1]
            std = self.std[self.target_col : self.target_col + 1]
        else:
            mean = self.mean
            std = self.std

        return diff_norm * std + mean

    def recover_level_from_diff(
        self,
        diff_norm: np.ndarray,
        sample_ids: np.ndarray,
    ) -> np.ndarray:
        """
        将预测的标准化差分累加还原成原始值。

        diff_norm:  [B, pred_len, C]
        sample_ids: [B]，每个窗口在原始序列中的起始位置

        对每个样本：
            anchor = raw_data[start + seq_len - 1]
            pred_raw = anchor + cumsum(pred_diff_raw)
        """
        diff_raw = self.inverse_diff_norm(diff_norm)

        sample_ids = np.asarray(sample_ids).astype(np.int64)
        anchor_index = sample_ids + self.seq_len - 1

        if diff_norm.shape[-1] == self.target_dim:
            anchors = self.raw_data[
                anchor_index,
                self.target_col : self.target_col + 1,
            ]  # [B, 1]
        else:
            anchors = self.raw_data[anchor_index]  # [B, C]

        recovered = anchors[:, None, :] + np.cumsum(diff_raw, axis=1)

        return recovered.astype(np.float32)

    def get_train_data_loader(self):
        return self.train_data_loader

    def get_val_data_loader(self):
        return self.val_data_loader

    def get_test_data_loader(self):
        return self.test_data_loader

    def get_mean(self):
        return self.mean

    def get_std(self):
        return self.std

    def get_raw_data(self):
        return self.raw_data
