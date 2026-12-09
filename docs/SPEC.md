# 城市赛艇基地航道精排引擎契约与数值规范 (`SPEC`)

## 1. 数据与时间区间契约
- **时间戳与时区**：所有预约时段与泄洪管控窗在接入层统一解析为 UTC 分钟级整数 `[start_epoch_min, end_epoch_min)`，同时保留标准化 ISO-8601 UTC 字符串。
- **半开区间交集语义**：两区间 `[a_start, a_end)` 与 `[b_start, b_end)` 相交当且仅当 `a_start < b_end and b_start < a_end`。若航道槽位结束时刻恰好等于泄洪开始时刻（`slot_end == gate_start`），判定为安全衔接、不阻塞。
- **艇型规格表**：
  - `1x`（单人双桨）：最小水深 `1.4 m`，最小航宽 `2.8 m`，默认横风上限 `6.5 m/s`
  - `2x`（双人双桨）：最小水深 `1.6 m`，最小航宽 `3.4 m`，默认横风上限 `7.5 m/s`
  - `4x`（四人双桨）：最小水深 `1.8 m`，最小航宽 `4.2 m`，默认横风上限 `8.5 m/s`
  - `4-`（四人单桨）：最小水深 `1.8 m`，最小航宽 `4.2 m`，默认横风上限 `8.5 m/s`
  - `8+`（八人单桨）：最小水深 `2.2 m`，最小航宽 `5.5 m`，默认横风上限 `9.5 m/s`

## 2. 核心数学公式与数值容限
- **Welford 单趟在线归约**：
  - 递推更新：`delta = x - mean_k`, `mean_{k+1} = mean_k + delta / (k + 1)`, `M2_{k+1} = M2_k + delta * (x - mean_{k+1})`。
  - 方差与标准差：`var = max(0.0, M2 / N)`，`std = sqrt(var + eps)`，默认 `eps = 1e-8`。
- **局部极值平移 LogSumExp 与温度缩放 Softmax**：
  - `z_scaled = logit / T`（`T > 0`），`m = max(z_scaled)`，`LSE = m + log(sum(exp(z_scaled - m)))`，`p_i = exp(z_scaled_i - m) / sum(exp(z_scaled - m))`。
  - 数值容限：在 `±500` Logits 区间内，相对 70 位 `Decimal` 参考结果最大绝对误差 `< 1e-6`。
- **自由能域外拒识（OOD）**：
  - `E = -T * LSE`。当 `E > free_energy_threshold` 或横风/浪高越过安全包线时，显式返回 `REJECTED_OOD` 与空推荐列表。
- **最大余额法配额守恒**：
  - 对可用航道总数 `N` 与目标权重 `{w_s}`，先取 `floor(N * w_s / sum(w))`，剩余名额按精确 `Decimal` 余数降序分配，恒满足 `sum(allocations) == N`。
- **水流临近衰减与批不变性**：
  - 距最近泄洪窗边界 `d <= calm_buffer_minutes` 时，`decay_weight = 1 - A * exp(-d / tau)`。
  - 单条推理与混长短填充批推理输出得分绝对差 `< 1e-6`。

## 3. 退化与异常原因码
| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `INVALID_SHELL_TYPE` / `UNKNOWN_SHELL_TYPE` | `cox_pref_prep` | 艇型缺失或不在支持目录内 |
| `INVALID_BOOKING_WINDOW` | `cox_pref_prep` | 预约 `end_time <= start_time` |
| `DEPTH_INSUFFICIENT` / `WIDTH_INSUFFICIENT` | `cox_pref_prep` | 候选航道水深或航宽低于艇型要求 |
| `ZERO_VARIANCE_FEATURE` / `LARGE_OFFSET_STABILIZED` | `scull_welford_norm` | 全常数特征防除零或大偏移稳定化诊断 |
| `FREE_ENERGY_EXCEEDED` / `ALL_LANES_WEATHER_OOD` | `lane_match_ranker` | 超自由能阈值或强风浪域外拒识 |
| `FLOODGATE_DISCHARGE_CONFLICT` | `floodgate_rerank` | 航道时段与半开泄洪管控窗相交 |
| `BATCH_FULL` / `COST_CAP_REACHED` / `MAX_WAIT_REACHED` | `morning_batch_scheduler` | 批大小/批总成本/最大等待上限触发的切批原因码 |
| `SHORT_BOOKING_PROTECTED` / `WAITING_FOR_BATCH_FILL` | `morning_batch_scheduler` | 短预约等待预算耗尽提前切批 / 暂缓发批等待凑批 |
| `RERANKED_ON_POLICY_ROTATION` | `morning_batch_scheduler` | 换版或回滚后未发出排程已按生效策略重新排位 |
| `UNKNOWN_TICKET` / `INVALID_BATCH_REQUEST` | `morning_batch_scheduler` | 重复或未知票据确认 / 非法混批请求体 |
| `STALE_POLICY_VERSION` | `regatta_lane_vault` | `expected_version != active_version` 乐观锁拒绝 |
| `EMPTY_RELEVANT_SET` / `ALL_NEGATIVE_BUCKET` | `lane_ranking_eval` | 空正例集或全负例评测保护分桶 |
