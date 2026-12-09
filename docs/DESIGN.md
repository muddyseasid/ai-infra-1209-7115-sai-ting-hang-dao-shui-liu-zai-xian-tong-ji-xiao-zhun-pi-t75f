# 城市赛艇基地航道时段精排与艇型打散系统设计文档

## 1. 项目定位与核心目标
- **应用领域**：AI/ML - 搜索与推荐（精排重排与多样性/时效约束）
- **工程定位**：面向城市赛艇训练与竞赛基地的纯 Python 3.11 标准库航道调度精排引擎，结合水文特征稳健归一化、温度校准重排、半开泄洪管控窗过滤、艇型滑窗打散与基于 SQLite WAL 的乐观锁策略治理。
- **目标场景**：赛艇俱乐部舵手提交艇型与水文耐受预约请求后，调度后台在规避开闸泄洪风险并防止八人艇连排拥堵的前提下，输出可追溯的航道时段终排单。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `cox_pref_prep` | 舵手请求解析、艇型规格校验、时区归一与候选预筛 | `CLI rank` / `POST /api/lane/rank` | `src/rowing_lane_rank/cox_pref_prep/` | `tests/test_cox_pref_prep.py` |
| `scull_welford_norm` | 流速/横风/浪高/码头距离单趟 Welford 稳健标准化 | `LaneCoordinator.rank_pipeline` | `src/rowing_lane_rank/scull_welford_norm/` | `tests/test_scull_welford_norm.py` |
| `lane_match_ranker` | 极值平移 LogSumExp + 温度缩放 Softmax + 自由能 OOD 拒识 | `POST /api/lane/rank` | `src/rowing_lane_rank/lane_match_ranker/` | `tests/test_lane_match_ranker.py` |
| `shell_type_div_mix` | 艇型滑窗打散与最大余额法航道配额守恒 | `POST /api/lane/diversify` | `src/rowing_lane_rank/shell_type_div_mix/` | `tests/test_shell_type_div_mix.py` |
| `floodgate_rerank` | `[start, end)` 泄洪半开窗过滤、水流衰减加权与批不变重排 | `POST /api/lane/flood-filter` | `src/rowing_lane_rank/floodgate_rerank/` | `tests/test_floodgate_rerank.py` |
| `morning_batch_scheduler` | 晨训混批队列、系统裁定拼批时机、换版后未发出排程重排与内存守卫 | `POST /api/lane/morning-batch` | `src/rowing_lane_rank/morning_batch_scheduler/` | `tests/test_morning_batch_scheduler.py` |
| `regatta_lane_vault` | SQLite WAL `BEGIN IMMEDIATE` 策略发版/回滚与三模块缓存失效 | `CLI policy` / `POST /api/policy/publish` | `src/rowing_lane_rank/regatta_lane_vault/` | `tests/test_regatta_lane_vault.py` |
| `rowing_rank_journal` | SHA-256 哈希链调度凭证台账与原子 JSON 导出 | `GET /api/journal/chain` | `src/rowing_lane_rank/rowing_rank_journal/` | `tests/test_rowing_rank_journal.py` |
| `lane_ranking_eval` | 离线 NDCG@k、MRR、香农多样性评测与空正例分桶防护 | `CLI eval` / `POST /api/eval/ranking` | `src/rowing_lane_rank/lane_ranking_eval/` | `tests/test_lane_ranking_eval.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 泄洪管控窗端点衔接 | 相邻窗口重复计入或紧贴边界时段被误拦截 | 严格按半开区间 `[start, end)` 判定交集与合并阻塞分钟数 | `src/rowing_lane_rank/floodgate_rerank/service.py` | `tests/test_floodgate_rerank.py` |
| 各艇型可用航道整数分配 | 各自四舍五入造成配额总和不等于可用航道数 | 基于 `Decimal` 实现 Hamilton 最大余额法并断言总和守恒 | `src/rowing_lane_rank/shell_type_div_mix/service.py` | `tests/test_shell_type_div_mix.py` |
| 水文监测大常数偏移或零方差行 | 朴素两趟方差产生负值开方 `NaN` 或常数特征除零 | 采用单趟 Welford 在线归约并将 `eps` 置于 `sqrt(var + eps)` 内部 | `src/rowing_lane_rank/scull_welford_norm/service.py` | `tests/test_scull_welford_norm.py` |
| 极端打分与强风浪域外请求 | 指数上溢/下溢或对风暴样本误输出高置信推荐 | 局部极值平移 LogSumExp 配合自由能阈值显式拒识 | `src/rowing_lane_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py` |
| 混长短批量重排推理 | 补齐填充位污染有效请求得分与排序 | 每条请求按独立 `valid_mask` 掩码归约，隔离填充哨兵 | `src/rowing_lane_rank/floodgate_rerank/service.py` | `tests/test_floodgate_rerank.py` |
| 晨训混批（8+ 混入 1x）得分漂移 | 合并候选池做归一化/Softmax 会扰动单人艇匹配分 | 每队请求独立走完整流水线归约，批内仅共享策略快照与泄洪窗编译缓存 | `src/rowing_lane_rank/morning_batch_scheduler/service.py` | `tests/test_morning_batch_scheduler.py` |
| 长短预约扎堆队尾等待 | 长预约占满批次使短预约超等待预算 | 短预约等待预算触发 `SHORT_BOOKING_PROTECTED` 提前切批，批大小/总成本/最大等待三重上限 | `src/rowing_lane_rank/morning_batch_scheduler/service.py` | `tests/test_morning_batch_scheduler.py` |
| 换版/回滚后未发出排程陈旧 | 已排未发出的结果仍绑定旧 `config_hash` | 调度器注册为 vault 失效监听，未 ack 排程按生效策略原地重排并记 `RERANKED_ON_POLICY_ROTATION` | `src/rowing_lane_rank/morning_batch_scheduler/service.py` | `tests/test_morning_batch_scheduler.py` |
| 混批峰值内存膨胀 | 物化大张量或滞留完整摘要使峰值超逐队两倍 | 流式逐队处理仅保留紧凑回执，`tracemalloc` 实测峰值受 `batch_memory_guard_ratio` 守卫 | `src/rowing_lane_rank/morning_batch_scheduler/service.py` | `tests/test_morning_batch_scheduler.py` |
| 策略并发修改与下游缓存陈旧 | 陈旧版本覆盖当前规则或下游沿用旧 `config_hash` | `BEGIN IMMEDIATE` 校验 `expected_version` 并向三模块广播缓存失效 | `src/rowing_lane_rank/regatta_lane_vault/service.py` | `tests/test_regatta_lane_vault.py` |

## 4. 核心一致性与工程不变式
- **模块依赖单向无环**：`lane_coordinator` 编排全链路，`regatta_lane_vault` 仅通过公开 `service` 门面向 `lane_match_ranker`、`floodgate_rerank`、`morning_batch_scheduler` 与 `rowing_rank_journal` 广播 `config_hash` 变更，不存在循环依赖。
- **配置变更可追溯**：每次发版与回滚均单调递增版本号并生成规范化 SHA-256 `config_hash`，所有调度决策记录均写入带前序哈希链接的 `rowing_rank_journal`。
- **批不变性与数值对账**：单条重排与混长短拼批重排得分误差 `< 1e-6`；`±500` 量级 Logits 下 Softmax 相对高精度 `Decimal` 基线误差 `< 1e-6`；晨训混批中每队得分与排位和单独排程完全一致（乱序切批、补齐空位均不扰动）。
- **拼批时机可审计**：每次 `BATCH_DISPATCHED` / `BATCH_DEFERRED` / `RERANKED_ON_POLICY_ROTATION` 决定均落入哈希链台账，回放接口可逐条查证切批原因、成员与等待时长。
- **混批内存有界**：混批峰值内存不得超过逐队排程峰值的两倍（`batch_memory_guard_ratio`），由 `tracemalloc` 实测守护。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，无第三方运行时依赖、无外网请求、无前端页面渲染。
- 非法请求体、越界参数与未知路由均统一返回结构化 HTTP 400 JSON 响应；陈旧策略版本号返回 HTTP 409 JSON 冲突提示。
