# 2026-11-18 目录迁移

旧工作区路径：`experiments/spectral_perturbation_20261117`。新仓库路径：`experiments/sensitivity/spectral_perturbation_20261117`。

数据、模型权重、预测和历史审计记录按原字节保留。活跃脚本仅调整项目根目录和跨包路径；修改前源码及逐文件哈希位于 `audits/directory_migration_20261118/`。

原 README/报告中的外层命令和完整性快照记录的是历史布局，不可直接套用；原保护脚本可能按旧路径拒绝执行，不应覆盖旧清单以绕过检查。

迁移后的五种子结果复算入口见仓库 `docs/FIVE_SEED_HANDOFF.md`。它读取冻结预测、校验固定划分并同时计算 CIE 1976 与 CIEDE2000，写入新的输出目录，不重写历史结果。
