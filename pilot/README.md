# 两阶段持续学习预实验

[结果与解释](../docs/pilot-results.md) · [冻结设计](setup/MedicalRSI_CL_Codex_Pilot_Plan.md) · [机器可读协议](setup/MedicalRSI_CL_Pilot_Protocol.json)

本目录保存已运行的两阶段训练、冻结评测和统计入口。每阶段有 6 个工作流，训练集 120 例、测试集 60 例。S2 继承 C1 的 LoRA、持久技能和优化器，旧工作流不回放。此前独立复现的第四轮权重仅用于判断何时释放 GPU，预实验从 43 条 S1 示范重新暖启动。

## 运行映射

- 基础代码为 [MedicalRSI 固定版本](https://github.com/REAL-Lab-NU/MedicalRSI/tree/f3584ea1cd2919add8ae40c7738d25022e74b07a)。在实验服务器上将该版本完整的 `medicalrsi/` 复制到 `setup/medicalrsi/`，再覆盖本仓库同名的六个模块，保留上游的其他模块、提示词和 grader。运行环境版本见 [environment.json](results/environment.json)。模型为 Qwen/Qwen3.5-9B，修订号为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。
- 服务器上以独立 20 GB 挂载卷作为工作目录，文件系统外的镜像名为 `../pilot.volume`。在工作目录提供 `cases`（v0.1 阶段包）、`reference`（固定版数据目录）、`weights`（基础模型）、`snapshot`（FHIR 快照）四个只读输入，并准备 `logs`、`tmp` 目录。数据来源、划分及已知覆盖限制见[数据说明](../docs/data-preparation.md)。
- 本次工作目录入口为 `/tmp/service-271207`，已准备的基础环境入口为 `/tmp/service-261206`。公开副本将私有存储路径改为相对路径或对应入口，并泛化协议中的机器名。物理卡号、PCI 校验及原任务退出条件保留了实跑配置。在其他机器复用时需提供相应挂载、基础数据、环境及本机设备映射。
- `guard.py` 检查上一次运行的第四轮退出边界、GPU、磁盘和时限，然后调用 `startup.sh`。从部署好的实验根目录，用基础环境的 Python 运行 `guard.py`。`controller.py` 在第一个 S1 轮次后按资源门锁定训练剂量，完成 C2 后调用 `report.py` 解封。服务端推理存在数值非确定性。
- `extra/run.py --pin` 在第二阶段首轮快照可用时锁定其内容。主实验成功退出后，`bash extra/start.sh` 执行唯一追加评测，复用相同的 T1、冻结技能和错误规则。此步骤独立于预注册主分析。
- [statistics.json](results/statistics.json) 包含配对计数、置信区间、按工作流和逐一剔除工作流的结果。[audit.json](results/audit.json) 记录各格分母、资源、训练步数和参数变化。[branch-results.csv](results/branch-results.csv) 按工作流与任务分支拆分配对。[workflow_results.csv](results/workflow_results.csv) 给出每个工作流的错误与区间。
- 病例级配对、运行时协议锁、训练轨迹、检查点与优化器保存在授权服务器。公开交付只包含程序、协议和汇总。
