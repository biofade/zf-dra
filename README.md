# ZF-DRA 复现包 v2

三轴描述子与最终分数**可逐位复现**；同时附带审稿响应所需的全部补充表。

## 快速开始

```bash
pip install -r requirements.txt
python check_zfdra_definition.py
```

预期输出（与下列数值一致）：

```
t2b_q25           max|diff| = 2.98e-08
fnat_min          max|diff| = 0.00e+00
support_contacts  逐值相同
ZF-DRA            与冻结列最大差 8.33e-17
```

## 目录

| 路径 | 内容 |
|---|---|
| `check_zfdra_definition.py` | 三轴聚合与 ZF-DRA 重算（CPU，约 20 秒） |
| `rim_reference.py` | **`support_contacts` 参考实现** |
| `choice_loto.py` | 选择增强 LOTO（72 规则空间，复现 S14） |
| `construction_sensitivity.py` | 构造阶梯与符号翻转（复现 S13） |
| `evaluate.py` | 复算 macro AP、配对 bootstrap 与符号检验（依赖已锁定） |
| `data/SCORES_CANONICAL.parquet` | 逐 run 分数（ipSAE 双向、DockQ fnat/iRMSD） |
| `data/BASELINE_SCORES.csv` | 基线 `ipSAE q25`（ipsae_min 跨 run 25 分位） |
| `data/physicochem_features.csv` | 354 设计的 `support_contacts`（校验基准） |
| `data/SUPPORT_CONTACTS_334.csv` | 334 设计 / 14 靶的复现值 |
| `data/COHORT_238.csv` | 评价集：238 设计 / 9 靶 / 27 正例 |
| `data/TABLE_S3_predictor_collapse.csv` | **S3**：十个预测器的崩塌率与双向一致度 |
| `data/TABLE_S4_gated_pool.csv` | **S4**：门控池（121 设计）的三条路线排序分值 |
| 

## `support_contacts` 的完整定义

界面残基表只含 **binder 侧**残基：

1. `n_contact_atoms` = 该残基重原子 5 Å 内**靶点重原子的原子对计数**；
2. `dsasa` = SASA(游离 binder) − SASA(复合物)；
3. 界面残基 = `n_contact_atoms > 0` 或 `dsasa > 1 Å²`；
4. `geom = z(log1p(n)) + z(dsasa)`，`core` = `geom` 前 10%；
5. `rim` = 界面残基中距任一 core CA ≤ 8 Å 且非 core；
6. `support_contacts` = rim 残基 `n_contact_atoms` 的均值。

在界面残基表上重算，与 `data/physicochem_features.csv` 的最大绝对差 **1.8 × 10⁻¹⁵**，
Spearman **1.000**。

## 两个不同的 q25（务必区分）

| 名称 | 定义 | 论文数值 |
|---|---|---|
| `ipSAE q25`（基线） | `ipsae_min` 跨 run 的 25 分位 | 0.422 |
| `t2b_q25`（第一轴） | **target→binder** 方向 ipSAE 跨 run 的 25 分位 | 0.449 |

摘要中的 0.422 指前者；三轴公式中的第一轴是后者。

## 补充表

- **S3**：十个共折叠架构的 ipSAE=0 与 Fnat=0 比例、min/max 方向相关（正文引用处）
- **S4**：ipSAE 门控池内 121 个设计的三条路线分值，可复现正文的 0.646 / 0.778 与 0.326 / 0.111

## 补充表 S1-S14

S1 预测器清单；S2 bootstrap 区间；S3 崩塌率；S4 门控池；S5 TREM2 单模型；S6 逐靶配对；S7 三臂重建；S8 逐靶价态；S9 LOTO 折；S10 交付名次；S11 provenance 仪器值；S12 配对基线；S13 构造阶梯；S14 选择增强 LOTO。

## 界面残基表

data/INTERFACE_RESIDUES_238.parquet：238 个评价设计的逐残基表（CA 坐标、接触原子数、dSASA、是否界面）。

im_reference.py 在这张表上运行，复现 COHORT_238.csv 的 support_contacts，238 个设计**最大绝对差 0.0**：

`
python rim_reference.py data/INTERFACE_RESIDUES_238.parquet
`

data/EPITOPE_RESIDUE_CONTACTS.parquet 是发布方给出的 1,440 设计残基级接触表（接触计数与最小距离），用于核对接触数，不含坐标。
