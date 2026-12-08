# 知诊 Lab · DDXPlus 疾病诊断知识表达实验

用**贝叶斯网络**和**ID3 决策树**从零搭建一个可解释的呼吸道疾病诊断系统。

- 纯前端、零依赖：打开 `index.html` 即可运行，不需要后端、npm 或 API Key。
- 两种模型都从训练计数开始手写：CPT 估计、变量消元、信息熵、信息增益、预剪枝。
- 树状图、变量消元轨迹、规则库、混淆矩阵全部可视化。
- 同一套算法另有 Python 标准库实现，用于交叉验证。

> 仅用于知识表达与推理课程教学，不构成任何形式的医疗建议或临床决策依据。

**GitHub 仓库**：<https://github.com/3497157995-ux/ddxplus-knowledge-dx>
**在线演示**：<https://3497157995-ux.github.io/ddxplus-knowledge-dx/>

![诊断工作台](docs/screenshots/01-workspace.png)

## 快速运行

方式一：双击 `index.html`（数据以 `<script>` 形式内嵌，`file://` 也能运行）。

方式二：本地静态服务器。

```bash
cd ddxplus-knowledge-dx
python3 -m http.server 8000
# 打开 http://localhost:8000/
```

## 功能

| 模块 | 内容 |
| --- | --- |
| 病例证据 | 载入 1,000 条测试病例、随机病例、手工病例；16 个症状/风险因素三态切换（未知 / 是 / 否）；年龄、性别可设为未知 |
| 贝叶斯网络 | 17 节点星形网络、拉普拉斯平滑、精确变量消元；后验条形图与训练先验刻度对照 |
| 决策树 | ID3、信息增益、最大深度与最小叶样本数预剪枝；完整树 SVG、当前路径高亮、IF–THEN 规则 |
| 解释视图 | 每一步消元的输入因子、乘积因子行数与结果表；决策树路径、叶内分布与回退原因 |
| 模型评估 | 1,000 例留出集准确率、宏平均 F1、混淆矩阵、深度实验曲线 |
| 结果导出 | 一键导出当前证据、后验、消元轨迹、树路径与规则为 JSON |

## 算法

### 贝叶斯网络

网络结构为 `Disease (5 值) → 16 个二元证据节点`。给定疾病后证据条件独立：

```
P(Disease = d | e) ∝ P(d) · ∏_i P(e_i | d)
```

每个 CPT 用拉普拉斯平滑估计：

```
P(e_i = 1 | d) = (count(e_i = 1, d) + α) / (count(d) + 2α)
```

推理使用通用离散变量消元：把 CPT 限制到证据、对隐藏变量逐个“因子相乘 → 求和消元”，最后归一化。页面会展示每一步的乘积因子与消元结果。

### 决策树

ID3 在每个节点选择信息增益最大的特征：

```
H(S) = -Σ p_c log₂ p_c
Gain(S, A) = H(S) - Σ_v (|S_v| / |S|) H(S_v)
```

预剪枝要求最大深度、每个分支的最小样本数，并拒绝非正增益分裂。预测时遇到缺失或训练中未见取值，会停在当前节点并返回多数类，同时在路径中记录回退。

## 实验结果

训练：4,000 条；留出：1,000 条；五类疾病各 800 / 200 条。

| 模型 | 准确率 | 宏平均 F1 | 规模 |
| --- | ---: | ---: | --- |
| 贝叶斯网络 | **97.8%** | 97.80% | 17 节点 |
| 预剪枝决策树（深度 4，最小叶 8） | 85.8% | 85.75% | 17 节点 / 9 叶 / 深度 4 |
| 未剪枝决策树 | 96.9% | 96.90% | 334 节点 / 180 叶 / 深度 18 |

默认树的根节点是 `COPD 史`，信息增益约 0.577 bit。测试病例 `test-156` 的决策树路径为：

```
COPD 史 = 否 → 乏力 = 否 → 咽痛 = 是 → 寒战 = 否 → 上呼吸道感染
```

叶内 729 条训练样本，多数类占比 84.9%；同一病例的贝叶斯网络后验为 `上呼吸道感染 >99.9%`。

深度实验（最小叶样本数固定为 8）：

| 最大深度 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 准确率 | 35.4% | 61.0% | 79.0% | 85.8% | 90.5% | 93.0% | 95.6% | 96.3% |
| 节点数 | 3 | 7 | 11 | 17 | 25 | 35 | 51 | 73 |

![模型评估](docs/screenshots/05-evaluation.png)

## 项目结构

```
ddxplus-knowledge-dx/
├── index.html                  # 单页应用：诊断 / 评估 / 说明
├── css/style.css               # 手写样式
├── js/
│   ├── data.js                 # 位掩码解码、年龄段离散化
│   ├── bayes.js                # CPT 估计、因子运算、变量消元、枚举 oracle
│   ├── tree.js                 # 熵、信息增益、ID3、预剪枝、规则、评估
│   └── app.js                  # 状态管理、SVG 可视化、交互
├── data/ddxplus.js             # 课程数据（CC BY 4.0，保持原文件）
├── python-lab/                 # Python 标准库实现，用于交叉验证
│   ├── data.py
│   ├── bayes.py
│   ├── tree.py
│   └── run.py
├── tests/test.cjs              # 27 项 Node 自检（含独立枚举 oracle）
├── docs/screenshots/           # 实验截图
├── REPORT.md                   # 实验报告
└── README.md
```

## 自检与复现

```bash
# 1) 27 项 JavaScript 算法自检（Node 18+，无第三方依赖）
node tests/test.cjs

# 2) Python 路线：单病例、缺失证据、留出集评估
python3 python-lab/run.py --case 156
python3 python-lab/run.py --case 156 --hide E_123
python3 python-lab/run.py --evaluate

# 3) 生成独立 HTML 报告
python3 python-lab/run.py --case 156 --evaluate --html report.html
```

测试覆盖：数据解码、CPT 归一化、无证据先验、变量消元与枚举法逐项对齐、全证据零消元、非法证据、树规模、规则覆盖、回退、深度/最小叶约束、可复现性、留出集指标与混淆矩阵行和。

## 数据与许可

- 数据：DDXPlus（Tchango et al., *DDXPlus: A new dataset for automated medical diagnosis*, NeurIPS 2022 Datasets & Benchmarks），官方仓库 <https://github.com/mila-iqia/ddxplus>，CC BY 4.0。
- 课程子集：5 种呼吸道疾病、16 个二元证据、年龄、性别；4,000 / 1,000 条。`data/ddxplus.js` 保持课程原文件不变。
- 数据按疾病等量抽样，先验不代表真实发病率；病例为合成数据，不是临床诊断标准。
- 本项目代码以 MIT License 发布；数据沿用原协议。

## 相关链接

- 课程教程：<https://relumeow.top/AIIntroduceCourse/ch4-kr/tutorial.html>
- 课程交互工作台：<https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html>
- 实验报告：[REPORT.md](REPORT.md)

## 教学声明

本项目是课程实验，不是医疗器械或临床决策系统。模型输出只反映课程子集上的统计模式，不能用于自我诊断、用药或任何真实医疗决策。如有健康问题，请咨询专业医生。
