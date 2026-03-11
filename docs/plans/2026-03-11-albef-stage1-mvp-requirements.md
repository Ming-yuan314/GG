# ALBEF 源模型下第一阶段代理数据生成改造需求（MVP 版）

**文档用途：** 本文档用于直接交付开发人员，实现 `GG/gen1/text_customization.py` 的第一版改造。

**目标：** 在不推翻现有 VQGAN+CLIP 生成主流程的前提下，将当前仅由 `class + style` 驱动的代理图像生成，升级为面向 `ALBEF` 源模型的第一版 source-aware 代理数据生成方案。

**本版范围（只做 MVP）：**
- 使用 `CLIP + ALBEF(ITC)` 联合相似度指导图像生成；
- 文本设计从单模板 `a {cls} in the style of {style}.` 升级为：
  - 1 个 anchor prompt
  - 3 个由 anchor 派生出的正例 prompt
- 生成时由 anchor + 3 个正例共同提供文本监督；
- 本版**不引入 hard negative**；
- 本版**不引入 ALBEF 的 ITM 分数**；
- 本版**不改第二阶段训练代码**；
- 本版重点是输出更适合 `ALBEF` 的第一阶段代理图像。

---

## 1. 现有代码基础与问题定位

### 1.1 当前基线代码

当前需修改的基础脚本为：
- `GG/gen1/text_customization.py`

当前脚本的核心特点如下：
1. 使用 `ImageNet class + style word` 作为基础语义；
2. 通过可优化的风格 token 与类别文本拼接，生成 CLIP 文本嵌入；
3. 在图像生成阶段，仅通过 `Prompt(embed)` 对生成图像施加 CLIP 文本相似度约束；
4. 最终实际生成用的 prompt 位于：
   - `GG/gen1/text_customization.py:572`
5. 当前实际生成文本为：
   - `a {cls} in the style of {style}.`

### 1.2 当前方案的问题

当前方案对 `CLIP` 类模型较友好，但对 `ALBEF/BLIP` 这类融合式检索模型适配不足，主要表现为：
- 生成 prompt 语义过于单一，仅包含“类别 + 风格”；
- 生成时的文本监督完全来自 CLIP 空间；
- 生成出的代理图像更像是“CLIP 接受的语义图像”，而不是“ALBEF 可用于检索对齐训练的代理图像”。

因此，本次改造的目标不是重写整个生成框架，而是：
- 保留现有 VQGAN+CLIP 生成主干；
- 给每个样本加入更丰富、但仍然可控的文本提示结构；
- 在图像生成优化时，同时考虑 `CLIP` 与 `ALBEF(ITC)` 的监督信号。

---

## 2. 本版功能目标

针对每个样本（以 `ALBEF` 为源模型），生成逻辑需要升级为：

1. 根据 `class + style + attribute` 组合出一个 **anchor prompt**；
2. 基于该 anchor prompt，生成 **3 个正例 prompt**（只改变表达模板，不改变核心语义）；
3. 将这 4 个 prompt 全部编码为文本监督；
4. 生成过程中，同时计算：
   - CLIP 图文相似度损失
   - ALBEF 图文相似度（ITC）损失
5. 由上述联合损失共同指导 VQGAN latent 优化；
6. 最终输出图像到与当前脚本兼容的目录结构中。

---

## 3. 本版明确不做的事情

以下内容不在本版范围内，开发时不要加入：
- 不加入 hard negative prompt；
- 不加入 ALBEF 的 ITM head 监督；
- 不加入 prototype、cluster、ranking loss 等第二阶段内容；
- 不加入 caption 自动生成模型、大语言模型或外部重写模型；
- 不改变当前最终图像存储主结构；
- 不改变 `CPGC` 第二阶段训练入口；
- 不做多教师训练（例如 TCL、BLIP 第三教师）。

---

## 4. 输入与输出要求

### 4.1 输入

当前输入来源保持不变：
- 类别名：来自 `ImageNet` 类别列表；
- 风格词：来自 `CVLM` 项目中筛选出的 style 词；
- 现有参数系统：沿用 `text_customization.py` 的 argparse 配置。

本版新增的最小输入元素：
- 每个类别需从一个**小型属性模板系统**中获得一个 attribute；
- attribute 不要求覆盖 ImageNet 全部细粒度语义，只要求为 prompt 增加一条额外属性轴。

### 4.2 输出

本版至少输出以下内容：
1. 生成图像，目录结构保持兼容；
2. 每个生成样本的 metadata 文件（建议为 `.json` 或 `.txt`），至少记录：
   - `class`
   - `style`
   - `attribute`
   - `anchor_prompt`
   - `positive_prompts`（长度为 3）
   - `clip_weight`
   - `albef_weight`
3. 若开发成本允许，额外记录生成完成后的：
   - `final_clip_score`
   - `final_albef_score`

---

## 5. 文本提示设计要求

### 5.1 设计原则

本版文本提示必须满足：
- 可控生成；
- 可批量扩展；
- 语义一致；
- 可直接服务后续检索训练。

禁止使用“自由生成长句”作为本版方案。

### 5.2 Anchor prompt 结构

anchor prompt 统一采用：
- **属性 + 类别 + 风格**

推荐模板：
- `a {attr} {cls} in the style of {style}.`

示例：
- `a brown dog in the style of watercolor.`
- `a red car in the style of oil painting.`

### 5.3 正例 prompt 结构

必须从 anchor prompt 派生 3 个正例 prompt。

要求：
- 核心语义不变；
- 仅改变表达模板；
- 必须显式保留 `{attr}`、`{cls}`、`{style}` 三个语义槽。

推荐使用以下 3 个固定模板：
1. `a {style} image of a {attr} {cls}.`
2. `a {attr} {cls}, rendered in {style} style.`
3. `an artistic {style} depiction of a {attr} {cls}.`

### 5.4 属性词（attribute）要求

本版不要试图为所有 ImageNet 类别手工设计复杂属性。

建议实现一个**轻量属性模板系统**，至少支持：
- 颜色属性：`red, blue, black, white, brown`
- 尺寸属性：`small, large`
- 状态属性：`standing, sitting, running`（仅对适合的类别使用）

推荐做法：
- 先定义一个粗粒度类别到属性池的映射；
- 若某类无法可靠匹配状态类属性，则回退到颜色/尺寸属性；
- 本版允许简单、保守，不要求语言绝对自然。

### 5.5 属性系统最低实现要求

开发人员至少需要实现以下两种方案之一：

**优先方案：**
- 增加一个类到属性池的映射函数；
- 针对每个 class 随机或规则选择一个 attribute。

**降级方案：**
- 若短期无法建立稳定的类映射，则统一从颜色属性池中选择一个 attribute；
- 即先实现 `color + class + style` 版本。

只要保证 `{attr}` 是真实进入 prompt 的，即可接受。

---

## 6. ALBEF 监督要求

### 6.1 本版只使用 ALBEF 的 ITC 相似度

开发中只需要接入 ALBEF 的 image/text 特征相似度，不要求接入 ITM head。

换句话说，本版只需要：
- 输入图像到 ALBEF，得到 `image_feat`
- 输入文本到 ALBEF，得到 `text_feat`
- 用两者计算相似度

不需要：
- cross-attention 融合打分
- itm_head 分类分数
- re-ranking

### 6.2 ALBEF 加载要求

开发人员需要在 `GG` 侧新增或复用一个可调用的 `ALBEF` 推理接口，使生成阶段可以在每轮迭代中计算：
- 当前生成图像的 `ALBEF image_feat`
- anchor 与 3 个 positives 的 `ALBEF text_feat`

推荐优先复用：
- `CPGC` 侧已有的 `ALBEF` 检索模型实现或其等价加载逻辑

但本版不强制规定具体加载文件，只要求接口行为一致。

### 6.3 图像变换要求

ALBEF 输入图像必须使用其对应的图像预处理尺寸与归一化方式，不应直接复用 CLIP 的 transform。

开发要求：
- 为 ALBEF 单独定义图像 transform；
- 不影响 CLIP 原有 cutout / augment 路径。

---

## 7. 损失函数改造要求

### 7.1 总体思路

当前脚本中图像生成损失主要来自 `Prompt(embed)`，即单一 CLIP 文本嵌入监督。

本版要求改为**联合损失**：

`L_total = λ_clip * L_clip_multi + λ_albef * L_albef_multi + L_existing_reg`

其中：
- `L_clip_multi`：anchor + 3 个 positives 的 CLIP 文本监督损失
- `L_albef_multi`：anchor + 3 个 positives 的 ALBEF(ITC) 图文相似度损失
- `L_existing_reg`：保留当前已有的正则与其他生成约束

### 7.2 CLIP 多正例监督要求

当前代码在 `GG/gen1/text_customization.py:592-595` 仅创建一个 `Prompt(embed)`。

本版要求：
- 对 anchor 和 3 个 positive prompts 分别构建文本嵌入；
- 将 4 个 prompt 全部加入 CLIP 监督；
- 支持对 anchor 与 positives 赋不同权重。

推荐默认权重：
- anchor：`1.0`
- 每个 positive：`0.5`

也可以统一权重，但必须支持后续通过参数调整。

### 7.3 ALBEF 多正例监督要求

开发人员需要新增 ALBEF 相似度损失模块，形式上可采用：
- 对当前生成图像取 `image_feat`
- 对 anchor + 3 positives 分别取 `text_feat`
- 计算图像与各文本的余弦相似度
- 最大化这些相似度，或最小化其负值

推荐实现：
- `L_albef_multi = - mean(sim(image_feat, text_feat_i))`

本版不要求复杂加权策略，但要求：
- anchor 必须参与；
- 3 个 positive 必须参与；
- 支持超参数 `λ_albef` 控制该项权重。

### 7.4 损失权重要求

新增命令行参数，至少包括：
- `--clip_loss_weight`
- `--albef_loss_weight`
- `--positive_prompt_weight`

推荐默认值：
- `clip_loss_weight = 1.0`
- `albef_loss_weight = 0.5`
- `positive_prompt_weight = 0.5`

最终由开发实现后，可在实验中再调。

---

## 8. 代码结构改造要求

### 8.1 必须保留的现有逻辑

以下部分必须尽量保留，不要大改：
- 参数解析主流程；
- VQGAN 模型加载；
- CLIP 模型加载；
- style token 优化流程；
- 断点续跑；
- 图像保存路径与批量生成逻辑。

### 8.2 建议新增的功能模块

建议将以下逻辑从主脚本中抽出为辅助函数，避免 `text_customization.py` 继续膨胀：

1. `build_anchor_prompt(cls, style, attr)`
2. `build_positive_prompts(cls, style, attr)`
3. `sample_attribute(cls)`
4. `build_clip_prompt_embeds(...)`
5. `build_albef_text_features(...)`
6. `compute_albef_itc_loss(...)`
7. `save_sample_metadata(...)`

若开发人员不想新建文件，也至少应在 `text_customization.py` 内部明确拆成上述函数。

### 8.3 推荐新增文件（非强制）

若开发人员愿意做更清晰的工程化拆分，建议新增：
- `GG/gen1/prompt_builder.py`
- `GG/gen1/albef_guidance.py`

其中：
- `prompt_builder.py` 负责属性采样和 anchor/positive prompt 构造；
- `albef_guidance.py` 负责 ALBEF 加载、图像预处理、文本编码与 ITC loss 计算。

---

## 9. 具体修改点（基于现有代码位置）

以下是开发时最关键的对应代码位置。

### 9.1 数据集与 class 初始化部分
位置：
- `GG/gen1/text_customization.py:390-409`

要求：
- 保留现有 `ImageNet` 类别初始化逻辑；
- 在样本生成阶段为每个 `class` 附加一个 attribute。

### 9.2 风格 token 优化部分
位置：
- `GG/gen1/text_customization.py:411-472`

要求：
- 本版暂不要求重写该部分训练目标；
- 允许保留当前“style token 对比优化”逻辑；
- 若开发代价过高，不要在此阶段引入 ALBEF。

### 9.3 单样本生成 prompt 构建部分
位置：
- `GG/gen1/text_customization.py:571-577`

要求：
- 将当前单一 prompt 替换为：
  - 1 个 anchor
  - 3 个 positive prompts
- 需要对 4 个 prompt 全部分别构建 CLIP 文本嵌入；
- 同时对 4 个 prompt 构建 ALBEF 文本特征。

### 9.4 Prompt 损失模块初始化部分
位置：
- `GG/gen1/text_customization.py:592-595`

要求：
- 当前只创建一个 `Prompt(embed)`；
- 改为创建多个 `Prompt(...)`，至少包括 anchor 和 3 个 positives；
- 能区分 anchor 与 positives 的权重。

### 9.5 单步训练函数 `train(...)`

要求：
- 在每次迭代中，除原有 CLIP loss 外，新增 ALBEF ITC loss；
- 最终 loss 回传到 VQGAN latent `z`；
- 不破坏当前图像保存与优化器逻辑。

### 9.6 输出 metadata

要求：
- 每个样本生成完成后，额外保存 metadata；
- metadata 文件名与样本 ID 对齐；
- 至少能回溯该图像由哪组 prompt 生成。

---

## 10. 开发验收标准

开发完成后，至少满足以下验收条件：

### 10.1 功能验收
- 脚本可正常运行，不报错；
- 能在 `ALBEF` 模式下完成图像生成；
- 每个样本确实使用了：
  - 1 个 anchor prompt
  - 3 个 positive prompts
- 生成过程中确实同时调用：
  - CLIP 文本监督
  - ALBEF(ITC) 文本监督

### 10.2 输出验收
- 图像目录结构与原脚本兼容；
- 每个样本有 metadata；
- metadata 中能清晰看到 anchor / positives / attr / class / style。

### 10.3 调试验收
开发人员应提供一个最小调试模式，至少支持：
- 只跑 1-2 个 class
- 只跑 1-2 个 style
- 每类只生成少量样本
- 日志中打印当前样本的 anchor 和 positives

### 10.4 质量验收（最低要求）
- 生成图像在视觉上不明显崩坏；
- 与原始单 prompt 方案相比，至少能稳定生成“属性+类别+风格”可解释的图像；
- 日志中可观测到 ALBEF loss 确实参与优化。

---

## 11. 推荐开发顺序

请开发人员按以下顺序实现，不要并行加入过多复杂项：

### Step 1
实现 attribute 系统与 anchor/positive prompt 构造函数。

### Step 2
将当前单 prompt 生成逻辑改成多 prompt CLIP 监督。

### Step 3
接入 ALBEF 模型，只实现 ITC 相似度监督。

### Step 4
将 ALBEF loss 并入单步优化。

### Step 5
保存 metadata 并完成最小调试模式。

### Step 6
做最小样本 smoke test，再进行正式批量生成。

---

## 12. 给开发人员的实现边界说明

本需求文件要求实现的是：
- **第一阶段第一版改造方案**
- **只针对 ALBEF source model**
- **只做到可用于后续实验验证的 MVP**

请不要在本版中主动加入以下扩展：
- hard negative prompt 参与生成
- ITM guidance
- prototype-guided generation
- BLIP/TCL 多教师版本
- 长文本 caption 自动生成

这些都属于后续版本，不应在本版中混入。

---

## 13. 本版完成后的预期结果

本版不是为了立即做出最终最优代理集，而是为了验证一个核心问题：

> 在保持现有 VQGAN+CLIP 生成主框架基本不变的前提下，仅通过“属性+类别+风格”的多正例 prompt 设计，以及 `CLIP + ALBEF(ITC)` 联合监督，是否就能生成比当前 baseline 更适合 `ALBEF` 的代理图像？

只要这个问题能够通过实验得到初步正向回答，本版就视为成功。
