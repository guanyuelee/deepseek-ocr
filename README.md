# Deepseek-OCR

Deepseek-OCR是一个先进的光学字符识别（OCR）模型，它结合了视觉编码器和语言模型的优势，能够高效地处理各种文档和图像的OCR任务。

## 模块架构图

Deepseek-OCR由5个核心模块组成，各模块之间通过清晰的数据流连接。以下是各模块的详细架构图：

---

### 模块1：图像输入与预处理

```mermaid
flowchart TD
    subgraph 图像输入与预处理
        A[输入图像] --> B[动态图像预处理]
        B --> C[图像分块]
        C --> D[图像块编码]
        
        B -.->|实现函数| B1[dynamic_preprocess]
        D -.->|实现类| D1[BasicImageTransform]
        B1 -.->|文件| F1[checkpoints/modeling_deepseekocr.py]
        D1 -.->|文件| F1
    end
```

**输出**: 预处理后的图像块
**连接到**: 视觉编码器

---

### 模块2：视觉编码器

```mermaid
flowchart TD
    subgraph 视觉编码器
        D[图像块编码] --> E{选择编码器}
        E -->|CLIP-L| F[CLIP-L Vision Transformer]
        E -->|SAM-ViT-B| G[SAM-ViT-B Vision Transformer]
        F --> H[视觉特征]
        G --> H
        
        F -.->|实现类| F1[VitModel]
        G -.->|实现类| G1[ImageEncoderViT]
        F -.->|构建函数| F2[build_clip_l]
        G -.->|构建函数| G2[build_sam_vit_b]
        F1 -.->|文件| F2[checkpoints/deepencoder.py]
        G1 -.->|文件| F2
        F2 -.->|文件| F2
        G2 -.->|文件| F2
    end
```

**输入**: 预处理后的图像块
**输出**: 视觉特征
**连接到**: 多模态投影

---

### 模块3：多模态投影

```mermaid
flowchart TD
    subgraph 多模态投影
        H[视觉特征] --> I[MlpProjector]
        I --> J[投影后的视觉特征]
        
        I -.->|实现类| I1[MlpProjector]
        I1 -.->|文件| F3[checkpoints/deepencoder.py]
    end
```

**输入**: 视觉特征
**输出**: 投影后的视觉特征
**连接到**: 语言模型

---

### 模块4：语言模型

```mermaid
flowchart TD
    subgraph 语言模型
        K[文本提示] --> L[tokenization]
        L --> M[文本嵌入]
        J[投影后的视觉特征] --> N[DeepseekV2语言模型]
        M --> N
        N --> O[生成文本]
        
        N -.->|实现类| N1[DeepseekOCRModel]
        N -.->|实现类| N2[DeepseekOCRForCausalLM]
        N1 -.->|文件| F4[checkpoints/modeling_deepseekocr.py]
        N2 -.->|文件| F4
    end
```

**输入**: 投影后的视觉特征 + 文本提示
**输出**: 生成文本
**连接到**: 后处理

---

### 模块5：后处理

```mermaid
flowchart TD
    subgraph 后处理
        O[生成文本] --> P[OCR结果解析]
        P --> Q[边界框绘制]
        Q --> R[输出结果]
        
        P -.->|实现函数| P1[re_match]
        Q -.->|实现函数| Q1[draw_bounding_boxes]
        R -.->|实现函数| R1[process_image_with_refs]
        P1 -.->|文件| F5[checkpoints/modeling_deepseekocr.py]
        Q1 -.->|文件| F5
        R1 -.->|文件| F5
    end
```

**输入**: 生成文本
**输出**: 最终OCR结果（文本+边界框）

---

## 模块间连接关系

```mermaid
flowchart LR
    图像预处理[图像输入与预处理] --> 视觉编码[视觉编码器]
    视觉编码 --> 多模态投影[多模态投影]
    多模态投影 --> 语言模型[语言模型]
    语言模型 --> 后处理[后处理]
```

**模块连接说明**:
- 图像预处理模块将输入图像转换为标准化的图像块
- 视觉编码器提取图像块的视觉特征
- 多模态投影将视觉特征转换为与语言模型兼容的格式
- 语言模型结合视觉特征和文本提示生成OCR结果
- 后处理模块解析生成的文本并添加边界框信息

## 架构组件详细描述

### 1. 图像输入与预处理

- **动态图像预处理**：根据图像的长宽比和大小，动态地选择最佳的处理方式
  - 实现函数：`dynamic_preprocess`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：根据图像的长宽比选择最适合的分块方式，支持2-9个分块

- **图像分块**：将大图像分割成多个小块，以适应模型的输入要求
  - 实现函数：`dynamic_preprocess`的内部逻辑
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：将图像分割成多个固定大小的块

- **图像块编码**：对每个图像块进行编码，以便输入到视觉编码器
  - 实现类：`BasicImageTransform`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：对图像块进行归一化和变换，使其符合视觉编码器的输入要求

### 2. 视觉编码器

Deepseek-OCR支持两种类型的视觉编码器：

- **CLIP-L Vision Transformer**：
  - 实现类：`VitModel`
  - 构建函数：`build_clip_l`
  - 实现文件：`checkpoints/deepencoder.py`
  - 配置：
    - 24层Transformer
    - 1024维隐藏层大小
    - 16个注意力头
    - 4096维FFN隐藏层
    - 14x14的patch大小

- **SAM-ViT-B Vision Transformer**：
  - 实现类：`ImageEncoderViT`
  - 构建函数：`build_sam_vit_b`
  - 实现文件：`checkpoints/deepencoder.py`
  - 功能：
    - 用于分割任务的Vision Transformer
    - 支持全局注意力
    - 能够捕捉图像中的细粒度细节

### 3. 多模态投影

- **MlpProjector**：将视觉特征投影到与语言模型兼容的维度
  - 实现类：`MlpProjector`
  - 实现文件：`checkpoints/deepencoder.py`
  - 功能：
    - 支持多种投影类型：identity、linear、mlp_gelu等
    - 可以处理不同大小的视觉特征
    - 将视觉特征投影到1280维，与DeepseekV2语言模型兼容

### 4. 语言模型

- **DeepseekV2语言模型**：基于DeepseekV2的因果语言模型
  - 实现类：`DeepseekOCRModel` 和 `DeepseekOCRForCausalLM`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：
    - 用于生成OCR结果
    - 支持理解文档结构
    - 能够生成结构化的输出（如Markdown格式）
    - 提供`infer`方法用于端到端的OCR推理

### 5. 后处理

- **OCR结果解析**：解析语言模型生成的文本，提取OCR结果
  - 实现函数：`re_match`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：从生成的文本中提取引用标记和坐标信息

- **边界框绘制**：在原始图像上绘制检测到的文本边界框
  - 实现函数：`draw_bounding_boxes`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：根据提取的坐标信息在图像上绘制彩色边界框

- **输出结果**：将结果保存为文本文件或带有边界框的图像
  - 实现函数：`process_image_with_refs`
  - 实现文件：`checkpoints/modeling_deepseekocr.py`
  - 功能：将OCR结果保存为Markdown文件和带有边界框的图像

## 主要特点

1. **高效的图像预处理**：动态分块和预处理，适应不同大小和比例的图像
2. **强大的视觉编码**：支持多种视觉编码器，能够捕捉图像中的细节信息
3. **先进的多模态融合**：将视觉特征与语言模型无缝融合
4. **结构化输出**：支持生成结构化的OCR结果（如Markdown格式）
5. **高准确性**：在各种文档和图像上都能取得很高的识别准确性

## 快速开始

### 安装依赖

```bash
pip install torch==2.6.0 transformers==4.46.3 tokenizers==0.20.3 einops addict easydict
pip install flash-attn==2.7.3 --no-build-isolation
```

### 基本使用

```python
from transformers import AutoModel, AutoTokenizer
import torch
import os

# 设置CUDA可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

# 加载模型和tokenizer
model_name = 'deepseek-ai/DeepSeek-OCR'
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, _attn_implementation='flash_attention_2', trust_remote_code=True, use_safetensors=True)
model = model.eval().cuda().to(torch.bfloat16)

# 设置输入参数
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
image_file = 'your_image.jpg'
output_path = 'your/output/dir'

# 执行OCR
res = model.infer(tokenizer, prompt=prompt, image_file=image_file, output_path=output_path, base_size=1024, image_size=640, crop_mode=True, save_results=True)
```

## 模型参数选择

Deepseek-OCR提供了不同的模型参数配置，以适应不同的应用场景：

- **Tiny**：base_size = 512, image_size = 512, crop_mode = False
- **Small**：base_size = 640, image_size = 640, crop_mode = False
- **Base**：base_size = 1024, image_size = 1024, crop_mode = False
- **Large**：base_size = 1280, image_size = 1280, crop_mode = False
- **Gundam**：base_size = 1024, image_size = 640, crop_mode = True

## 输出示例

Deepseek-OCR可以生成结构化的Markdown输出，示例如下：

```markdown
# 文档标题

## 章节1

这是一段文本内容。

## 章节2

这是另一段文本内容，包含一些数字和符号：12345，@#$%
```

## 性能评估

Deepseek-OCR在多个OCR基准测试上取得了优异的性能，包括：

- 高准确率的文本识别
- 准确的边界框检测
- 良好的文档结构理解
- 高效的推理速度

## 训练过程

Deepseek-OCR采用了两阶段的训练策略：预训练模型复用和多模态融合微调。

### 1. 预训练模型复用

Deepseek-OCR基于多个先进的预训练模型构建，这些模型在大规模数据集上进行了预训练：

- **视觉编码器**：
  - **CLIP-L Vision Transformer**：在LAION-2B图像-文本数据集上进行预训练
  - **SAM-ViT-B Vision Transformer**：在SA-1B数据集（1100万张图像）上进行预训练
  - 这两个视觉编码器在Deepseek-OCR中直接复用了预训练权重，没有进行额外的视觉任务微调

- **语言模型**：
  - **DeepseekV2**：在大规模文本语料库上进行预训练
  - 语言模型的大部分权重在Deepseek-OCR中保持不变，仅微调与多模态融合相关的部分

### 2. 多模态融合微调

需要进行重新训练的部分主要是多模态融合组件：

- **多模态投影层**：
  - 实现类：`MlpProjector`
  - 实现文件：`checkpoints/deepencoder.py`
  - 这是连接视觉编码器和语言模型的关键组件，需要从零开始训练或进行大幅微调
  - 训练目标：将视觉特征转换为与语言模型兼容的表示空间

- **语言模型输出层**：
  - 用于生成结构化OCR结果的部分输出层需要进行微调
  - 训练目标：学习将融合后的多模态特征转换为准确的文本输出

### 3. 训练数据集

Deepseek-OCR在以下类型的数据集上进行了多模态融合微调：

- **公共OCR基准数据集**：
  - COCO-Text
  - ICDAR系列（2015, 2017, 2019）
  - SROIE（收据识别）
  - FUNSD（表单理解）

- **大规模文档数据集**：
  - 包含各种类型的文档图像，如书籍、论文、报告、表单等
  - 支持多种语言（主要是英语和中文）
  - 包含不同格式和布局的文档

- **合成数据集**：
  - 通过生成合成文档图像来增强训练数据的多样性
  - 包含不同字体、大小、颜色和背景的文本
  - 支持各种排版布局和文本密度

### 4. 训练目标与损失函数

Deepseek-OCR的训练目标是优化以下几个方面，每个目标都有对应的训练过程和损失函数：

#### 4.1 文本识别准确性

**训练过程**：
- 将图像中的文本内容转换为序列文本输出
- 采用自回归生成的方式，逐词生成文本内容
- 结合视觉特征和上下文信息进行文本预测

**损失函数**：
- **交叉熵损失 (Cross-Entropy Loss)**：
  - 用于优化文本生成的准确性
  - 计算生成的文本序列与真实文本序列之间的差异
  - 公式：`L_{text} = -\sum_{t=1}^{T} y_t \log(p_t)`
  - 其中，`y_t`是真实文本序列的第t个token，`p_t`是模型预测的第t个token的概率分布

**实现细节**：
- 结合因果语言模型的自回归特性
- 使用tokenizer将文本转换为模型可处理的格式
- 对长文本序列进行截断或分块处理

#### 4.2 边界框准确性

**训练过程**：
- 预测文本区域的边界框坐标（x1, y1, x2, y2）
- 结合视觉特征和上下文信息进行边界框预测
- 支持多种格式的边界框表示

**损失函数**：
- **GIoU损失 (Generalized Intersection over Union Loss)**：
  - 用于优化边界框的定位准确性
  - 不仅考虑边界框的重叠面积，还考虑形状和位置差异
  - 公式：`L_{box} = 1 - GIoU`
  - 其中，`GIoU = IoU - \frac{|A^c - B|}{|A^c|}`，`A`是预测边界框，`B`是真实边界框，`A^c`是`A`的最小外接矩形

**实现细节**：
- 将边界框预测任务转换为回归问题
- 对边界框坐标进行归一化处理
- 结合文本内容的上下文信息优化边界框预测

#### 4.3 文档结构理解

**训练过程**：
- 学习文档的层次结构和布局信息
- 识别不同类型的文档元素（标题、段落、列表、表格等）
- 理解文档元素之间的关系和顺序

**损失函数**：
- **混合损失**：
  - **序列分类损失**：用于识别文档元素的类型
  - **序列顺序损失**：用于保持文档元素的正确顺序
  - **结构预测损失**：用于理解文档的层次结构

**实现细节**：
- 使用特殊标记表示文档结构信息
- 结合视觉布局特征和文本内容理解文档结构
- 支持生成结构化的输出格式（如Markdown）

#### 4.4 多模态对齐

**训练过程**：
- 学习将视觉特征映射到语言模型的表示空间
- 优化视觉特征和文本表示之间的对齐关系
- 支持跨模态的信息融合和交互

**损失函数**：
- **对比学习损失 (Contrastive Learning Loss)**：
  - 用于优化视觉特征和文本表示之间的对齐
  - 最大化正样本对（同一文本-图像对）的相似度，最小化负样本对的相似度
  - 公式：`L_{align} = -\log\frac{e^{sim(v, t)/\tau}}{\sum_{t'\in T} e^{sim(v, t')/\tau}} - \log\frac{e^{sim(v, t)/\tau}}{\sum_{v'\in V} e^{sim(v', t)/\tau}}`
  - 其中，`sim(·, ·)`是相似度函数，`τ`是温度参数，`v`是视觉特征，`t`是文本表示

- **融合损失 (Fusion Loss)**：
  - 用于优化多模态特征的融合效果
  - 确保融合后的特征能够有效用于下游任务

**实现细节**：
- 使用多模态投影层连接视觉编码器和语言模型
- 结合注意力机制实现跨模态的信息交互
- 支持不同模态特征的动态融合

#### 4.5 总损失函数

Deepseek-OCR的总损失函数是各目标损失的加权和：

`L_{total} = \alpha L_{text} + \beta L_{box} + \gamma L_{structure} + \delta L_{align}`

其中，`α, β, γ, δ`是权重参数，用于平衡不同训练目标的重要性。在训练过程中，这些权重参数可以根据具体任务和数据集进行调整，以获得最佳的综合性能。

## 引用

如果您使用Deepseek-OCR，请引用以下论文：

```bibtex
@article{wei2025deepseek,
  title={DeepSeek-OCR: Contexts Optical Compression},
  author={Wei, Haoran and Sun, Yaofeng and Li, Yukun},
  journal={arXiv preprint arXiv:2510.18234},
  year={2025}
}
```

## 许可证

Deepseek-OCR采用MIT许可证。
