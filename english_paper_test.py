import os
import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image

# 设置
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
model_path = './checkpoints'
prompt = "<image>\n<|grounding|>Convert the document to markdown."
image_file = 'english_paper_test.jpeg'  # 您的图像
output_path = './output/english_paper_test/'

# 加载 tokenizer（仅设置 pad_token 用于内部生成）
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    padding_side='left'
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

# 加载模型（修复 Flash Attn 警告）
model = AutoModel.from_pretrained(
    model_path,
    _attn_implementation='flash_attention_2',
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.bfloat16  # 显式 dtype
)

# 移到 GPU 并 eval（正确顺序）
model = model.eval().to('cuda')

# 预处理图像（调试形状）
img = Image.open(image_file).convert('RGB')
print(f"图像形状: {img.size}")

# 运行推理（仅官方支持参数，无 pad_token_id 等）
with torch.inference_mode():
    res = model.infer(
        tokenizer,  # 必需
        prompt=prompt,
        image_file=image_file,
        output_path=output_path,
        base_size=1024,
        image_size=640,  # 或 1024 测试精度
        crop_mode=False,  # 保持禁用，避免之前 scatter 错
        save_results=True,
        test_compress=False  # 简化
    )

print("OCR 结果：")
print(res)
