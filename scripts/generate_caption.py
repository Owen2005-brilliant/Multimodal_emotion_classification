"""
BLIP Caption 生成脚本
为每张图片生成描述性文本，用于文本增强
"""
import os
import sys
import argparse
import json
from tqdm import tqdm
from PIL import Image
import pandas as pd

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch
    HAS_BLIP = True
except ImportError:
    HAS_BLIP = False
    print("[Error] transformers package required. Install with: pip install transformers")


def load_blip_model(model_name: str = "Salesforce/blip-image-captioning-base", device: str = "cuda"):
    """
    加载 BLIP 模型
    
    Args:
        model_name: BLIP 模型名称
        device: 设备
        
    Returns:
        (processor, model)
    """
    print(f"Loading BLIP model: {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return processor, model


def generate_caption(
    image_path: str,
    processor,
    model,
    device: str,
    max_length: int = 50
) -> str:
    """
    为单张图片生成 caption
    
    Args:
        image_path: 图片路径
        processor: BLIP processor
        model: BLIP model
        device: 设备
        max_length: 最大生成长度
        
    Returns:
        生成的 caption
    """
    try:
        image = Image.open(image_path).convert('RGB')
        inputs = processor(image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            output = model.generate(**inputs, max_length=max_length)
        
        caption = processor.decode(output[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return ""


def generate_captions_batch(
    image_paths: list,
    processor,
    model,
    device: str,
    batch_size: int = 8,
    max_length: int = 50
) -> list:
    """
    批量生成 captions
    
    Args:
        image_paths: 图片路径列表
        processor: BLIP processor
        model: BLIP model
        device: 设备
        batch_size: 批大小
        max_length: 最大生成长度
        
    Returns:
        captions 列表
    """
    captions = []
    
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Generating captions"):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []
        valid_indices = []
        
        for j, path in enumerate(batch_paths):
            try:
                image = Image.open(path).convert('RGB')
                batch_images.append(image)
                valid_indices.append(i + j)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                captions.append("")
        
        if batch_images:
            try:
                inputs = processor(batch_images, return_tensors="pt", padding=True).to(device)
                
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_length=max_length)
                
                for output in outputs:
                    caption = processor.decode(output, skip_special_tokens=True)
                    captions.append(caption)
            except Exception as e:
                print(f"Error in batch processing: {e}")
                for _ in batch_images:
                    captions.append("")
    
    return captions


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Generate BLIP captions for images')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--train_file', type=str, default='train.txt', help='Train file')
    parser.add_argument('--test_file', type=str, default='test_without_label.txt', help='Test file')
    parser.add_argument('--output', type=str, default='captions.json', help='Output file')
    parser.add_argument('--model', type=str, default='Salesforce/blip-image-captioning-base')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_length', type=int, default=50)
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    if not HAS_BLIP:
        print("BLIP not available. Please install transformers.")
        return
    
    # 检查设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # 加载模型
    processor, model = load_blip_model(args.model, args.device)
    
    # 收集所有 GUIDs
    guids = set()
    
    # 从训练文件读取
    if os.path.exists(args.train_file):
        train_df = pd.read_csv(args.train_file)
        guids.update(train_df['guid'].astype(str).tolist())
        print(f"Loaded {len(train_df)} samples from {args.train_file}")
    
    # 从测试文件读取
    if os.path.exists(args.test_file):
        test_df = pd.read_csv(args.test_file)
        guids.update(test_df['guid'].astype(str).tolist())
        print(f"Loaded {len(test_df)} samples from {args.test_file}")
    
    print(f"Total unique samples: {len(guids)}")
    
    # 生成 captions
    captions = {}
    
    guids_list = list(guids)
    image_paths = [os.path.join(args.data_dir, f"{guid}.jpg") for guid in guids_list]
    
    # 检查存在的图片
    existing_paths = []
    existing_guids = []
    for guid, path in zip(guids_list, image_paths):
        if os.path.exists(path):
            existing_paths.append(path)
            existing_guids.append(guid)
        else:
            captions[guid] = ""
    
    print(f"Found {len(existing_paths)} existing images")
    
    # 批量生成
    generated_captions = generate_captions_batch(
        existing_paths,
        processor,
        model,
        args.device,
        args.batch_size,
        args.max_length
    )
    
    # 合并结果
    for guid, caption in zip(existing_guids, generated_captions):
        captions[guid] = caption
    
    # 保存
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(captions, f, ensure_ascii=False, indent=2)
    
    print(f"Saved {len(captions)} captions to {args.output}")
    
    # 打印示例
    print("\nSample captions:")
    for i, (guid, caption) in enumerate(list(captions.items())[:5]):
        print(f"  {guid}: {caption}")


if __name__ == '__main__':
    main()
