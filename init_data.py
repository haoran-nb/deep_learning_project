import os
import shutil
import zipfile

# -------------------------------------------------------------
# ❗ 关键：你的 PyTorch 训练脚本应该使用这个路径
TARGET_DATA_DIR = './dataset'
FINAL_TRAIN_PATH = os.path.join(TARGET_DATA_DIR, 'train')

# ❗ 你的数据实际所在的缓存路径 (从你的输出中获取)
KAGGLE_CACHE_PATH = r"C:\Users\Ran'lenovo\.cache\kagglehub\datasets\moazeldsokyx\dogs-vs-cats\versions\1"
SOURCE_TRAIN_PATH = os.path.join(KAGGLE_CACHE_PATH, 'dataset', 'train')


# -------------------------------------------------------------


def prepare_data():
    """
    检查缓存路径是否就绪，然后将图片移动到符合 PyTorch 要求的分类子文件夹。
    """
    if not os.path.exists(SOURCE_TRAIN_PATH):
        print(f"❌ 错误：在缓存中找不到预期的训练集路径: {SOURCE_TRAIN_PATH}")
        print("请确认 KaggleHub 是否已经成功解压文件。")
        return None

    print(f"1. 确认训练集文件已在缓存中找到: {SOURCE_TRAIN_PATH}")

    # 2. 创建目标结构
    # 创建项目根目录下的 ./dataset/train 文件夹，用于存放整理后的数据
    os.makedirs(FINAL_TRAIN_PATH, exist_ok=True)

    # 创建 cat/dog 子文件夹 (PyTorch ImageFolder 需要的结构)
    cat_dir = os.path.join(FINAL_TRAIN_PATH, 'cat')
    dog_dir = os.path.join(FINAL_TRAIN_PATH, 'dog')
    os.makedirs(cat_dir, exist_ok=True)
    os.makedirs(dog_dir, exist_ok=True)

    print("2. 正在将图片按 'cat' 和 'dog' 移动到分类子文件夹...")

    source_files = os.listdir(SOURCE_TRAIN_PATH)
    moved_count = 0

    for file_name in source_files:
        if not file_name.endswith('.jpg'):
            continue

        src = os.path.join(SOURCE_TRAIN_PATH, file_name)

        # 判断类别
        if file_name.startswith('cat'):
            dst = os.path.join(cat_dir, file_name)
        elif file_name.startswith('dog'):
            dst = os.path.join(dog_dir, file_name)
        else:
            continue

        # 移动文件 (shutil.move 比 os.rename 更强大，但 os.rename 在同一分区更快)
        try:
            shutil.move(src, dst)
            moved_count += 1
        except Exception as e:
            # 文件可能已经被移动了，或者有其他权限问题
            print(f"警告：移动文件 {file_name} 时出错: {e}")

    print(f"3. 移动完成，共处理 {moved_count} 个文件。")
    print("-------------------------------------------------------")
    print(f"现在你可以设置 train.py 中的 DATA_DIR = './dataset/train'")

    # 清理：如果原始 train 文件夹空了，可以删除它
    try:
        if not os.listdir(SOURCE_TRAIN_PATH):
            shutil.rmtree(os.path.join(KAGGLE_CACHE_PATH, 'dataset'))
            print("清理缓存目录完成。")
    except Exception:
        pass  # 清理失败也没关系

    return FINAL_TRAIN_PATH


if __name__ == '__main__':
    prepare_data()