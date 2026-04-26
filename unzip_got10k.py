# import os
# import zipfile
# import shutil

# # 定义解压函数
# def unzip_file(zip_path, extract_to):
#     print(f"解压文件: {zip_path}")
#     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#         zip_ref.extractall(extract_to)
#     print(f"解压完成: {extract_to}")

# # 主目录
# got10k_dir = "/root/autodl-tmp/MITracker-main/data/got10k"

# # 解压test_data.zip
# test_zip = os.path.join(got10k_dir, "test_data.zip")
# if os.path.exists(test_zip):
#     unzip_file(test_zip, got10k_dir)

# # 解压val_data.zip
# val_zip = os.path.join(got10k_dir, "val_data.zip")
# if os.path.exists(val_zip):
#     unzip_file(val_zip, got10k_dir)

# # 解压train_data目录下的所有zip文件
# train_dir = os.path.join(got10k_dir, "train_data")
# if os.path.exists(train_dir):
#     for file in os.listdir(train_dir):
#         if file.endswith(".zip"):
#             zip_path = os.path.join(train_dir, file)
#             unzip_file(zip_path, train_dir)

# print("所有文件解压完成！")


######################################################################
import os
import zipfile
import shutil

# 定义解压函数（增加异常处理，增强健壮性）
def unzip_file(zip_path, extract_to):
    """
    解压单个zip文件
    :param zip_path: 待解压的zip文件路径
    :param extract_to: 解压目标目录
    """
    # 确保目标解压目录存在
    os.makedirs(extract_to, exist_ok=True)
    
    try:
        print(f"\n开始解压: {zip_path}")
        print(f"解压到: {extract_to}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # 解压时保留压缩包内的目录结构
            zip_ref.extractall(extract_to)
        print(f"✅ 解压完成: {zip_path}")
    except zipfile.BadZipFile:
        print(f"❌ 错误：{zip_path} 不是有效的zip文件或文件已损坏")
    except PermissionError:
        print(f"❌ 错误：没有权限解压 {zip_path} 到 {extract_to}")
    except Exception as e:
        print(f"❌ 解压 {zip_path} 时发生未知错误: {str(e)}")

# 核心配置（分离源目录和目标目录，便于维护）
SOURCE_DIR = "/root/autodl-pub/GOT10k"  # 压缩文件所在的源目录
TARGET_DIR = "/root/autodl-tmp/MITracker-main/data/got10k"  # 解压的目标目录

# 确保目标目录存在（不存在则自动创建）
os.makedirs(TARGET_DIR, exist_ok=True)
print(f"✅ 目标目录已准备好: {TARGET_DIR}")

# 解压test_data.zip
test_zip = os.path.join(SOURCE_DIR, "test_data.zip")
if os.path.exists(test_zip):
    unzip_file(test_zip, TARGET_DIR)
else:
    print(f"\n⚠️  未找到文件: {test_zip}")

# 解压val_data.zip
val_zip = os.path.join(SOURCE_DIR, "val_data.zip")
if os.path.exists(val_zip):
    unzip_file(val_zip, TARGET_DIR)
else:
    print(f"\n⚠️  未找到文件: {val_zip}")

# 解压train_data目录下的所有zip文件
train_source_dir = os.path.join(SOURCE_DIR, "train_data")
train_target_dir = os.path.join(TARGET_DIR, "train_data")

if os.path.exists(train_source_dir):
    # 遍历train_data下的所有zip文件
    for file in os.listdir(train_source_dir):
        if file.lower().endswith(".zip"):  # 兼容大写后缀（如.ZIP）
            zip_path = os.path.join(train_source_dir, file)
            unzip_file(zip_path, train_target_dir)
else:
    print(f"\n⚠️  未找到目录: {train_source_dir}")

print("\n📌 所有解压任务已执行完毕（部分文件可能因不存在/损坏未解压，详见上方日志）！")