# import pandas as pd
# import os

#     # 可以使用完整路径，例如：
#     # tsv_file = '/home/user/data/vad.tsv'  # Linux/Mac
#     # tsv_file = 'C:\\Users\\user\\data\\vad.tsv'  # Windows
# tsv_file = './project/SST-2/test.tsv'  # 当前目录
# csv_file = './project/SST-2/test.csv'

#     # 检查文件是否存在
# if not os.path.exists(tsv_file):
#     print(f"错误：找不到文件 '{tsv_file}'")
#     print(f"当前工作目录：{os.getcwd()}")
#     print("请确认文件是否存在，以及路径是否正确")
# else:
#     try:
#             # 读取TSV文件
#         df = pd.read_csv(tsv_file, sep='\t')
            
#             # 保存为CSV文件
#         df.to_csv(csv_file, index=False)
#         print(f"成功转换：{tsv_file} -> {csv_file}")
#         print(f"保存位置：{os.path.abspath(csv_file)}")
#     except Exception as e:
#         print(f"转换过程中出错：{str(e)}")
    

import pandas as pd

# --------------------------
# 核心：处理“空格分隔”的数据（首列是label，剩余部分是sentence）
# --------------------------
# 1. 读取原始文件（不指定分隔符，先按整行读取）
# 替换为你的数据文件路径（不管原后缀是.tsv还是.txt，按实际格式处理）
file_path = "./project/SST-2/test.tsv"  # 或 your_data.txt

try:
    # 按整行读取，每一行作为一个字符串（避免pandas自动按空格拆分多列）
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()  # lines是列表，每个元素是一行数据
    
    # 2. 手动拆分每一行的label和sentence
    data = []
    for line_num, line in enumerate(lines, 1):
        line = line.strip()  # 去除行首尾的空格/换行符
        if not line:  # 跳过空行
            continue
        
        # 拆分逻辑：按第一个空格分割，左边是label，右边是sentence
        parts = line.split(" ", 1)  # split(" ", 1)：仅按第一个空格拆分，避免句子内部空格干扰
        if len(parts) != 2:
            print(f"⚠️  第{line_num}行格式异常，跳过该行：{line}")
            continue
        
        label_str, sentence = parts
        # 尝试将label转换为整数（0/1）
        try:
            label = int(label_str)
        except ValueError:
            print(f"⚠️  第{line_num}行label不是整数，跳过该行：{line}")
            continue
        
        data.append({"label": label, "sentence": sentence})
    
    # 3. 转换为DataFrame（确保label和sentence列完整）
    df = pd.DataFrame(data)
    if len(df) == 0:
        raise ValueError("文件中无有效数据，请检查数据格式！")
    
    print(f"✅ 成功读取文件，共{len(df)}条有效数据，包含列：{df.columns.tolist()}")
    print("\n读取后的数据预览（前3行）：")
    print(df.head(3))

except FileNotFoundError:
    print(f"❌ 错误：未找到文件，请检查路径是否正确：{file_path}")
    exit()
except Exception as e:
    print(f"❌ 读取文件失败：{str(e)}")
    exit()

# --------------------------
# 4. 调整列顺序为「sentence, label」，保存为CSV
# --------------------------
df_output = df[["sentence", "label"]]  # 先sentence，后label（匹配目标表头）
csv_output_path = "./project/SST-2/test.csv"  # 保存的CSV路径

try:
    df_output.to_csv(
        csv_output_path,
        index=False,          # 不保存行索引
        header=True,          # 保存表头（sentence, label）
        encoding="utf-8-sig"  # 兼容Windows Excel，避免乱码
    )
    print(f"\n✅ CSV文件保存成功！路径：{csv_output_path}")
    
    # 验证保存结果
    df_check = pd.read_csv(csv_output_path, encoding="utf-8-sig")
    print(f"\n✅ 验证CSV：共{len(df_check)}条数据，表头：{df_check.columns.tolist()}")
    print("CSV预览（前3行）：")
    print(df_check.head(3))

except Exception as e:
    print(f"❌ 保存CSV失败：{str(e)}")
    exit()