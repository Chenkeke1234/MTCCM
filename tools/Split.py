import json
import re


def read_file(file_path):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:  # 或 errors='replace'
        return file.readlines()


# 清洗并转换每行文本到所需格式
def transform_line(line):
    # 删除标点符号并将剩余文本按空格分割成单词列表
    line = re.sub(r'[^\w\s]', '', line)
    words_list = line.split()
    return words_list  # 不转换为小写，保持原始大小写


def main():
    ma_d_lines = read_file('MA_D.csv')

    transformed_content = []
    for line in ma_d_lines:
        transformed_line = transform_line(line.strip())
        if transformed_line:  # 如果转换后的列表非空，则添加到结果中
            transformed_content.append(transformed_line)

    # 创建 JSON 格式输出，使用紧凑格式
    output_json = json.dumps(transformed_content, ensure_ascii=False, indent=None, separators=(',', ':'))

    # 保存为 JSON 文件
    with open('MA_D_NE.json', 'w', encoding='utf-8') as json_file:
        json_file.write(output_json)


if __name__ == "__main__":
    main()