# 读取原始文本文件
with open('fzzt3.txt', 'r', encoding='utf-8') as input_file:
    long_text = input_file.read()

# 使用正则表达式替换文本
import re
modified_text = re.sub(r'],', r'],\n', long_text)

# 写入修改后的文本到新文件
with open('output.txt3', 'w', encoding='utf-8') as output_file:
    output_file.write(modified_text)

print("文本已经修改并保存到output.txt文件中")
