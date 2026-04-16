# create_csv.py
# 参考 OpenCV 官方教程的数据组织方式
import os
import sys

def create_csv(base_path, output_file, separator=";"):
    """
    为ORL数据集生成CSV索引文件
    格式: /path/to/s1/1.pgm;0
    """
    with open(output_file, "w") as f:
        label = 0
        for person_dir in sorted(os.listdir(base_path)):
            person_path = os.path.join(base_path, person_dir)
            if os.path.isdir(person_path):
                for img_file in sorted(os.listdir(person_path)):
                    if img_file.endswith(".pgm"):
                        img_path = os.path.join(person_path, img_file)
                        f.write(f"{img_path}{separator}{label}\n")
                label += 1
    print(f"CSV 文件已生成: {output_file}，共 {label} 个类别")

if __name__ == "__main__":
    create_csv("orl_faces", "orl_faces.csv")
