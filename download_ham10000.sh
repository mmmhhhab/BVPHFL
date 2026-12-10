# 1. 创建目录结构
mkdir -p datasets/HAM10000/images

# 2. 解压两个图像压缩包到同一个目录
cd datasets/HAM10000
unzip HAM10000_images_part_1.zip -d images/
unzip HAM10000_images_part_2.zip -d images/

# 3. 将.tab文件转换为.csv（.tab是制表符分隔的文件）
# 重命名或转换metadata文件
mv HAM10000_metadata.tab HAM10000_metadata.csv
# 或者如果需要确保格式正确：
python -c "import pandas as pd; df=pd.read_csv('HAM10000_metadata.tab', sep='\t'); df.to_csv('HAM10000_metadata.csv', index=False)"

# 4. 创建简化的CSV文件（适配你的代码）
python -c "
import pandas as pd

# 读取元数据
df = pd.read_csv('HAM10000_metadata.csv', sep='\t' if 'tab' in 'HAM10000_metadata.csv' else ',')

# 创建标签映射
label_map = {'nv': 0, 'mel': 1, 'bkl': 2, 'bcc': 3, 'akiec': 4, 'vasc': 5, 'df': 6}

# 创建简化的CSV（只保留图像名和数字标签）
simple_df = pd.DataFrame({
    'image': df['image_id'].apply(lambda x: f'{x}.jpg'),
    'label': df['dx'].map(label_map)
})

simple_df.to_csv('HAM10000_metadata.csv', index=False)
print(f'Created simplified CSV with {len(simple_df)} samples')
"