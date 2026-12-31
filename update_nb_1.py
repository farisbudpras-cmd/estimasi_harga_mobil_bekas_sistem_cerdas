import json

with open('1_data_preprocessing.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "df[(df['price'] >=" in line:
                source[i] = "df = df[(df['price'] >= 20000) & (df['price'] <= 90000)]\n"
    if cell['cell_type'] == 'markdown':
        source = cell['source']
        for i, line in enumerate(source):
            if '7500' in line or '150000' in line:
                source[i] = line.replace('7500', '20000').replace('150000', '90000')

with open('1_data_preprocessing.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Updated 1_data_preprocessing.ipynb')
