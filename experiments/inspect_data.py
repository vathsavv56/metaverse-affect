import os, glob, json, zipfile
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
D = Path(os.environ.get('AFFECTAR_DATA', Path.home()/'job'/'data'))

print('--- MELD csv')
for s in ['train','dev','test']:
    df = pd.read_csv(D/'meld'/f'{s}.csv')
    print(s, df.shape, list(df.columns))
    print(df['Emotion'].value_counts().to_dict())
    print(df.head(2).to_dict('records'))
    files = glob.glob(str(D/'meld'/s/'**'/'*.wav'), recursive=True)
    print('wavs', len(files), files[:3])
print('--- RAFDB parquet schema')
for s in ['train','test']:
    t = pq.read_table(D/'rafdb'/f'{s}.parquet')
    print(s, t.schema, t.num_rows)
    df = t.select(['label']).to_pandas()
    print(df['label'].value_counts().sort_index().to_dict())
print('--- GoEmotions rows')
for s in ['train','dev','test']:
    rows = open(D/'goemotions'/f'{s}.tsv', encoding='utf-8').read().splitlines()
    print(s, len(rows), rows[0][:100])
print('--- MUStARD schema')
t = pq.read_table(D/'mustard'/'test.parquet')
print(t.schema, t.num_rows)
print('--- RAVDESS zip')
z = zipfile.ZipFile(D/'ravdess'/'Video_Speech_Actor_01.zip')
names = z.namelist()
print(len(names), names[:8])
