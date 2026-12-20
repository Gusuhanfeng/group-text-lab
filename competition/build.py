from pathlib import Path
import nbformat as nb
import sys
base=Path(__file__).resolve().parent
src=(base/'model.py').read_text(encoding='utf8')
cells=[nb.v4.new_markdown_cell('# Name That LLM — Prompt-grouped text attribution\nCompare lexical, character and writing style features on held-out prompts. Fit the selected blend on all labeled passages.')]
for part in src.split('# %%'):
    if part.strip(): cells.append(nb.v4.new_code_cell(part.strip()))
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
nb.validate(book)
nb.write(book,base/'name-that-llm.ipynb')
if '--check' in sys.argv:
    import tempfile,os,pandas as pd
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        rows=[(18*i+j,i,f'Question {i}. I prefer style{j} and expression{j}!',f'm{j}') for i in range(15) for j in range(18)]
        data=pd.DataFrame(rows,columns=['id','prompt_id','text','model'])
        data.to_csv('train.csv',index=False)
        scope={}
        for size in (1,36):
            data[['id','text']].iloc[:size].to_csv('test.csv',index=False)
            for c in cells[1:]: exec(c.source,scope)
            out=pd.read_parquet('submission.parquet')
            assert out.id.tolist()==list(range(size)) and list(out)==['id','model']
        os.chdir(base)
        print('Synthetic pipeline check passed')
