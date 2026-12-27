import json,time,urllib.request as u, urllib.error, pathlib
out=pathlib.Path('local-test-results')
out.mkdir(exist_ok=True)
url='http://localhost:8000/api/'
(out/'library.json').write_bytes(u.urlopen(url+'papers').read())
cases=[
('answer','In Attention Is All You Need, what are the two encoder sublayers?'),
('answer','In the BERT paper, what proportion of tokens is chosen for masked LM prediction?'),
('answer','How much vocabulary overlap does SciBERT report between SciVocab and BaseVocab?'),
('answer','In Attention Is All You Need, how does the decoder prevent looking ahead and how is word order represented?'),
('answer','In BERT, explain both the pretraining objectives and how the model is adapted for classification.'),
('answer','In Hallucination Detection with Small Language Models, how are sentences checked and what F1 was achieved on partial answers?'),
('answer','In Attention Is All You Need, what lets a word look at multiple representation spaces in parallel?'),
('answer','In SciBERT, what kinds of writing did the authors feed to their model and how much of each?'),
('answer','According to Attention Is All You Need, what is the exact electricity bill in Pakistani rupees for training the model?'),
('answer','According to BERT, what was the weather in Karachi on 1 January 2025?'),
('summarize','Summarize the two pretraining objectives in BERT in two bullets.'),
('auto','What is the purpose of positional encoding in Attention Is All You Need?'),
('compare','Compare BERT and SciBERT training corpora in a short table using only my library.'),
('search','Find the paper Attention Is All You Need by Vaswani on arXiv.'),
('search','Find two open access papers on hallucination detection in language models.'),
('literature_review','Write a short literature review of the original RAG paper and Self-RAG using only indexed papers.'),
('compare','Compare the Transformer encoder and decoder in Attention Is All You Need using my library.'),
('auto',''),
('unknown','Summarize BERT'),
('answer','Using only the indexed BERT paper, give the exact 2030 stock price of Google.')]
cases.append(('literature_review','Write a short literature review comparing original RAG, Self-RAG and GraphRAG using these three indexed papers only. Give page citations.'))
for i,(mode,task) in enumerate(cases):
 k=f'R{i+1:02}' if i<10 else f'A{i-9:02}'
 path=out/(k+'.json')
 if path.exists():continue
 d=dict(mode=mode,task=task)
 events=[]
 try:
  with u.urlopen(u.Request(url+'tasks/stream',json.dumps(d).encode(),{'Content-Type':'application/json'}),timeout=180) as r:
   for line in r:
    if line.startswith(b'data: '): events.append(json.loads(line[6:]))
 except urllib.error.HTTPError as e:events.append(dict(status=e.code,answer=e.read().decode()[:350]))
 except Exception as e:print(k,type(e));continue
 if events:
  path.write_text(json.dumps(dict(request=d,events=events),ensure_ascii=False,indent=2),encoding='utf8')
  print(k,events[-1].get('status'),events[-1].get('answer','')[:60],flush=True)
 time.sleep(3)

