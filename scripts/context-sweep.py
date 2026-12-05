import json,os,random,sys,time,urllib.error,urllib.request
from pathlib import Path
strata=Path(os.environ["STRATA_ROOT"])
model=Path(os.environ["MODEL_ROOT"])
sys.path.insert(0,str(strata/'terminal/tools'))
from strata_tokenizer import Tokenizer
v=model/'pack-trunk40/tokenizer'; vocab=json.loads((v/'vocab.json').read_text()); tokens=[None]*len(vocab)
for word,i in vocab.items(): tokens[i]=word
cfg=json.loads((v/'tokenizer.json').read_text()); tok=Tokenizer(tokens,(v/'merges.txt').read_text().split('\n'),json.loads((v/'token_type.json').read_text()),cfg['pre'],cfg.get('special_ids'),normalizer=cfg.get('normalizer'))
root=Path(os.environ.get("SWEEP_OUT", "runtime/context-sweep"))
root.mkdir(parents=True,exist_ok=True)
label=sys.argv[1]
targets=list(map(int,sys.argv[2:]))
key=os.environ["STRATA_API_KEY"]
http=urllib.request.build_opener(urllib.request.ProxyHandler({})); url=os.environ.get('STRATA_URL', 'http://127.0.0.1:18080'); hdr={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
with http.open(urllib.request.Request(url+'/health',headers=hdr),timeout=8) as r: health=json.load(r)
print('READY',health['max_context'],flush=True)
rng=random.Random(4027); words='amber willow sleet stream copper valley harbor velvet dawn moss pine plum cloud frosty meadow canyon tide rusty lake quartz ember silver blue leaf cedar orbit'.split()
text=[]; n=0; rows=0
with (root/f'{label}.jsonl').open('a',encoding='utf8',buffering=1) as out:
 for cap in targets:
  target=cap-int(os.environ.get("SWEEP_HEADROOM", "1664")); fact=f'VER-{rng.randrange(12345,99999)}-{rng.choice(words).upper()}'; keytag=f'benchmark-{cap}'; inserted=False
  while n<target:
   if not inserted and n>=target*.5:
    s=f'\nFor the checkpoint {keytag}, the exact verification phrase is {fact}.\n'; text.append(s); n+=len(tok.encode(s)); inserted=True
   fragment=''.join(f'\nRecord {i:07d} | {rng.choice(words)} monitor | status {rng.choice(words)} | note {" ".join(rng.choices(words,k=13))} | measurement {rng.randrange(10000,99999)}.' for i in range(rows,rows+24)); rows+=24
   text.append(fragment); n+=len(tok.encode(fragment))
  body='Synthetic engineering archive. Read the evidence and answer the final question.\n'+''.join(text)
  prompt=body+f'\n\nAt the start of your response, give the exact verification phrase for checkpoint {keytag} as written in the archive. Then write a 400-word practical walkthrough on inspecting and testing a small text parser. Use numbered steps, examples and a checklist.'
  if cap<int(os.environ.get("SWEEP_MIN", "0")): continue
  for rep in range(2 if os.environ.get("SWEEP_FOLLOWUP") and cap==targets[-1] else 1):
   print(f'START {cap} input estimate={n} output cap=256',flush=True)
   msgs=[{'role':'user','content':prompt if not rep else prompt+"\nUse a different set of examples focused on CSV parsing."}]
   data=json.dumps({'model':health['model'],'messages':msgs,'max_tokens':256,'temperature':0,'reasoning_effort':'none','chat_template_kwargs':{'enable_thinking':False},'stream':True,'stream_options':{'include_usage':True}}).encode()
   start=time.monotonic(); first=None; pieces=[]; usage={}; timing={}; error=None
   try:
    with http.open(urllib.request.Request(url+'/v1/chat/completions',data=data,headers=hdr),timeout=5400) as r:
     for raw in r:
      if not raw.startswith(b'data:'): continue
      event=raw[5:].strip()
      if event==b'[DONE]': break
      e=json.loads(event)
      if e.get('error'): raise RuntimeError(str(e['error'])[:250])
      for c in e.get('choices',[]):
       s=(c.get('delta') or {}).get('content') or ''
       if s:
        if first is None:
         first=time.monotonic()-start;print(f'FIRST {cap} {first:.2f}s',flush=True)
        pieces.append(s)
      if e.get('usage'): usage=e['usage']
      if e.get('timings'): timing=e['timings']
   except urllib.error.HTTPError as e: error=f"HTTP {e.code}: {e.read(450).decode(errors='replace')}"
   except Exception as e: error=f'{type(e).__name__}: {e}'
   if not timing and not error:
    with http.open(urllib.request.Request(url+'/metrics',headers=hdr),timeout=8) as r:
     metrics=json.load(r); records=metrics.get('requests') or []; recent=records[0] if records else {}; timing={'predicted_per_second':recent.get('decode_tok_s'),'predicted_ms':recent.get('decode_ms'),'prompt_n':recent.get('prompt_read'),'cache_n':recent.get('reused')}
     if not usage: usage={'prompt_tokens':recent.get('prompt_tokens'),'completion_tokens':recent.get('output_tokens')}
   row={'server_context':health['max_context'],'target':cap,'arm':'initial' if not rep else 'follow-up','actual':usage.get('prompt_tokens'),'cached':(usage.get('prompt_tokens_details') or {}).get('cached_tokens',timing.get('cache_n')),'out':usage.get('completion_tokens'),'ttft_s':round(first,3) if first is not None else None,'wall_s':round(time.monotonic()-start,3),'decode_tps':timing.get('predicted_per_second'),'decode_ms':timing.get('predicted_ms'),'prefill_tps':timing.get('prompt_per_second'),'needle':fact in ''.join(pieces)[:220],'error':error}
   print(json.dumps(row),flush=True);out.write(json.dumps(row)+'\n')
   if error: break
