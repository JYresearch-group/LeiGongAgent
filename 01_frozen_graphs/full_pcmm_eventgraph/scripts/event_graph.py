from common import *
from collections import Counter,defaultdict
from experiments import BM25
def build_graph(documents,predictions,mode):
 docs={d["id"]:d for d in documents};nodes={};edges=set();counts=Counter();owners={}
 def node(i,kind,text="",**extra):
  if i not in nodes:nodes[i]={"id":i,"kind":kind,"text":text,**extra}
  return i
 def edge(a,p,b):edges.add((a,p,b))
 for d in documents:
  dn=node("doc:"+d["id"],"文档",source_url=d["source_url"],source_sha256=d["source_sha256"],source_family=d["source_family"])
  wn=node("witness:"+digest([d["source_sha256"],d["source_url"]])[:24],"资料见证",source_url=d["source_url"],source_sha256=d["source_sha256"],witness_time=None,asserted_practice_time=None,time_status="当前材料未核，不从文件名推定")
  sn=node("source:"+digest(d["source_family"])[:24],"来源组件",label=d["source_family"],independence="尚未裁决")
  edge(dn,"BELONGS_TO_WITNESS",wn);edge(wn,"BELONGS_TO_SOURCE_COMPONENT",sn)
 for pred in predictions:
  did=pred["id"];assert did in docs
  if not pred["accepted"]:counts["failed_documents"]+=1;continue
  ann=pred["annotation"]["标注"];text=docs[did]["text"];quotes=ann["证据"];dn="doc:"+did
  if not ann["事件"]:counts["documents_with_no_predicted_events"]+=1
  for ei,event in enumerate(ann["事件"]):
   en=node(f"event:{did}:{ei}","炮制事件",document_id=did,event_index=ei);counts["events"]+=1
   bn=node(en+":branch","事件范围",scope="冻结Schema中一个事件的流程边界；不推定跨事件传承或备选关系")
   if mode!="entity":edge(dn,"HAS_EVENT",en);edge(en,"HAS_BRANCH",bn)
   def field(value,role,owner,slot):
    if value is None:return
    vals=value if isinstance(value,list) else [value]
    for vi,f in enumerate(vals):
     if not isinstance(f,dict) or not f.get("值"):continue
     occ=node(f"{owner}:arg:{slot}:{vi}","论元",f["值"],role=role,document_id=did,event_id=en,owner=owner)
     assert occ not in owners or owners[occ]==owner;owners[occ]=owner;counts["argument_occurrences"]+=1
     concept=node("lex:"+digest([role,f["值"]])[:24],"词面",f["值"],role=role)
     if mode=="entity":edge(dn,"HAS_ENTITY",concept)
     else:edge(owner,"ARGUMENT_"+role,occ);edge(occ,"LEXICAL_FORM",concept)
     for qi in f["证据"]:
      assert isinstance(qi,int) and 0<=qi<len(quotes)
      quote=quotes[qi];hits=[[m.start(),m.start()+len(quote)] for m in re.finditer("(?="+re.escape(quote)+")",text)]
      assert hits,"Quote outside document"
      qn=node(f"quote:{did}:{qi}","证据片段",quote,document_id=did,matching_spans=hits,ambiguous=len(hits)>1)
      edge(occ,"SUPPORTED_BY",qn);edge(qn,"LOCATED_IN",dn)
   field(event["药物"],"药物",en,"drug")
   for k in ["上下文","炮制目的记载","约束"]:field(event.get(k),k,en,k)
   previous=None
   for si,step in enumerate(event["步骤"]):
    st=node(f"{en}:step:{si}","工序",event_id=en,document_id=did,ordinal=si if mode=="ordered" else None);counts["steps"]+=1
    if mode!="entity":edge(bn,"HAS_STEP",st)
    if mode=="ordered" and previous is not None:edge(previous,"NEXT_STEP",st)
    previous=st
    for k,v in step.items():field(v,k,st,k)
 for a,p,b in edges:
  assert a in nodes and b in nodes
  if p=="NEXT_STEP":assert nodes[a]["event_id"]==nodes[b]["event_id"]
 return {"mode":mode,"nodes":list(nodes.values()),"edges":[{"subject":a,"predicate":p,"object":b} for a,p,b in sorted(edges)],"counts":dict(counts),"documents":len(documents),"field_evidence_bound_to_occurrence":True,"expert_gold":0,"scope":"冻结事件Schema的模型预测图；完整结构不等于内容全部正确，时间未知未伪填"}
class Ranker:
 def __init__(self,documents,graph):
  self.docs=documents;self.bm=BM25(documents);self.lex=BM25([n for n in graph["nodes"] if n["kind"]=="词面"]);self.adj=defaultdict(set)
  for e in graph["edges"]:
   self.adj[e["subject"]].add(e["object"]);self.adj[e["object"]].add(e["subject"])
 def rank(self,q):
  base=self.bm.rank(q);seeds=[(s,i) for s,i in self.lex.rank(q) if s>0][:20]
  if not seeds:return base,True
  total=sum(s for s,_ in seeds);init={i:s/total for s,i in seeds};state=dict(init)
  for _ in range(4):
   new=defaultdict(float)
   for i,s in state.items():
    adj=self.adj[i]
    if adj:
     for j in sorted(adj):new[j]+=.85*s/len(adj)
    else:new[i]+=.85*s
   for i,s in init.items():new[i]+=.15*s
   state=new
  ranks=sorted([(state.get("doc:"+d["id"],0),d["id"]) for d in self.docs],key=lambda x:(-x[0],x[1]));ranks=[x for x in ranks if x[0]>0]
  if not ranks:return base,True
  fused=defaultdict(float)
  for rr in [base,ranks]:
   for ix,(_,i) in enumerate(rr,1):fused[i]+=1/(60+ix)
  return sorted([(s,i) for i,s in fused.items()],key=lambda x:(-x[0],x[1])),False
def build_inputs():
 documents=rows(EVAL/"retrieval/main/test.documents.jsonl");preds=rows(HERE/"runs/graph.extract/predictions.retry.jsonl")
 assert {d["id"] for d in documents}=={p["id"] for p in preds}
 source=rows(EVAL/"inputs/main/test.bm25.jsonl");bydoc={d["id"]:d for d in documents}
 graphs={m:build_graph(documents,preds,m) for m in ["entity","unordered","ordered"]}
 for m,g in graphs.items():save(HERE/f"graphs/{m}.json",g)
 bm=BM25(documents);rankers={m:Ranker(documents,g) for m,g in graphs.items()};groups=[];rankings=[]
 methods={"bm25":None,"bm25_exact_dedup":None,"entity_graph":"entity","unordered_event_graph":"unordered","ordered_event_graph":"ordered"}
 for method,mode in methods.items():
  qs=[]
  for q in source:
   payload=json.loads(q["messages"][-1]["content"]);query=payload["question"]
   ranks,fallback=rankers[mode].rank(query) if mode else (bm.rank(query),False)
   if method=="bm25_exact_dedup":
    keep=[];seen=set()
    for score,did in ranks:
     key=re.sub(r"\s+","",bydoc[did]["text"])
     if key not in seen:keep.append((score,did));seen.add(key)
    ranks=keep
   selected=[i for _,i in ranks[:5]]
   payload["材料"]=[{"文档编号":i,"text":bydoc[i]["text"]} for i in selected]
   req=copy.deepcopy(q);req["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False);req["protocol"]=method+"_typed_event_v2_top5_original_text";qs.append(req)
   rankings.append({"id":q["id"],"method":method,"selected":selected,"ranking":[{"id":i,"score":s} for s,i in ranks],"fallback":fallback})
  p=HERE/f"inputs/graph.{method}.jsonl";write(p,qs)
  groups.append({"id":"graph."+method,"requests":str(p),"n":len(qs),"interface":"atomic","profile":"main","split":"test","evaluation_reference":str(EVAL/"references/main/test.atomic.jsonl"),"evaluation_pairs":str(EVAL/"references/main/pairs.jsonl")})
 write(HERE/"graphs/rankings.jsonl",rankings)
 plan=json.loads((HERE/"plan.json").read_text());plan["groups"]=groups;plan["graph_mode"]="typed_event_v2";freeze(HERE/"graph_plan.json",plan)
 save(HERE/"graphs/manifest.json",{"at":utc(),"documents_sha256":sha(EVAL/"retrieval/main/test.documents.jsonl"),"predictions_sha256":sha(HERE/"runs/graph.extract/predictions.retry.jsonl"),"builder_sha256":sha(Path(__file__)),"reference_access":False,"raw_documents":len(documents),"summary":{k:{"nodes":len(v["nodes"]),"edges":len(v["edges"]),**v["counts"]} for k,v in graphs.items()},"retrieval":{"top_k":5,"lexical_seeds":20,"walks":4,"restart":.15,"rrf_k":60},"methods":list(methods),"time_or_lineage_not_inferred":True})
 return HERE/"graph_plan.json"
