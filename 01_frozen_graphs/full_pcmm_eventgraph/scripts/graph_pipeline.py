from common import *
import time,subprocess
def main():
 p=HERE/"runs/graph.extract/completion.json"
 while not p.exists() or json.loads(p.read_text()).get("saved")!=83:
  save(HERE/"state/graph_wait.json",{"at":utc(),"phase":"waiting_graph_extraction","required":83})
  time.sleep(30)
 from event_graph import build_inputs
 plan=build_inputs()
 # Same budget preflight, without reading any reference labels.
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained("/workspace/xj/IsoStereo-MS/models/Qwen3.5-2B",local_files_only=True)
 counts=json.loads((HERE/"preflight/input_tokens.json").read_text())
 for g in json.loads(plan.read_text())["groups"]:
  for q in rows(g["requests"]):
   text=tok.apply_chat_template(q["messages"],tokenize=False,add_generation_prompt=True,enable_thinking=False)
   counts[digest({"interface":"atomic","messages":q["messages"]})]=len(tok(text,add_special_tokens=False)["input_ids"])
 save(HERE/"preflight/input_tokens.json",counts)
 from run_suite import run
 run(plan,3)
 save(HERE/"state/graph_complete.json",{"at":utc(),"execution_complete":True})
if __name__=="__main__":main()
