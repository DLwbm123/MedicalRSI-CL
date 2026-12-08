import collections
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from medicalrsi.envs import make_env
from medicalrsi.llm import Servers
import requests
from common import configuration, fingerprint
from support import write, digest


def classify(r, env, servers, idx):
    if r.get("error") == "TIMEOUT":
        try:
            healthy = env.fhir_up() and requests.get(servers.url(idx).split("/v1/")[0]+"/health", timeout=4).ok
        except requests.RequestException:
            healthy = False
        return "timeout" if healthy else "infrastructure"
    if r.get("error") not in (None, "None") or r.get("grader_error") or r.get("tool_network_error"):
        return "infrastructure"
    if r.get("status") == "task error" or "score" not in (r.get("process") or {}):
        return "infrastructure"
    return "valid"


def main(cp, n):
    cfg = configuration(n, True)
    meta = json.loads((Path("checkpoints")/cp/"state.json").read_text())
    adapter, skills = Path(meta["adapter"]), meta["skills"]
    before = fingerprint(adapter, skills)
    assert before == meta["state"]
    d = Path("sealed_eval")/cp/f"T{n}"
    d.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg)
    servers = Servers(cfg, Path("logs")/"evaluation")
    env.start(Path("logs")/"evaluation")
    model = "fixed"
    servers.start()
    try:
        servers.load_adapter(model, adapter)
        def episode(item):
            idx,(b,s) = item
            uid = b+"/"+s
            w = b+"/"+s.split("_")[0]
            sk = skills.get(w)
            job = {"job":"frozen|"+s,"sample_id":s,"harness":[str(Path("learn")/sk["path"])] if sk else []}
            p = d/(b+"_"+s+".json")
            if p.exists():
                return
            attempts = []
            for retry in (0,1):
                job["retry"] = retry
                r = env.attempt(b,job,servers.url(idx),{"model":model,"temperature":0.0},time.time()+600)
                why = classify(r,env,servers,idx)
                attempts.append(r)
                if why != "infrastructure":
                    break
            write(p, {"uid":uid,"workflow":w,"classification":why,"attempts":attempts,
                      "outcome":None if why=="infrastructure" else int(why!="timeout" and bool(r["solved"])),
                      "process":(r.get("process") or {}).get("score"),"seed":20261207,"checkpoint":cp,
                      "testset":"T"+str(n),"state_hash":meta["fingerprint"]})
        tasks = env.split()["test"]
        assert len(tasks)==60
        with ThreadPoolExecutor(cfg.runtime.concurrency) as pool:
            list(pool.map(episode, enumerate(tasks)))
    finally:
        servers.stop()
    assert fingerprint(adapter,skills) == before
    files = sorted(d.glob("*_task*.json"))
    assert len(files)==60
    write(d/"manifest.json",{"count":60,"state":meta["fingerprint"],"outputs":{p.name:digest(p) for p in files}})


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
