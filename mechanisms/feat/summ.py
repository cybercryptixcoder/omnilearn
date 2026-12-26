import json,sys
for l in open(sys.argv[1]):
    if l.startswith("total") or "{" not in l: continue
    tag, js = l.split(" ",1); r=json.loads(js)
    print(tag, r["task"], "ridge", round(r["ridge"]["acc"]*100,2), "val", max(v for k,v in r.items() if k.startswith("ridge_val")), r["ridge_hp"], "lda", round(r["lda"]["acc"]*100,2), "val", max(v for k,v in r.items() if k.startswith("lda_val")), r["lda_hp"], "LR",round(r["lda"]["lesson_right"]*100,1),"WL",round(r["lda"]["within_lesson"]*100,1), r["update_s"])
